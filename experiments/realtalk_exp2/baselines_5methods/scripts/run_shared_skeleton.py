#!/usr/bin/env python3
"""Controlled Profile-Swap using Ours (V9 + Rule A+B)'s EXACT downstream prompt skeleton.

Reuses Ours's exact downstream pipeline:
  Stage 1 (Decision) : ours.ALIGNMENT_SYSTEM_PROMPT + ours.ALIGNMENT_USER_TEMPLATE
  Stage 2 (Actor+AB) : ours.GENERATION_SYSTEM_TEMPLATE + ours.GENERATION_USER_TEMPLATE
                       + RULE_AB_CLAUSE (when partner_asked == False)

The ONLY variable swapped relative to Ours is the user model representation
(Memory / RAG / PHF / AUM / HumanLM instead of Ours's Inner-World Self+User Domain).
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


RULE_AB_CLAUSE = """
ADDITIONAL CONSTRAINTS FOR THIS MESSAGE:
The partner's most recent message does not ask you a question. Therefore:
(1) do not include any first-person statement about your own feelings, preferences,
    intentions, motivations, or self-observation (for example "I think I'll ...",
    "I should probably ...", "I'm the opposite ...", "for me ...");
(2) do not add new information, a new topic, advice, or an elaboration of your own,
    and do not confirm or restate what the partner already said. Give only a brief
    reaction that stays inside what the partner already said.
"""

VALID_PRIMARY = {"open", "self-disclose", "answer", "acknowledge", "follow-up", "topic-shift"}
VALID_CONT = {"none", "reciprocal-question"}

DECISION_JSON_HINT = """

Return ONLY a valid JSON object with top-level keys "situation", "relevant_user_domain", "alignment", and "next_action":
{
  "situation": {
    "topic": "...",
    "partner_move": "...",
    "explicit_affect": "",
    "affect_intensity": "low|medium|high",
    "support_request": false,
    "open_question": "",
    "partner_has_open_thread": false,
    "missing_information": "",
    "continuation_value": "none|low|medium|high",
    "uncertainty": "low|medium|high"
  },
  "relevant_user_domain": [],
  "alignment": {
    "orientation": "self-led|balanced|partner-adaptive",
    "lambda_trace": 0.1,
    "decision_basis": "..."
  },
  "next_action": {
    "communicative_intent": "...",
    "primary_move": "open|self-disclose|answer|acknowledge|follow-up|topic-shift",
    "content_direction": "...",
    "self_expression": "...",
    "partner_adaptation": "",
    "tone": "...",
    "message_scale": "short|typical|extended",
    "question_mode": "none|follow-up",
    "continuation_move": "none|reciprocal-question"
  }
}"""


def parse_json_obj(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Invalid JSON decision: {text[:200]!r}")


def format_baseline_profile(
    method: str,
    spk: str,
    rid: str,
    profiles: dict[str, Any],
) -> str:
    if method == "memory":
        return json.dumps(profiles["memory"][spk]["profile"], ensure_ascii=False, indent=2)
    if method == "rag":
        return json.dumps(
            {"retrieved_historical_exchanges": [c["text"] for c in profiles["rag"][rid]]},
            ensure_ascii=False,
            indent=2,
        )
    if method == "phf":
        p = profiles["phf"][spk]["profile"]
        return json.dumps(
            {
                "practice": p.get("practice", {}),
                "habitus": p.get("habitus", {}),
                "field": p.get("field", {}),
            },
            ensure_ascii=False,
            indent=2,
        )
    if method == "aum":
        return json.dumps(
            {"atomic_user_model_selected_fields": profiles["aum"][rid]},
            ensure_ascii=False,
            indent=2,
        )
    if method == "humanlm":
        return json.dumps(profiles["humanlm"][spk]["profile"], ensure_ascii=False, indent=2)
    raise ValueError(method)


def normalize_decision(dec: dict[str, Any], has_history: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    sit = dec.get("situation") if isinstance(dec.get("situation"), dict) else {}
    na = dec.get("next_action") if isinstance(dec.get("next_action"), dict) else {}
    pm = str(na.get("primary_move") or ("open" if not has_history else "acknowledge")).strip().lower()
    if pm not in VALID_PRIMARY:
        pm = "open" if not has_history else "acknowledge"
    cm = str(na.get("continuation_move") or "none").strip().lower()
    if cm not in VALID_CONT or pm == "follow-up":
        cm = "none"
    na["primary_move"] = pm
    na["continuation_move"] = cm
    na["question_mode"] = "follow-up" if pm == "follow-up" else "none"
    return sit, na


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    ap.add_argument(
        "--frozen",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "ours_v9_ruleab/frozen_refs",
    )
    ap.add_argument("--profiles-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--method", choices=("memory", "rag", "phf", "aum", "humanlm"), required=True)
    ap.add_argument(
        "--ids-file",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "ours_v9_ruleab/frozen_refs/all519_ids.json",
    )
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")
    records: dict[str, dict] = {}
    for line in (((args.frozen / "local" / "results_with_local_metrics.jsonl") if (args.frozen / "local" / "results_with_local_metrics.jsonl").exists() else (args.frozen / "results_with_local_metrics.jsonl"))).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["result_id"]] = r

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            cb_spks = proto.message_speakers(chat)
            partner = [s for s in cb_spks if s.casefold() != split["speaker"].casefold()][0]
            for p in proto.build_message_level_points(
                chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True
            ):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (
                    p,
                    split["speaker"],
                    partner,
                )

    ids = json.loads(args.ids_file.read_text(encoding="utf-8"))
    if args.limit:
        ids = ids[: args.limit]

    profiles: dict[str, Any] = {}
    if args.method == "memory":
        profiles["memory"] = json.loads((args.profiles_dir / "memory_profiles.json").read_text(encoding="utf-8"))
    elif args.method == "rag":
        profiles["rag"] = json.loads((args.profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8"))
    elif args.method == "phf":
        profiles["phf"] = json.loads((args.profiles_dir / "phf_profiles.json").read_text(encoding="utf-8"))
    elif args.method == "aum":
        profiles["aum"] = json.loads((args.profiles_dir / "aum_selected.json").read_text(encoding="utf-8"))
    elif args.method == "humanlm":
        profiles["humanlm"] = json.loads((args.profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8"))

    backend = ours._backend_from_env(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "generated.jsonl"

    done: dict[str, dict] = {}
    if out_path.exists():
        valid_lines = []
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                if o.get("generated_message") and not o.get("error"):
                    done[o["result_id"]] = o
                    valid_lines.append(line)
        out_path.write_text(("\n".join(valid_lines) + "\n") if valid_lines else "", encoding="utf-8")

    todo = [i for i in ids if i not in done]
    print(
        f"[shared-{args.method}] ids={len(ids)} already_done={len(done)} todo={len(todo)} "
        f"workers={args.workers} model={args.model}",
        flush=True,
    )

    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    counter = {"n": 0, "err": 0}
    started = time.time()

    def work(rid: str) -> dict[str, Any]:
        point, spk, partner = points[rid]
        ctx = point["context_turns"]
        history = ours._turns_with_session_boundaries(ctx)
        spoke_in_sess = ours._target_spoke_in_session(ctx, spk, point["target_session"])
        last = ctx[-1]["content"] if ctx else ""
        asked = "?" in last
        latest_partner = ""
        for t in reversed(ctx):
            if t["speaker"].casefold() != spk.casefold():
                latest_partner = t["content"]
                break

        profile_str = format_baseline_profile(args.method, spk, rid, profiles)

        try:
            # Stage 1: Exact Ours V9 Decision skeleton with baseline user model swapped in
            dec_user = (
                ours.ALIGNMENT_USER_TEMPLATE.format(
                    speaker=spk,
                    partner=partner,
                    self_domain=profile_str,
                    user_domain="{}",
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                    latest_partner_message=latest_partner,
                    activation_whitelist="NONE",
                )
                + DECISION_JSON_HINT
            )
            dec_res = backend.chat(
                ours.ALIGNMENT_SYSTEM_PROMPT,
                dec_user,
                temperature=0.2,
                top_p=0.9,
                max_tokens=700,
                enable_thinking=False,
            )
            dec_obj = parse_json_obj(dec_res.content)
            sit, na = normalize_decision(dec_obj, bool(ctx))

            # Stage 2: Exact Ours (V9 + Rule A+B) Actor skeleton
            actor_user = ours.GENERATION_USER_TEMPLATE.format(
                speaker=spk,
                history=history,
                current_session=point["target_session"],
                target_spoke_in_current_session=spoke_in_sess,
                behavioral_self_domain=profile_str,
                situation=ours._json(sit),
                next_action=ours._json(na),
                action_contract=ours._action_contract(na["primary_move"], na["continuation_move"]),
            )
            applied = not asked
            if applied:
                actor_user = actor_user + RULE_AB_CLAUSE

            act_res = backend.chat(
                ours.GENERATION_SYSTEM_TEMPLATE.format(speaker=spk),
                actor_user,
                temperature=0.6,
                top_p=0.9,
                max_tokens=300,
                enable_thinking=False,
            )
            msg = ours._normalize_generated_message(act_res.content, spk)
            return {
                "result_id": rid,
                "speaker": spk,
                "arm": f"shared-{args.method}",
                "partner_asked": bool(asked),
                "clause_applied": bool(applied),
                "situation": sit,
                "next_action": na,
                "generated_message": msg,
                "raw": act_res.content,
                "model": act_res.model,
                "prompt_tokens": dec_res.prompt_tokens + act_res.prompt_tokens,
                "completion_tokens": dec_res.completion_tokens + act_res.completion_tokens,
                "latency_seconds": round(dec_res.latency_seconds + act_res.latency_seconds, 4),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "result_id": rid,
                "speaker": spk,
                "arm": f"shared-{args.method}",
                "generated_message": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for fut in as_completed([pool.submit(work, i) for i in todo]):
            item = fut.result()
            with lock:
                counter["n"] += 1
                if item.get("error"):
                    counter["err"] += 1
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
                if counter["n"] % 30 == 0 or counter["n"] == len(todo):
                    rate = counter["n"] / max(1e-6, time.time() - started)
                    eta = (len(todo) - counter["n"]) / rate
                    print(
                        f"[shared-{args.method}] {counter['n']}/{len(todo)} err={counter['err']} "
                        f"{rate:.2f}/s eta={eta:.0f}s",
                        flush=True,
                    )
    fh.close()

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    errs = sum(1 for r in rows if r.get("error"))
    print(
        f"[shared-{args.method}] DONE total_rows={len(rows)} ok={ok} errors={errs} "
        f"elapsed={time.time()-started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
