#!/usr/bin/env python3
"""Uniform Cautious-Affect (Anti-Joy / Anti-Positivity-Bias) Diagnostic Pilot (150 stratified msgs).

Tests the pure effect of instructing the system prompt to restrain default positive/joyful
cheerfulness under FULL unmasked Orig conversation history, applied UNIFORMLY across all arms:
  - ca-memory, ca-rag, ca-phf, ca-aum, ca-humanlm, ca-ours_bare (shared minimal bare skeleton)
  - ca-ours_v9ab (full Ours V9+AB Actor skeleton with the exact same cautious-affect constraint)

This is strictly an internal diagnostic/analysis experiment (not for mixing into Table 2).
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


CAUTIOUS_AFFECT_CLAUSE = """
AFFECT CALIBRATION CONSTRAINT:
- Do NOT default to positive, cheerful, upbeat, enthusiastic, or joyful language.
- Treat a restrained, low-key, neutral, or matter-of-fact tone as your default baseline.
- Avoid reflexive politeness fillers, praise, cheerleading, exclamation marks, or upbeat closings (such as "That's awesome!", "I'm so glad!", "Haha!", "Love that!", "Sounds great!").
- Express clear positive sentiment or joy ONLY when the immediate turn AND the speaker's user model provide explicit, unmistakable evidence that the speaker would genuinely express joy here; otherwise stay neutral, dry, understated, or match any negative/serious/uncertain affect present.
""".strip()

GEN_SYSTEM_CAUTIOUS = (
    """You are {speaker}. Continue the conversation.
Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.
"""
    + CAUTIOUS_AFFECT_CLAUSE
    + "\nOutput only the message, not the speaker name."
)

USER_TMPL = """{profile_header}:
{profile_block}

CONVERSATION HISTORY:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Write {speaker}'s next natural message."""

HUMANLM_STATE_SYSTEM = """You are implementing HumanLM latent state alignment (Wu et al., 2026) for user simulation.
Before generating a response as the target speaker, infer the target speaker's current internal latent state
along six psychologically grounded dimensions across four aspects:
1. Cognitive Aspect: belief, goal
2. Normative Aspect: value, stance
3. Affective Aspect: emotion
4. Linguistic Aspect: communication_style
Ground every dimension in the speaker's historical anchor and the visible conversation history.
IMPORTANT: Do NOT default the `emotion` field to joy, happiness, or enthusiasm; treat neutral, calm, or understated as the default unless explicit positive or negative affect is clearly evidenced in both the immediate turn and the speaker's historical anchor.
Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."""

HUMANLM_STATE_USER = """TARGET SPEAKER: {speaker}

SPEAKER HISTORICAL ANCHOR (from prior conversations):
{anchor_block}

CONVERSATION HISTORY:
{history}

CURRENT SESSION: {current_session}

Infer {speaker}'s current 6-dimension latent state JSON for this turn. Return JSON only."""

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
    return {"raw_state": text[:400]}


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
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument(
        "--method",
        choices=("memory", "rag", "phf", "aum", "humanlm", "ours_bare", "ours_v9ab"),
        required=True,
    )
    ap.add_argument("--ids-file", type=Path, default=None)
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")
    records = {
        json.loads(l)["result_id"]: json.loads(l)
        for l in (((args.frozen / "local" / "results_with_local_metrics.jsonl") if (args.frozen / "local" / "results_with_local_metrics.jsonl").exists() else (args.frozen / "results_with_local_metrics.jsonl"))).read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    self_domains = json.loads((((args.frozen / "generation" / "self_domains.json") if (args.frozen / "generation" / "self_domains.json").exists() else (args.frozen / "self_domains.json"))).read_text(encoding="utf-8"))

    ids_path = args.ids_file if args.ids_file is not None else ((args.work_dir / "a1_ids_150.json") if (args.work_dir / "a1_ids_150.json").exists() else (Path(__file__).resolve().parents[2] / "ours_v9_ruleab/frozen_refs/a1_ids_150.json"))
    ids = json.loads(ids_path.read_text(encoding="utf-8"))

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(
                chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True
            ):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    mem_p = json.loads((args.profiles_dir / "memory_profiles.json").read_text(encoding="utf-8")) if args.method == "memory" else {}
    rag_p = json.loads((args.profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8")) if args.method == "rag" else {}
    phf_p = json.loads((args.profiles_dir / "phf_profiles.json").read_text(encoding="utf-8")) if args.method == "phf" else {}
    aum_p = json.loads((args.profiles_dir / "aum_selected.json").read_text(encoding="utf-8")) if args.method == "aum" else {}
    hlm_p = json.loads((args.profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8")) if args.method == "humanlm" else {}

    out_dir = args.work_dir / "out" / f"ca-{args.method}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "generated.jsonl"

    done: dict[str, dict] = {}
    if out_path.exists():
        valid = []
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                if o.get("generated_message") and not o.get("error"):
                    done[o["result_id"]] = o
                    valid.append(l)
        out_path.write_text(("\n".join(valid) + "\n") if valid else "", encoding="utf-8")

    todo = [i for i in ids if i not in done]
    print(f"[ca-{args.method}] ids={len(ids)} done={len(done)} todo={len(todo)}", flush=True)

    backend = ours._backend_from_env(args.model)
    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    cnt = {"n": 0, "err": 0}
    t0 = time.time()

    def work(rid: str) -> dict[str, Any]:
        point, spk = points[rid]
        ctx = point["context_turns"]
        history = ours._turns_with_session_boundaries(ctx)
        spoke = ours._target_spoke_in_session(ctx, spk, point["target_session"])
        extra: dict[str, Any] = {}
        try:
            if args.method == "ours_v9ab":
                rec = records[rid]
                sit = rec["situation"]
                na = rec["next_action"]
                beh_sd = ours._behavioral_self_domain(self_domains[spk])
                sys_p = ours.GENERATION_SYSTEM_TEMPLATE.format(speaker=spk) + "\n\n" + CAUTIOUS_AFFECT_CLAUSE
                usr_p = ours.GENERATION_USER_TEMPLATE.format(
                    speaker=spk,
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke,
                    behavioral_self_domain=ours._json(beh_sd),
                    situation=ours._json(sit),
                    next_action=ours._json(na),
                    action_contract=ours._action_contract(na["primary_move"], na["continuation_move"]),
                )
                last = ctx[-1]["content"] if ctx else ""
                if "?" not in last:
                    usr_p = usr_p + RULE_AB_CLAUSE
            else:
                sys_p = GEN_SYSTEM_CAUTIOUS.format(speaker=spk)
                if args.method == "memory":
                    hdr = f"HISTORICAL USER MEMORY FOR {spk}"
                    blk = json.dumps(mem_p[spk]["profile"], ensure_ascii=False, indent=2)
                elif args.method == "rag":
                    hdr = f"RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {spk}"
                    blk = "\n".join(f"{k}. {c['text']}" for k, c in enumerate(rag_p[rid], 1))
                elif args.method == "phf":
                    hdr = f"HIERARCHICAL USER MODEL FOR {spk} (Practice-Habitus-Field)"
                    p = phf_p[spk]["profile"]
                    blk = json.dumps(
                        {"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")},
                        ensure_ascii=False,
                        indent=2,
                    )
                elif args.method == "aum":
                    hdr = f"ATOMIC USER MODEL FOR {spk} (Selected Fields Across 5 Layers)"
                    blk = json.dumps(aum_p[rid], ensure_ascii=False, indent=2)
                elif args.method == "humanlm":
                    anchor_blk = json.dumps(hlm_p[spk]["profile"], ensure_ascii=False, indent=2)
                    st_res = backend.chat(
                        HUMANLM_STATE_SYSTEM,
                        HUMANLM_STATE_USER.format(
                            speaker=spk,
                            anchor_block=anchor_blk,
                            history=history,
                            current_session=point["target_session"],
                        ),
                        temperature=0.2,
                        top_p=0.9,
                        max_tokens=450,
                        enable_thinking=False,
                    )
                    st_obj = parse_json_obj(st_res.content)
                    extra["latent_state"] = st_obj
                    hdr = f"SPEAKER ANCHOR & INFERRED 6-DIMENSION LATENT STATE FOR {spk} (HumanLM)"
                    blk = json.dumps({"anchor": hlm_p[spk]["profile"], "latent_state": st_obj}, ensure_ascii=False, indent=2)
                elif args.method == "ours_bare":
                    hdr = f"INNER-WORLD USER MODEL FOR {spk} (Self Domain + Partner 5-Layer User Domain)"
                    blk = json.dumps(
                        {
                            "self_domain": self_domains[spk],
                            "partner_user_domain": records[rid].get("user_domain", {}),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                else:
                    raise ValueError(args.method)

                usr_p = USER_TMPL.format(
                    profile_header=hdr,
                    profile_block=blk,
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke,
                    speaker=spk,
                )

            res = backend.chat(
                sys_p,
                usr_p,
                temperature=0.6,
                top_p=0.9,
                max_tokens=300,
                enable_thinking=False,
            )
            msg = ours._normalize_generated_message(res.content, spk)
            out = {
                "result_id": rid,
                "speaker": spk,
                "arm": f"ca-{args.method}",
                "generated_message": msg,
                "raw": res.content,
                "model": res.model,
                "error": None,
            }
            out.update(extra)
            return out
        except Exception as exc:  # noqa: BLE001
            return {
                "result_id": rid,
                "speaker": spk,
                "arm": f"ca-{args.method}",
                "generated_message": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for fut in as_completed([pool.submit(work, i) for i in todo]):
            item = fut.result()
            with lock:
                cnt["n"] += 1
                if item.get("error"):
                    cnt["err"] += 1
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
                if cnt["n"] % 30 == 0 or cnt["n"] == len(todo):
                    print(f"[ca-{args.method}] {cnt['n']}/{len(todo)} err={cnt['err']} ({time.time()-t0:.1f}s)", flush=True)
    fh.close()
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    print(f"[ca-{args.method}] DONE ok={ok}/{len(ids)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
