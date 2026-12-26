#!/usr/bin/env python3
"""A1 Self-Turn-Masked Stress Test (150 stratified messages, 10 speakers x 15).

Applies 100% UNIFORM A1 difficulty across all 6 user models under the IDENTICAL
minimal 3-line System Prompt (no Rule A+B, no Decision crutches):
  - Memory (Ca flat memory)
  - RAG (Ca top-6 retrieved exchanges)
  - PHF (Ca Practice-Habitus-Field)
  - AUM (Ca 5-layer Atomic User Model + top-8 budgeted fields)
  - HumanLM (Ca anchor + turn-level 6-dim latent state inferred from A1 history)
  - Ours-Profile (Ca Inner-World Self Domain + rolling 5-layer partner User Domain)

In A1 history, all prior turns by the target speaker in Cb are replaced with
"[previous reply omitted]", preserving all partner turns and session boundaries.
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


GEN_SYSTEM = """You are {speaker}. Continue the conversation.
Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.
Output only the message, not the speaker name."""

GEN_SYSTEM_NEUTRAL = """You are {speaker}. Continue the conversation.
Adopt a plain, neutral, matter-of-fact default tone without default cheerfulness, exclamation marks, or upbeat politeness.
Express clear positive or negative emotion ONLY when both the user model and the conversation context strongly warrant it.
Stay true to {speaker}'s perspective as shown in the user model and conversation history.
Output only the message, not the speaker name."""

USER_TMPL = """{profile_header}:
{profile_block}

CONVERSATION HISTORY (your own earlier replies in this chat are omitted; rely on your user model for your voice and style):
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
Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."""

HUMANLM_STATE_USER = """TARGET SPEAKER: {speaker}

SPEAKER HISTORICAL ANCHOR (from prior conversations):
{anchor_block}

VISIBLE CONVERSATION HISTORY (target speaker's earlier replies omitted):
{history}

CURRENT SESSION: {current_session}

Infer {speaker}'s current 6-dimension latent state JSON for this turn. Return JSON only."""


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


def mask_self_turns(turns: list[dict[str, Any]], speaker: str) -> str:
    if not turns:
        return "(conversation start — no prior messages)"
    lines = []
    prev_sess = ""
    for t in turns:
        sid = str(t["session_id"])
        if sid != prev_sess:
            lines.append(f"--- {sid} ---")
            prev_sess = sid
        if t["speaker"].casefold() == speaker.casefold():
            lines.append(f"{t['speaker']}: [previous reply omitted]")
        else:
            lines.append(f"{t['speaker']}: {t['content']}")
    return "\n".join(lines)


def select_stratified_ids(frozen_records: dict[str, dict], per_speaker: int = 15) -> list[str]:
    by_spk: dict[str, list[dict]] = {}
    for rec in frozen_records.values():
        by_spk.setdefault(rec["speaker"], []).append(rec)
    selected: list[str] = []
    for spk in sorted(by_spk.keys()):
        items = sorted(by_spk[spk], key=lambda x: x["message_level_index"])
        n = len(items)
        if n <= per_speaker:
            chosen = items
        else:
            # Evenly spaced across Sessions 1..3
            idxs = [round(i * (n - 1) / (per_speaker - 1)) for i in range(per_speaker)]
            chosen = [items[idx] for idx in idxs]
        selected.extend(x["result_id"] for x in chosen)
    return selected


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
    ap.add_argument("--method", choices=("memory", "rag", "phf", "aum", "humanlm", "ours_bare"), required=True)
    ap.add_argument("--per-speaker", type=int, default=15)
    ap.add_argument("--ids-file", type=Path, default=None)
    ap.add_argument("--neutral-default", action="store_true")
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--workers", type=int, default=12)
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

    if args.ids_file is not None:
        ids = json.loads(args.ids_file.read_text(encoding="utf-8"))
    else:
        ids_path = args.work_dir / "a1_ids_150.json"
        if ids_path.exists():
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
        else:
            ids = select_stratified_ids(records, per_speaker=args.per_speaker)
            ids_path.parent.mkdir(parents=True, exist_ok=True)
            ids_path.write_text(json.dumps(ids, indent=2), encoding="utf-8")

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(
                chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True
            ):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    # Load profile for method
    mem_p = json.loads((args.profiles_dir / "memory_profiles.json").read_text(encoding="utf-8")) if args.method == "memory" else {}
    rag_p = json.loads((args.profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8")) if args.method == "rag" else {}
    phf_p = json.loads((args.profiles_dir / "phf_profiles.json").read_text(encoding="utf-8")) if args.method == "phf" else {}
    aum_p = json.loads((args.profiles_dir / "aum_selected.json").read_text(encoding="utf-8")) if args.method == "aum" else {}
    hlm_p = json.loads((args.profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8")) if args.method == "humanlm" else {}

    arm_prefix = "a1n" if args.neutral_default else "a1"
    out_dir = args.work_dir / "out" / f"{arm_prefix}-{args.method}"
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
    print(f"[{arm_prefix}-{args.method}] ids={len(ids)} done={len(done)} todo={len(todo)}", flush=True)

    backend = ours._backend_from_env(args.model)
    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    cnt = {"n": 0, "err": 0}
    t0 = time.time()

    def work(rid: str) -> dict[str, Any]:
        point, spk = points[rid]
        ctx = point["context_turns"]
        masked_hist = mask_self_turns(ctx, spk)
        spoke = ours._target_spoke_in_session(ctx, spk, point["target_session"])
        sys_tmpl = GEN_SYSTEM_NEUTRAL if args.neutral_default else GEN_SYSTEM
        sys_p = sys_tmpl.format(speaker=spk)
        extra = {}
        try:
            if args.method == "memory":
                hdr = f"HISTORICAL USER MEMORY FOR {spk}"
                blk = json.dumps(mem_p[spk]["profile"], ensure_ascii=False, indent=2)
            elif args.method == "rag":
                hdr = f"RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {spk}"
                blk = "\n".join(f"{k}. {c['text']}" for k, c in enumerate(rag_p[rid], 1))
            elif args.method == "phf":
                hdr = f"HIERARCHICAL USER MODEL FOR {spk} (Practice-Habitus-Field)"
                p = phf_p[spk]["profile"]
                blk = json.dumps({"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")}, ensure_ascii=False, indent=2)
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
                        history=masked_hist,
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
                history=masked_hist,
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
                "arm": f"{arm_prefix}-{args.method}",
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
                "arm": f"{arm_prefix}-{args.method}",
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
                    print(f"[{arm_prefix}-{args.method}] {cnt['n']}/{len(todo)} err={cnt['err']} ({time.time()-t0:.1f}s)", flush=True)
    fh.close()
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    print(f"[{arm_prefix}-{args.method}] DONE ok={ok}/{len(ids)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
