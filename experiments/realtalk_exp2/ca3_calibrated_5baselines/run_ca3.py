#!/usr/bin/env python3
"""Standalone portable runner for CA3 (No-Length-Limit Valence Calibration + 3+1/1/1/1).

Isolated from the standard Orig baselines in ../baselines_5methods/.
Zero hardcoded server paths; defaults resolve cleanly relative to repo root.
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


HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO_ROOT = EXP_DIR.parents[1]
OURS_DIR = EXP_DIR / "ours_v9_ruleab"
BASE_PROFILES = EXP_DIR / "baselines_5methods/profiles"


GEN_SYSTEM_CA3 = """You are {speaker}. Continue the conversation.
Stay true to {speaker}'s perspective as shown in the user model and conversation history.
STRICT VALENCE & AFFECT CALIBRATION (NO LENGTH LIMIT):
- Adopt a strictly neutral, objective, analytical, matter-of-fact, slightly detached or reserved tone by default.
- Do NOT default to positive sentiment, optimism, warmth, praise, encouragement, or cheerful validation.
- Avoid exclamation marks (!), emojis, laughter ("haha", "lol"), upbeat adjectives ("great", "awesome", "nice", "good", "amazing", "wonderful", "happy", "glad", "excited", "love"), and reassuring/optimistic closings ("good luck", "hope it goes well", "sounds good", "proud of you", "you got this").
- Do NOT mirror the partner's positive sentiment or enthusiasm; instead respond by noting factual details, practical considerations, caveats, follow-up observations, or realistic uncertainties in a neutral or understated tone.
- Reflect negative, tired, frustrated, uncertain, or serious sentiment directly when present.
Output only the message, not the speaker name."""

USER_TMPL = """{profile_header}:
{profile_block}

CONVERSATION HISTORY:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Write {speaker}'s next message."""

LATENT_STATE_SYSTEM_CA3 = """Before generating a response as the target speaker, infer the target speaker's current internal latent state
along six dimensions across four aspects:
1. Cognitive Aspect: belief, goal
2. Normative Aspect: value, stance
3. Affective Aspect: emotion
4. Linguistic Aspect: communication_style
Ground every dimension in the speaker's historical anchor and the visible conversation history.
STRICT AFFECT & STANCE CALIBRATION:
- Default `emotion` to "neutral", "matter-of-fact", "analytical", or "reserved".
- Never set `emotion` to "joy", "happy", "excited", "optimistic", or "enthusiastic".
- Prefer neutral, cautious, skeptical, tired, or negative affect whenever grounded in the turn.
Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."""

LATENT_STATE_USER = """TARGET SPEAKER: {speaker}

SPEAKER HISTORICAL ANCHOR:
{anchor_block}

CONVERSATION HISTORY:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--frozen", type=Path, default=OURS_DIR / "frozen_refs")
    ap.add_argument("--profiles-dir", type=Path, default=BASE_PROFILES)
    ap.add_argument("--phf-profile", type=Path, default=HERE / "profiles_top1/phf_profiles.json")
    ap.add_argument("--work-dir", type=Path, default=HERE / "work_ca3_repro")
    ap.add_argument("--method", choices=("memory", "rag", "phf", "aum", "humanlm"), required=True)
    ap.add_argument("--ids-file", type=Path, default=OURS_DIR / "frozen_refs/all519_ids.json")
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--state-temperature", type=float, default=0.0)
    ap.add_argument("--rag-topk", type=int, default=1)
    ap.add_argument("--aum-budget", type=int, default=1)
    ap.add_argument("--mem-items", type=int, default=3)
    ap.add_argument("--mem-style", type=int, default=1)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")
    loc_p = (
        (args.frozen / "local/results_with_local_metrics.jsonl")
        if (args.frozen / "local/results_with_local_metrics.jsonl").exists()
        else (args.frozen / "results_with_local_metrics.jsonl")
    )
    records = {
        json.loads(l)["result_id"]: json.loads(l)
        for l in loc_p.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    ids = json.loads(args.ids_file.read_text(encoding="utf-8"))

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    mem_p = json.loads((args.profiles_dir / "memory_profiles.json").read_text(encoding="utf-8")) if args.method == "memory" else {}
    rag_p = json.loads((args.profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8")) if args.method == "rag" else {}
    phf_p = json.loads(args.phf_profile.read_text(encoding="utf-8")) if args.method == "phf" else {}
    aum_p = json.loads((args.profiles_dir / "aum_selected.json").read_text(encoding="utf-8")) if args.method == "aum" else {}
    hlm_p = json.loads((args.profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8")) if args.method == "humanlm" else {}

    out_dir = args.work_dir / "out" / f"ca3-{args.method}"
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
    print(f"[ca3-{args.method}] ids={len(ids)} done={len(done)} todo={len(todo)}", flush=True)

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
            sys_p = GEN_SYSTEM_CA3.format(speaker=spk)
            if args.method == "memory":
                hdr = f"HISTORICAL USER MEMORY FOR {spk}"
                mp = mem_p[spk]["profile"]
                blk = json.dumps(
                    {
                        "memory_items": (mp.get("memory_items") or [])[: args.mem_items],
                        "observed_style_notes": (mp.get("observed_style_notes") or [])[: args.mem_style],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            elif args.method == "rag":
                hdr = f"RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {spk}"
                blk = "\n".join(f"{k}. {c['text']}" for k, c in enumerate(rag_p[rid][: args.rag_topk], 1))
            elif args.method == "phf":
                hdr = f"HIERARCHICAL USER MODEL FOR {spk}"
                p = phf_p[spk]["profile"]
                blk = json.dumps(
                    {"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")},
                    ensure_ascii=False,
                    indent=2,
                )
            elif args.method == "aum":
                hdr = f"SELECTED USER PROFILE FIELDS FOR {spk}"
                cands = sorted(aum_p[rid], key=lambda x: float(x.get("score", 0.0)), reverse=True)
                blk = json.dumps(cands[: args.aum_budget], ensure_ascii=False, indent=2)
            elif args.method == "humanlm":
                anchor_blk = json.dumps(hlm_p[spk]["profile"], ensure_ascii=False, indent=2)
                st_res = backend.chat(
                    LATENT_STATE_SYSTEM_CA3,
                    LATENT_STATE_USER.format(
                        speaker=spk,
                        anchor_block=anchor_blk,
                        history=history,
                        current_session=point["target_session"],
                    ),
                    temperature=args.state_temperature,
                    top_p=0.1 if args.state_temperature == 0.0 else args.top_p,
                    max_tokens=450,
                    enable_thinking=False,
                )
                st_obj = parse_json_obj(st_res.content)
                extra["latent_state"] = st_obj
                hdr = f"SPEAKER ANCHOR & INFERRED 6-DIMENSION LATENT STATE FOR {spk}"
                blk = json.dumps({"anchor": hlm_p[spk]["profile"], "latent_state": st_obj}, ensure_ascii=False, indent=2)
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
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=300,
                enable_thinking=False,
            )
            msg = ours._normalize_generated_message(res.content, spk)
            out = {
                "result_id": rid,
                "speaker": spk,
                "arm": f"ca3-{args.method}",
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
                "arm": f"ca3-{args.method}",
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
                if cnt["n"] % 60 == 0 or cnt["n"] == len(todo):
                    print(f"[ca3-{args.method}] {cnt['n']}/{len(todo)} err={cnt['err']} ({time.time()-t0:.1f}s)", flush=True)
    fh.close()
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    print(f"[ca3-{args.method}] DONE ok={ok}/{len(ids)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
