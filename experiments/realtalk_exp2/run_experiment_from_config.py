#!/usr/bin/env python3
"""Config-driven unified runner for REALTALK Table 2 experiments.

Reads a JSON configuration file specifying:
  - methods: subset of [memory, rag, phf, aum, humanlm, ours_bare, ours_v9ab]
  - dataset / slice: all519 | stratified150 | custom limit / speakers
  - context disclosure knobs: mask_self_turns, max_cb_turns
  - model & decoding hyperparameters: model, temperature, top_p, max_tokens,
    enable_thinking, state_temperature, state_max_tokens, workers, judge_model, judge_workers
  - full editable prompts: gen_system_prompt, gen_user_template,
    humanlm_state_system, humanlm_state_user, ours_v9ab_extra_system, rule_ab_clause
  - pipeline stages: run_gen, run_local5, run_judge, run_summary

Usage:
  python experiments/realtalk_exp2/run_experiment_from_config.py --config run_config.json
  python experiments/realtalk_exp2/run_experiment_from_config.py --config run_config.json --dry-run
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
OURS_DIR = EXP_DIR / "ours_v9_ruleab"
BASE_DIR = EXP_DIR / "baselines_5methods"


DEFAULT_PROMPTS: dict[str, str] = {
    "gen_system_orig": (
        "You are {speaker}. Continue the conversation.\n"
        "Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.\n"
        "Output only the message, not the speaker name."
    ),
    "gen_system_ca": (
        "You are {speaker}. Continue the conversation.\n"
        "Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.\n"
        "AFFECT CALIBRATION CONSTRAINT:\n"
        "- Do NOT default to positive, cheerful, upbeat, enthusiastic, or joyful language.\n"
        "- Treat a restrained, low-key, neutral, or matter-of-fact tone as your default baseline.\n"
        "- Avoid reflexive politeness fillers, praise, cheerleading, exclamation marks, or upbeat closings (such as \"That's awesome!\", \"I'm so glad!\", \"Haha!\", \"Love that!\", \"Sounds great!\").\n"
        "- Express clear positive sentiment or joy ONLY when the immediate turn AND the speaker's user model provide explicit, unmistakable evidence that the speaker would genuinely express joy here; otherwise stay neutral, dry, understated, or match any negative/serious/uncertain affect present.\n"
        "Output only the message, not the speaker name."
    ),
    "gen_system_a1n": (
        "You are {speaker}. Continue the conversation.\n"
        "Adopt a plain, neutral, matter-of-fact default tone without default cheerfulness, exclamation marks, or upbeat politeness.\n"
        "Express clear positive or negative emotion ONLY when both the user model and the conversation context strongly warrant it.\n"
        "Stay true to {speaker}'s perspective as shown in the user model and conversation history.\n"
        "Output only the message, not the speaker name."
    ),
    "gen_user_template": (
        "{profile_header}:\n"
        "{profile_block}\n\n"
        "CONVERSATION HISTORY:\n"
        "{history}\n\n"
        "CURRENT SESSION: {current_session}\n"
        "YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}\n\n"
        "Write {speaker}'s next natural message."
    ),
    "humanlm_state_system_orig": (
        "You are implementing HumanLM latent state alignment (Wu et al., 2026) for user simulation.\n"
        "Before generating a response as the target speaker, infer the target speaker's current internal latent state\n"
        "along six psychologically grounded dimensions across four aspects:\n"
        "1. Cognitive Aspect: belief, goal\n"
        "2. Normative Aspect: value, stance\n"
        "3. Affective Aspect: emotion\n"
        "4. Linguistic Aspect: communication_style\n"
        "Ground every dimension in the speaker's historical anchor and the visible conversation history.\n"
        "Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."
    ),
    "humanlm_state_system_ca": (
        "You are implementing HumanLM latent state alignment (Wu et al., 2026) for user simulation.\n"
        "Before generating a response as the target speaker, infer the target speaker's current internal latent state\n"
        "along six psychologically grounded dimensions across four aspects:\n"
        "1. Cognitive Aspect: belief, goal\n"
        "2. Normative Aspect: value, stance\n"
        "3. Affective Aspect: emotion\n"
        "4. Linguistic Aspect: communication_style\n"
        "Ground every dimension in the speaker's historical anchor and the visible conversation history.\n"
        "IMPORTANT: Do NOT default the `emotion` field to joy, happiness, or enthusiasm; treat neutral, calm, or understated as the default unless explicit positive or negative affect is clearly evidenced in both the immediate turn and the speaker's historical anchor.\n"
        "Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."
    ),
    "humanlm_state_user": (
        "TARGET SPEAKER: {speaker}\n\n"
        "SPEAKER HISTORICAL ANCHOR (from prior conversations):\n"
        "{anchor_block}\n\n"
        "CONVERSATION HISTORY:\n"
        "{history}\n\n"
        "CURRENT SESSION: {current_session}\n\n"
        "Infer {speaker}'s current 6-dimension latent state JSON for this turn. Return JSON only."
    ),
    "ca_clause": (
        "AFFECT CALIBRATION CONSTRAINT:\n"
        "- Do NOT default to positive, cheerful, upbeat, enthusiastic, or joyful language.\n"
        "- Treat a restrained, low-key, neutral, or matter-of-fact tone as your default baseline.\n"
        "- Avoid reflexive politeness fillers, praise, cheerleading, exclamation marks, or upbeat closings (such as \"That's awesome!\", \"I'm so glad!\", \"Haha!\", \"Love that!\", \"Sounds great!\").\n"
        "- Express clear positive sentiment or joy ONLY when the immediate turn AND the speaker's user model provide explicit, unmistakable evidence that the speaker would genuinely express joy here; otherwise stay neutral, dry, understated, or match any negative/serious/uncertain affect present."
    ),
    "rule_ab_clause": (
        "\nADDITIONAL CONSTRAINTS FOR THIS MESSAGE:\n"
        "The partner's most recent message does not ask you a question. Therefore:\n"
        "(1) do not include any first-person statement about your own feelings, preferences,\n"
        "    intentions, motivations, or self-observation (for example \"I think I'll ...\",\n"
        "    \"I should probably ...\", \"I'm the opposite ...\", \"for me ...\");\n"
        "(2) do not add new information, a new topic, advice, or an elaboration of your own,\n"
        "    and do not confirm or restate what the partner already said. Give only a brief\n"
        "    reaction that stays inside what the partner already said.\n"
    ),
}


def load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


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


def format_history(
    turns: list[dict[str, Any]],
    speaker: str,
    mask_self_turns: bool = False,
    max_cb_turns: int = 0,
) -> str:
    filtered = turns
    if mask_self_turns:
        if max_cb_turns > 0:
            # Keep last max_cb_turns partner turns (preserving order)
            partner_turns = [t for t in turns if t["speaker"].casefold() != speaker.casefold()]
            keep = set(id(t) for t in partner_turns[-max_cb_turns:])
            filtered = [t for t in turns if id(t) in keep]
    elif max_cb_turns > 0:
        filtered = turns[-max_cb_turns:]

    if not filtered:
        return "(conversation start — no prior messages)"
    lines = []
    prev_sess = ""
    for t in filtered:
        sid = str(t["session_id"])
        if sid != prev_sess:
            lines.append(f"--- {sid} ---")
            prev_sess = sid
        if mask_self_turns and t["speaker"].casefold() == speaker.casefold():
            lines.append(f"{t['speaker']}: [previous reply omitted]")
        else:
            lines.append(f"{t['speaker']}: {t['content']}")
    return "\n".join(lines)


def resolve_ids(cfg: dict[str, Any], records: dict[str, dict]) -> list[str]:
    preset = cfg.get("ids_preset", "stratified150")
    if preset == "all519":
        ids = json.loads((OURS_DIR / "frozen_refs/all519_ids.json").read_text(encoding="utf-8"))
    elif preset == "stratified150":
        ids = json.loads((OURS_DIR / "frozen_refs/a1_ids_150.json").read_text(encoding="utf-8"))
    else:
        p = Path(preset)
        if not p.is_absolute():
            p = REPO_ROOT / p
        ids = json.loads(p.read_text(encoding="utf-8"))

    speakers_filter = cfg.get("speakers") or []
    if speakers_filter:
        wanted = {s.casefold() for s in speakers_filter}
        ids = [i for i in ids if i in records and records[i]["speaker"].casefold() in wanted]

    limit = int(cfg.get("limit", 0) or 0)
    if limit > 0:
        ids = ids[:limit]
    return ids


def run_generation_stage(cfg: dict[str, Any], work_dir: Path, ids: list[str], records: dict[str, dict]) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    ds = REPO_ROOT / "dataset"
    self_domains = json.loads((OURS_DIR / "frozen_refs/self_domains.json").read_text(encoding="utf-8"))
    profiles_dir = Path(cfg.get("profiles_dir") or (BASE_DIR / "profiles"))
    if not profiles_dir.is_absolute():
        profiles_dir = REPO_ROOT / profiles_dir

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(
                chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True
            ):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    model = str(cfg.get("model", "deepseek-v4-flash-0731"))
    temperature = float(cfg.get("temperature", 0.6))
    top_p = float(cfg.get("top_p", 0.9))
    max_tokens = int(cfg.get("max_tokens", 300))
    enable_thinking = bool(cfg.get("enable_thinking", False))
    state_temp = float(cfg.get("state_temperature", 0.2))
    state_max_tokens = int(cfg.get("state_max_tokens", 450))
    workers = max(1, int(cfg.get("workers", 10)))
    mask_self = bool(cfg.get("mask_self_turns", False))
    max_cb_turns = int(cfg.get("max_cb_turns", 0) or 0)
    apply_rule_ab = bool(cfg.get("apply_rule_ab", True))
    rag_topk = max(1, int(cfg.get("rag_topk", 3) or 3))
    aum_budget = max(1, int(cfg.get("aum_budget", 3) or 3))

    prompts = cfg.get("prompts", {})
    gen_sys_tmpl = prompts.get("gen_system_prompt", DEFAULT_PROMPTS["gen_system_orig"])
    gen_usr_tmpl = prompts.get("gen_user_template", DEFAULT_PROMPTS["gen_user_template"])
    hlm_sys = prompts.get("humanlm_state_system", DEFAULT_PROMPTS["humanlm_state_system_orig"])
    hlm_usr_tmpl = prompts.get("humanlm_state_user", DEFAULT_PROMPTS["humanlm_state_user"])
    ours_extra_sys = prompts.get("ours_v9ab_extra_system", "").strip()
    rule_ab_clause = prompts.get("rule_ab_clause", DEFAULT_PROMPTS["rule_ab_clause"])

    backend = ours._backend_from_env(model)
    methods: list[str] = list(cfg.get("methods", ["memory", "rag", "phf", "aum", "humanlm"]))

    loaded_profiles: dict[str, Any] = {}
    if "memory" in methods:
        loaded_profiles["memory"] = json.loads((profiles_dir / "memory_profiles.json").read_text(encoding="utf-8"))
    if "rag" in methods:
        loaded_profiles["rag"] = json.loads((profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8"))
    if "phf" in methods:
        loaded_profiles["phf"] = json.loads((profiles_dir / "phf_profiles.json").read_text(encoding="utf-8"))
    if "aum" in methods:
        loaded_profiles["aum"] = json.loads((profiles_dir / "aum_selected.json").read_text(encoding="utf-8"))
    if "humanlm" in methods:
        loaded_profiles["humanlm"] = json.loads((profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8"))

    for method in methods:
        out_dir = work_dir / "out" / method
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
        print(f"[GEN:{method}] ids={len(ids)} done={len(done)} todo={len(todo)} temp={temperature} top_p={top_p} max_tok={max_tokens} mask_self={mask_self} max_cb={max_cb_turns}", flush=True)
        if not todo:
            continue

        lock = threading.Lock()
        fh = out_path.open("a", encoding="utf-8")
        cnt = {"n": 0, "err": 0}
        t0 = time.time()

        def work(rid: str, m: str = method) -> dict[str, Any]:
            point, spk = points[rid]
            ctx = point["context_turns"]
            hist = format_history(ctx, spk, mask_self_turns=mask_self, max_cb_turns=max_cb_turns)
            spoke = ours._target_spoke_in_session(ctx, spk, point["target_session"])
            extra: dict[str, Any] = {}
            try:
                if m == "ours_v9ab":
                    rec = records[rid]
                    sit = rec["situation"]
                    na = rec["next_action"]
                    beh_sd = ours._behavioral_self_domain(self_domains[spk])
                    sys_p = ours.GENERATION_SYSTEM_TEMPLATE.format(speaker=spk)
                    if ours_extra_sys:
                        sys_p = sys_p + "\n\n" + ours_extra_sys.format(speaker=spk)
                    usr_p = ours.GENERATION_USER_TEMPLATE.format(
                        speaker=spk,
                        history=hist,
                        current_session=point["target_session"],
                        target_spoke_in_current_session=spoke,
                        behavioral_self_domain=ours._json(beh_sd),
                        situation=ours._json(sit),
                        next_action=ours._json(na),
                        action_contract=ours._action_contract(na["primary_move"], na["continuation_move"]),
                    )
                    last = ctx[-1]["content"] if ctx else ""
                    if apply_rule_ab and ("?" not in last):
                        usr_p = usr_p + rule_ab_clause
                else:
                    sys_p = gen_sys_tmpl.format(speaker=spk)
                    if m == "memory":
                        hdr = f"HISTORICAL USER MEMORY FOR {spk}"
                        blk = json.dumps(loaded_profiles["memory"][spk]["profile"], ensure_ascii=False, indent=2)
                    elif m == "rag":
                        hdr = f"RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {spk}"
                        blk = "\n".join(f"{k}. {c['text']}" for k, c in enumerate(loaded_profiles["rag"][rid][:rag_topk], 1))
                    elif m == "phf":
                        hdr = f"HIERARCHICAL USER MODEL FOR {spk} (Practice-Habitus-Field)"
                        p = loaded_profiles["phf"][spk]["profile"]
                        blk = json.dumps(
                            {"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")},
                            ensure_ascii=False,
                            indent=2,
                        )
                    elif m == "aum":
                        hdr = f"ATOMIC USER MODEL FOR {spk} (Selected Fields Across 5 Layers)"
                        blk = json.dumps(loaded_profiles["aum"][rid][:aum_budget], ensure_ascii=False, indent=2)
                    elif m == "humanlm":
                        anchor_blk = json.dumps(loaded_profiles["humanlm"][spk]["profile"], ensure_ascii=False, indent=2)
                        st_res = backend.chat(
                            hlm_sys,
                            hlm_usr_tmpl.format(
                                speaker=spk,
                                anchor_block=anchor_blk,
                                history=hist,
                                current_session=point["target_session"],
                            ),
                            temperature=state_temp,
                            top_p=top_p,
                            max_tokens=state_max_tokens,
                            enable_thinking=enable_thinking,
                        )
                        st_obj = parse_json_obj(st_res.content)
                        extra["latent_state"] = st_obj
                        hdr = f"SPEAKER ANCHOR & INFERRED 6-DIMENSION LATENT STATE FOR {spk} (HumanLM)"
                        blk = json.dumps(
                            {"anchor": loaded_profiles["humanlm"][spk]["profile"], "latent_state": st_obj},
                            ensure_ascii=False,
                            indent=2,
                        )
                    elif m == "ours_bare":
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
                        raise ValueError(f"Unknown method: {m}")

                    usr_p = gen_usr_tmpl.format(
                        profile_header=hdr,
                        profile_block=blk,
                        history=hist,
                        current_session=point["target_session"],
                        target_spoke_in_current_session=spoke,
                        speaker=spk,
                    )

                res = backend.chat(
                    sys_p,
                    usr_p,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                )
                msg = ours._normalize_generated_message(res.content, spk)
                out = {
                    "result_id": rid,
                    "speaker": spk,
                    "arm": m,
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
                    "arm": m,
                    "generated_message": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(work, i) for i in todo]):
                item = fut.result()
                with lock:
                    cnt["n"] += 1
                    if item.get("error"):
                        cnt["err"] += 1
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                    fh.flush()
                    if cnt["n"] % 25 == 0 or cnt["n"] == len(todo):
                        print(f"[GEN:{method}] {cnt['n']}/{len(todo)} err={cnt['err']} ({time.time()-t0:.1f}s)", flush=True)
        fh.close()
        rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
        print(f"[GEN:{method}] DONE ok={ok}/{len(ids)} elapsed={time.time()-t0:.1f}s", flush=True)


def run_summary_stage(cfg: dict[str, Any], work_dir: Path, ids: list[str], records: dict[str, dict]) -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT))
    from src.metrics import compute_rouge_l

    ref_j = {
        json.loads(l)["result_id"]: json.loads(l)
        for l in (OURS_DIR / "frozen_refs/ref_judge_scored.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    id_set = set(ids)
    methods: list[str] = list(cfg.get("methods", []))

    def mf1(yt: list[str], yp: list[str]) -> float:
        labs = sorted(set(yt))
        f1s = []
        for lb in labs:
            tp = sum(1 for a, b in zip(yt, yp) if a == lb and b == lb)
            fp = sum(1 for a, b in zip(yt, yp) if a != lb and b == lb)
            fn = sum(1 for a, b in zip(yt, yp) if a == lb and b != lb)
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        return st.mean(f1s) if f1s else 0.0

    def eval_one(label: str, gen_p: Path, ann_p: Path, bs_p: Path, jck_p: Path) -> dict[str, Any]:
        if not gen_p.exists():
            return {"missing": True}
        gen = {json.loads(l)["result_id"]: json.loads(l) for l in gen_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        ann = json.loads(ann_p.read_text(encoding="utf-8")) if ann_p.exists() else {}
        bs_raw = json.loads(bs_p.read_text(encoding="utf-8")) if bs_p.exists() else {}
        bs = bs_raw["ruleAB-r2"] if isinstance(bs_raw, dict) and "ruleAB-r2" in bs_raw else bs_raw
        jck = json.loads(jck_p.read_text(encoding="utf-8")) if jck_p.exists() else {}

        per = defaultdict(lambda: defaultdict(list))
        lens, s_gt, s_pr, e_gt, e_pr = [], [], [], [], []
        sc, ec = Counter(), Counter()
        j_ok = 0
        for i in id_set:
            if i not in records or i not in gen or not gen[i].get("generated_message"):
                continue
            rec = records[i]
            s = rec["speaker"]
            gm = gen[i]["generated_message"]
            lens.append(len(gm))
            per[s]["Lex"].append(compute_rouge_l(rec["ground_truth"], gm))
            if i in bs:
                per[s]["Sem"].append(bs[i])
            if i in ann:
                r = rec["local_labels"]["reference"]
                sc[ann[i]["sentiment"]] += 1
                ec[ann[i]["emotion"]] += 1
                s_gt.append(r["sentiment"]); s_pr.append(ann[i]["sentiment"])
                e_gt.append(r["emotion"]); e_pr.append(ann[i]["emotion"])
                per[s]["Sent"].append(float(r["sentiment"] == ann[i]["sentiment"]))
                per[s]["Emo"].append(float(r["emotion"] == ann[i]["emotion"]))
                per[s]["Int"].append(abs(r["intimacy"] - ann[i]["intimacy"]))
            if f"{i}:reflectiveness" in jck and f"{i}:grounding" in jck and f"{i}:empathy" in jck:
                j_ok += 1
                rr = ref_j[i]["reference"]
                per[s]["Refl"].append(float(bool(jck[f"{i}:reflectiveness"]) == bool(rr["reflectiveness"])))
                per[s]["Grnd"].append(float(bool(jck[f"{i}:grounding"]) == bool(rr["grounding"])))
                per[s]["Emp"].append(abs(sum(jck[f"{i}:empathy"].values()) - sum(rr["empathy"].values())))

        cols = ["Lex", "Sem", "Refl", "Grnd", "Sent", "Emo", "Int", "Emp"]
        macro, sd = {}, {}
        for c in cols:
            vals = [st.mean(per[s][c]) for s in per if per[s].get(c)]
            macro[c] = round(st.mean(vals), 4) if vals else None
            sd[c] = round(st.stdev(vals), 4) if len(vals) >= 2 else None
        tot = max(1, len(lens))
        return {
            "label": label,
            "n": len(lens),
            "j_ok": j_ok,
            "macro": macro,
            "std_n1": sd,
            "avg_chars": round(st.mean(lens), 1) if lens else 0.0,
            "pos_rate": round(sc["positive"] / tot, 4) if sc else None,
            "joy_rate": round(ec["joy"] / tot, 4) if ec else None,
            "sent_macro_f1": round(mf1(s_gt, s_pr), 4) if s_gt else None,
            "emo_macro_f1": round(mf1(e_gt, e_pr), 4) if e_gt else None,
        }

    out: dict[str, Any] = {"run_name": cfg.get("run_name", work_dir.name), "n_target": len(ids), "arms": {}}
    for m in methods:
        out["arms"][m] = eval_one(
            m,
            work_dir / "out" / m / "generated.jsonl",
            work_dir / "out" / m / "local_annotations.json",
            work_dir / "out" / m / "bertscore_f1.json",
            work_dir / "out" / f"judge-{m}" / "checkpoint.json",
        )
    out["reference_ours_v9ab"] = eval_one(
        "Ref: Orig-Ours (V9+AB)",
        OURS_DIR / "results/predictions.jsonl",
        OURS_DIR / "results/local_annotations.json",
        OURS_DIR / "results/bertscore_f1.json",
        OURS_DIR / "results/judge_checkpoint.json",
    )

    (work_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY TABLE ===", flush=True)
    cols = ["Lex", "Sem", "Refl", "Grnd", "Sent", "Emo", "Int", "Emp"]
    print("Method               " + " ".join(f"{c:>10s}" for c in cols) + " | n   chars  pos%  joy%", flush=True)
    for key, row in list(out["arms"].items()) + [("Ref: Orig-Ours", out["reference_ours_v9ab"])]:
        if row.get("missing"):
            continue
        cells = []
        for c in cols:
            v, s = row["macro"].get(c), row["std_n1"].get(c)
            cells.append(f"{v:.2f}±{s:.2f}" if (v is not None and s is not None) else (f"{v:.3f}" if v is not None else "   -     "))
        pos_s = f"{row['pos_rate']*100:4.1f}%" if row.get("pos_rate") is not None else "  -  "
        joy_s = f"{row['joy_rate']*100:4.1f}%" if row.get("joy_rate") is not None else "  -  "
        print(f"{key:20s} " + " ".join(f"{x:>10s}" for x in cells) + f" | {row['n']:3d} {row['avg_chars']:5.1f} {pos_s} {joy_s}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    env_file = Path(cfg.get("env_file") or (EXP_DIR / ".env"))
    if not env_file.is_absolute():
        env_file = REPO_ROOT / env_file
    load_dotenv_file(env_file)

    run_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(cfg.get("run_name", "custom_run"))).strip("_") or "custom_run"
    work_dir = Path(cfg.get("work_dir") or (EXP_DIR / "work_runs" / run_name))
    if not work_dir.is_absolute():
        work_dir = REPO_ROOT / work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    records = {
        json.loads(l)["result_id"]: json.loads(l)
        for l in (OURS_DIR / "frozen_refs/results_with_local_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    ids = resolve_ids(cfg, records)
    methods = list(cfg.get("methods", []))
    py_api = str(cfg.get("py_api") or sys.executable)
    py_eval = str(cfg.get("py_eval") or sys.executable)
    judge_model = str(cfg.get("judge_model", "gpt-4o-mini-2024-07-18"))
    judge_workers = int(cfg.get("judge_workers", 12))

    print(f"=== REALTALK RUNNER: {run_name} ===", flush=True)
    print(f"work_dir   : {work_dir}", flush=True)
    print(f"methods    : {methods}", flush=True)
    print(f"n_messages : {len(ids)} (preset={cfg.get('ids_preset')}, limit={cfg.get('limit', 0)})", flush=True)
    print(f"gen_model  : {cfg.get('model')} | temp={cfg.get('temperature')} top_p={cfg.get('top_p')} max_tokens={cfg.get('max_tokens')}", flush=True)
    print(f"retrieval  : rag_topk={cfg.get('rag_topk', 3)} aum_budget={cfg.get('aum_budget', 3)} phf_topk={cfg.get('phf_topk', 2)} rebuild={cfg.get('rebuild_retrieval', False)}", flush=True)
    print(f"context    : mask_self_turns={cfg.get('mask_self_turns')} max_cb_turns={cfg.get('max_cb_turns')}", flush=True)
    print(f"stages     : gen={cfg.get('run_gen', True)} local5={cfg.get('run_local5', True)} judge={cfg.get('run_judge', True)} summary={cfg.get('run_summary', True)}", flush=True)
    print(f"env_keys   : OURS={'SET' if os.environ.get('REALTALK_OURS_API_KEY') else 'MISSING'} | JUDGE={'SET' if os.environ.get('REALTALK_JUDGE_API_KEY') else 'MISSING'}", flush=True)

    if args.dry_run:
        print("\n[DRY-RUN] Config validated successfully. No API calls were made.", flush=True)
        return

    if cfg.get("rebuild_retrieval", False):
        print("\n=== [STAGE 0] Rebuild Contriever Retrieval & PHF Field ===", flush=True)
        import shutil
        run_prof = work_dir / "profiles"
        run_prof.mkdir(parents=True, exist_ok=True)
        src_prof = Path(cfg.get("profiles_dir") or (BASE_DIR / "profiles"))
        if not src_prof.is_absolute():
            src_prof = REPO_ROOT / src_prof
        for fn in ("memory_profiles.json", "phf_stage1.json", "aum_profiles.json", "humanlm_profiles.json"):
            if (src_prof / fn).exists() and not (run_prof / fn).exists():
                shutil.copy2(src_prof / fn, run_prof / fn)
        subprocess.run(
            [
                py_eval,
                str(BASE_DIR / "scripts/build_retrieval.py"),
                "--repo", str(REPO_ROOT),
                "--dataset", str(REPO_ROOT / "dataset"),
                "--profiles-dir", str(run_prof),
                "--rag-topk", str(int(cfg.get("rag_topk", 3) or 3)),
                "--aum-budget", str(int(cfg.get("aum_budget", 3) or 3)),
                "--phf-topk", str(int(cfg.get("phf_topk", 2) or 2)),
            ],
            check=True,
        )
        if "phf" in methods:
            subprocess.run(
                [
                    py_api,
                    str(BASE_DIR / "scripts/build_profiles.py"),
                    "--repo", str(REPO_ROOT),
                    "--dataset", str(REPO_ROOT / "dataset"),
                    "--output-dir", str(run_prof),
                    "--phase", "phf_field",
                    "--model", str(cfg.get("model", "deepseek-v4-flash-0731")),
                    "--workers", "4",
                ],
                check=True,
            )
        cfg["profiles_dir"] = str(run_prof)

    if cfg.get("run_gen", True):
        print("\n=== [STAGE 1] Generation ===", flush=True)
        run_generation_stage(cfg, work_dir, ids, records)

    if cfg.get("run_local5", True):
        print("\n=== [STAGE 2] Local 5 Metrics (ROUGE-L / BERTScore / CardiffNLP) ===", flush=True)
        cmd = [
            py_eval,
            str(BASE_DIR / "scripts/eval_all8.py"),
            "--mode", "local5",
            "--repo", str(REPO_ROOT),
            "--frozen", str(OURS_DIR / "frozen_refs"),
            "--work-dir", str(work_dir),
            "--methods", ",".join(methods),
        ]
        subprocess.run(cmd, check=True)

    if cfg.get("run_judge", True):
        print("\n=== [STAGE 3] GPT Judge 3 Metrics ===", flush=True)
        for m in methods:
            gen_p = work_dir / "out" / m / "generated.jsonl"
            if not gen_p.exists():
                print(f"[JUDGE:{m}] skipped (missing {gen_p})", flush=True)
                continue
            cmd = [
                py_api,
                str(OURS_DIR / "judge_arm.py"),
                "--repo", str(REPO_ROOT),
                "--dataset", str(REPO_ROOT / "dataset"),
                "--frozen-local", str(OURS_DIR / "frozen_refs/results_with_local_metrics.jsonl"),
                "--ref-judge", str(OURS_DIR / "frozen_refs/ref_judge_scored.jsonl"),
                "--prompt-dir", str(OURS_DIR / "prompts/paper-align"),
                "--gen", str(gen_p),
                "--out", str(work_dir / "out" / f"judge-{m}"),
                "--label", f"{run_name}:{m}",
                "--model", judge_model,
                "--workers", str(judge_workers),
            ]
            subprocess.run(cmd, check=True)

    if cfg.get("run_summary", True):
        print("\n=== [STAGE 4] Summarize 8 Metrics ===", flush=True)
        run_summary_stage(cfg, work_dir, ids, records)

    print(f"\n=== ALL_STAGES_DONE ({work_dir}) ===", flush=True)


if __name__ == "__main__":
    main()
