#!/usr/bin/env python3
"""S1 + S2 Stress Test (1-Session Sparse Ca + Self-Masked Last-2 Partner Turns).

100% UNIFORM stress applied identically across all 6 user models:
  - S2 (Sparse Profiling): ALL 6 methods (including Ours!) build their user model
    strictly from Ca Session 1 ONLY (cutting ~2/3 of profiling evidence).
  - S1 (Short Masked Context): In Cb, ALL target-speaker turns are omitted AND
    only the partner's last 2 causal turns are visible.
  - Shared Minimal Prompt: Exact same 3-line System Prompt (no Rule A+B / no Decision).
  - Exact same 150 stratified IDs (a1_ids_150.json) and official 8-metric evaluation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


GEN_SYSTEM = """You are {speaker}. Continue the conversation.
Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.
Output only the message, not the speaker name."""

USER_TMPL = """{profile_header}:
{profile_block}

RECENT PARTNER MESSAGES (your own earlier replies and older history are omitted; rely on your user model for your voice and style):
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
Ground every dimension in the speaker's historical anchor and the visible recent partner messages.
Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."""

HUMANLM_STATE_USER = """TARGET SPEAKER: {speaker}

SPEAKER HISTORICAL ANCHOR (from prior session 1):
{anchor_block}

RECENT PARTNER MESSAGES (target speaker's earlier replies omitted):
{history}

CURRENT SESSION: {current_session}

Infer {speaker}'s current 6-dimension latent state JSON for this turn. Return JSON only."""


def last_k_partner_turns(turns: list[dict[str, Any]], speaker: str, k: int = 2) -> str:
    partner_turns = [t for t in turns if t["speaker"].casefold() != speaker.casefold()]
    kept = partner_turns[-k:] if partner_turns else []
    if not kept:
        return "(conversation start — no prior partner messages)"
    lines = []
    prev_sess = ""
    for t in kept:
        sid = str(t["session_id"])
        if sid != prev_sess:
            lines.append(f"--- {sid} ---")
            prev_sess = sid
        lines.append(f"{t['speaker']}: {t['content']}")
    return "\n".join(lines)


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


def phase_profiles_s1(args: argparse.Namespace) -> None:
    """Build 1-session Ca profiles for memory, phf_stage1, aum, humanlm, AND ours_self_domain."""
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.tools_dir))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    ps = importlib.import_module("src.experiments.persona_simulation")
    utils = importlib.import_module("src.utils")
    bp = importlib.import_module("build_profiles")

    backend = ours._backend_from_env(args.model)
    pdir = args.work_dir / "profiles_s2_1sess"
    pdir.mkdir(parents=True, exist_ok=True)
    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")

    splits = []
    for split in proto.select_realtalk_splits(ds):
        ca_chat = utils.load_json(str(ds / split["train_chat"]))
        cb_chat = utils.load_json(str(ds / split["test_chat"]))
        first1 = set(ps.session_keys(ca_chat)[:1])
        ca_turns = [
            t
            for t in proto.protocol_turns(ca_chat, merge_adjacent_bubbles=True)
            if t["session_id"] in first1
        ]
        cb_speakers = proto.message_speakers(cb_chat)
        partner = [s for s in cb_speakers if s.casefold() != split["speaker"].casefold()][0]
        splits.append({
            "speaker": split["speaker"],
            "train_chat": split["train_chat"],
            "cb_partner": partner,
            "ca_turns": ca_turns,
            "ca_text": ours._turns_with_session_boundaries(ca_turns),
        })

    # 1) Standard 4 baseline stage-1 profiles from Ca Session 1 ONLY
    specs = [
        ("memory_profiles.json", bp.MEMORY_SYSTEM, bp.MEMORY_USER, 1000),
        ("phf_stage1.json", bp.PHF_STAGE1_SYSTEM, bp.PHF_STAGE1_USER, 1000),
        ("aum_profiles.json", bp.AUM_SYSTEM, bp.AUM_USER, 1400),
        ("humanlm_profiles.json", bp.HUMANLM_ANCHOR_SYSTEM, bp.HUMANLM_ANCHOR_USER, 800),
    ]
    for fname, sys_p, usr_t, max_tok in specs:
        out_path = pdir / fname
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        todo = [s for s in splits if s["speaker"] not in existing]
        print(f"[S2-1sess {fname}] todo={len(todo)}", flush=True)

        def run_one(item):
            usr = usr_t.format(speaker=item["speaker"], ca_text=item["ca_text"]).replace("First 3 sessions", "First 1 session")
            obj = bp.chat_json(backend, sys_p, usr, max_tokens=max_tok)
            return item["speaker"], {
                "speaker": item["speaker"],
                "train_chat": item["train_chat"],
                "cb_partner": item["cb_partner"],
                "model": args.model,
                "profile": obj,
            }

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in as_completed([pool.submit(run_one, s) for s in todo]):
                spk, rec = fut.result()
                existing[spk] = rec
                out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) Ours 1-session Self Domain (fair S2 equivalent of Ours's Self Domain!)
    ours_path = pdir / "ours_self_domains_1sess.json"
    existing_ours = json.loads(ours_path.read_text(encoding="utf-8")) if ours_path.exists() else {}
    todo_ours = [s for s in splits if s["speaker"] not in existing_ours]
    print(f"[S2-1sess ours_self_domains_1sess.json] todo={len(todo_ours)}", flush=True)

    def run_ours_sd(item):
        spk = item["speaker"]
        obs_stats = ours._observable_statistics(item["ca_turns"], spk)
        usr = ours.SELF_DOMAIN_USER_TEMPLATE.format(
            speaker=spk,
            session_count=1,
            full_context=item["ca_text"],
            observable_statistics=ours._json(obs_stats),
        )
        usr += "\nReturn ONLY a valid JSON object matching the Self Domain structure (identity_context, communication_signature, interaction_policy_prior, affective_social_signature, boundaries_and_uncertainty, observable_statistics)."
        obj = bp.chat_json(backend, ours.SELF_DOMAIN_SYSTEM_PROMPT, usr, max_tokens=1400)
        obj["observable_statistics"] = obs_stats
        return spk, obj

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(run_ours_sd, s) for s in todo_ours]):
            spk, obj = fut.result()
            existing_ours[spk] = obj
            ours_path.write_text(json.dumps(existing_ours, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Stage 1 (1-session Ca) profiles complete!", flush=True)


def phase_retrieval_s1s2(args: argparse.Namespace) -> None:
    """Build contriever retrieval over Ca Session 1 ONLY + last-2 partner turns queries."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.tools_dir))
    _stub = types.ModuleType("src.llm_client")
    _stub.LLMClient = object
    sys.modules["src.llm_client"] = _stub
    proto = importlib.import_module("src.experiments.exp1_protocol")
    ps = importlib.import_module("src.experiments.persona_simulation")
    utils = importlib.import_module("src.utils")
    br = importlib.import_module("build_retrieval")

    pdir = args.work_dir / "profiles_s2_1sess"
    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")
    ids150 = set(json.loads((args.work_dir / "a1_ids_150.json").read_text(encoding="utf-8")))

    tokenizer = AutoTokenizer.from_pretrained("facebook/contriever")
    model = AutoModel.from_pretrained("facebook/contriever")
    model.eval()

    splits = proto.select_realtalk_splits(ds)
    phf_s1 = json.loads((pdir / "phf_stage1.json").read_text(encoding="utf-8"))
    aum_all = json.loads((pdir / "aum_profiles.json").read_text(encoding="utf-8"))

    # PHF neighbors (1-session Ca only)
    speakers = [s["speaker"] for s in splits]
    phf_vecs = br.encode_texts(tokenizer, model, [json.dumps(phf_s1[sp]["profile"], ensure_ascii=False) for sp in speakers])
    sim_mat = phf_vecs @ phf_vecs.T
    phf_neighbors = {}
    for i, spk in enumerate(speakers):
        cbp = phf_s1[spk]["cb_partner"].casefold()
        cands = [
            {"speaker": other, "cosine": round(float(sim_mat[i, j]), 4)}
            for j, other in enumerate(speakers)
            if other.casefold() not in (spk.casefold(), cbp)
        ]
        cands.sort(key=lambda x: x["cosine"], reverse=True)
        phf_neighbors[spk] = cands[:3]
    (pdir / "phf_neighbors.json").write_text(json.dumps(phf_neighbors, ensure_ascii=False, indent=2), encoding="utf-8")

    # RAG (1-session Ca chunks) & AUM (top-8 budgeted fields) queried strictly on last-2 partner turns
    rag_ret = {}
    aum_sel = {}
    for split in splits:
        spk = split["speaker"]
        ca_chat = utils.load_json(str(ds / split["train_chat"]))
        cb_chat = utils.load_json(str(ds / split["test_chat"]))
        first1 = set(ps.session_keys(ca_chat)[:1])
        ca_turns = [t for t in proto.protocol_turns(ca_chat, merge_adjacent_bubbles=True) if t["session_id"] in first1]
        ca_chunks = []
        for k, turn in enumerate(ca_turns):
            if turn["speaker"].casefold() != spk.casefold():
                continue
            parts = []
            if k > 0 and ca_turns[k - 1]["session_id"] == turn["session_id"]:
                prev = ca_turns[k - 1]
                parts.append(f"{prev['speaker']}: {prev['content']}")
            parts.append(f"{turn['speaker']}: {turn['content']}")
            ca_chunks.append({"turn_id": turn["turn_id"], "text": f"[{turn['session_id']}] " + " | ".join(parts)})
        ca_vecs = br.encode_texts(tokenizer, model, [c["text"] for c in ca_chunks])

        aum_items = br.flatten_aum_fields(aum_all[spk]["profile"])
        aum_vecs = br.encode_texts(tokenizer, model, [x["text"] for x in aum_items])

        points = proto.build_message_level_points(cb_chat, spk, test_sessions=3, merge_adjacent_bubbles=True)
        rids, queries = [], []
        for p in points:
            rid = f"{br.speaker_id(spk)}:{p['sample_id']}"
            if rid not in ids150:
                continue
            rids.append(rid)
            q = last_k_partner_turns(p["context_turns"], spk, k=2)
            queries.append(q)
        q_vecs = br.encode_texts(tokenizer, model, queries)

        rag_sims = q_vecs @ ca_vecs.T
        topk = min(6, len(ca_chunks))
        for r_i, rid in enumerate(rids):
            order = np.argsort(-rag_sims[r_i])[:topk]
            rag_ret[rid] = [{"turn_id": ca_chunks[c]["turn_id"], "score": round(float(rag_sims[r_i, c]), 4), "text": ca_chunks[c]["text"]} for c in order]

        aum_sims = q_vecs @ aum_vecs.T
        style_idx = next((i for i, x in enumerate(aum_items) if x["key"] == "behavioral_layer.communication_style"), None)
        for r_i, rid in enumerate(rids):
            chosen = [style_idx] if style_idx is not None else []
            for c_i in np.argsort(-aum_sims[r_i]).tolist():
                if c_i not in chosen:
                    chosen.append(c_i)
                if len(chosen) >= 8:
                    break
            aum_sel[rid] = [{"layer": aum_items[c]["layer"], "field": aum_items[c]["field"], "value": aum_items[c]["value"]} for c in chosen]
        print(f"  S2-1sess {spk:12s} ca_chunks={len(ca_chunks):2d} aum_fields={len(aum_items):2d} q={len(rids)}", flush=True)

    (pdir / "rag_retrieved.json").write_text(json.dumps(rag_ret, ensure_ascii=False, indent=2), encoding="utf-8")
    (pdir / "aum_selected.json").write_text(json.dumps(aum_sel, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S1+S2 retrieval complete!", flush=True)


def phase_phf_field_s2(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.tools_dir))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    bp = importlib.import_module("build_profiles")

    backend = ours._backend_from_env(args.model)
    pdir = args.work_dir / "profiles_s2_1sess"
    s1 = json.loads((pdir / "phf_stage1.json").read_text(encoding="utf-8"))
    nb = json.loads((pdir / "phf_neighbors.json").read_text(encoding="utf-8"))
    out_path = pdir / "phf_profiles.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    todo = [spk for spk in s1 if spk not in existing]
    print(f"[S2-1sess phf_profiles.json] todo={len(todo)}", flush=True)

    def run_field(spk):
        peers = nb[spk]
        peer_blob = {p["speaker"]: s1[p["speaker"]]["profile"] for p in peers}
        usr = bp.PHF_FIELD_USER.format(
            speaker=spk,
            target_ph=json.dumps(s1[spk]["profile"], ensure_ascii=False, indent=2),
            peer_phs=json.dumps(peer_blob, ensure_ascii=False, indent=2),
        )
        field_obj = bp.chat_json(backend, bp.PHF_FIELD_SYSTEM, usr, max_tokens=800)
        return spk, {
            "speaker": spk,
            "profile": {
                "practice": s1[spk]["profile"].get("practice", {}),
                "habitus": s1[spk]["profile"].get("habitus", {}),
                "field": field_obj,
                "field_peer_speakers": [p["speaker"] for p in peers],
            },
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(run_field, spk) for spk in todo]):
            spk, rec = fut.result()
            existing[spk] = rec
            out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S2 PHF Field complete!", flush=True)


def phase_generate(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    pdir = args.work_dir / "profiles_s2_1sess"
    ds = (args.frozen / "dataset") if (args.frozen / "dataset").exists() else (args.repo / "dataset")
    ids = json.loads((args.work_dir / "a1_ids_150.json").read_text(encoding="utf-8"))

    records = {
        json.loads(l)["result_id"]: json.loads(l)
        for l in (((args.frozen / "local/results_with_local_metrics.jsonl") if (args.frozen / "local/results_with_local_metrics.jsonl").exists() else (args.frozen / "results_with_local_metrics.jsonl"))).read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    m = args.method
    mem_p = json.loads((pdir / "memory_profiles.json").read_text(encoding="utf-8")) if m == "memory" else {}
    rag_p = json.loads((pdir / "rag_retrieved.json").read_text(encoding="utf-8")) if m == "rag" else {}
    phf_p = json.loads((pdir / "phf_profiles.json").read_text(encoding="utf-8")) if m == "phf" else {}
    aum_p = json.loads((pdir / "aum_selected.json").read_text(encoding="utf-8")) if m == "aum" else {}
    hlm_p = json.loads((pdir / "humanlm_profiles.json").read_text(encoding="utf-8")) if m == "humanlm" else {}
    ours_sd = json.loads((pdir / "ours_self_domains_1sess.json").read_text(encoding="utf-8")) if m == "ours_bare" else {}

    out_dir = args.work_dir / "out" / f"s1s2-{m}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "generated.jsonl"
    done = {}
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
    print(f"[s1s2-{m}] ids={len(ids)} done={len(done)} todo={len(todo)}", flush=True)
    backend = ours._backend_from_env(args.model)
    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    cnt = {"n": 0, "err": 0}
    t0 = time.time()

    def work(rid):
        point, spk = points[rid]
        ctx = point["context_turns"]
        hist = last_k_partner_turns(ctx, spk, k=2)
        spoke = ours._target_spoke_in_session(ctx, spk, point["target_session"])
        sys_p = GEN_SYSTEM.format(speaker=spk)
        extra = {}
        try:
            if m == "memory":
                hdr, blk = f"HISTORICAL USER MEMORY FOR {spk} (1-Session)", json.dumps(mem_p[spk]["profile"], ensure_ascii=False, indent=2)
            elif m == "rag":
                hdr, blk = f"RETRIEVED HISTORICAL EXCHANGES FOR {spk} (1-Session)", "\n".join(f"{k}. {c['text']}" for k, c in enumerate(rag_p[rid], 1))
            elif m == "phf":
                p = phf_p[spk]["profile"]
                hdr, blk = f"HIERARCHICAL USER MODEL FOR {spk} (PHF, 1-Session)", json.dumps({"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")}, ensure_ascii=False, indent=2)
            elif m == "aum":
                hdr, blk = f"ATOMIC USER MODEL FOR {spk} (AUM, 1-Session)", json.dumps(aum_p[rid], ensure_ascii=False, indent=2)
            elif m == "humanlm":
                ab = json.dumps(hlm_p[spk]["profile"], ensure_ascii=False, indent=2)
                st_res = backend.chat(
                    HUMANLM_STATE_SYSTEM,
                    HUMANLM_STATE_USER.format(speaker=spk, anchor_block=ab, history=hist, current_session=point["target_session"]),
                    temperature=0.2, top_p=0.9, max_tokens=450, enable_thinking=False,
                )
                st_obj = parse_json_obj(st_res.content)
                extra["latent_state"] = st_obj
                hdr, blk = f"SPEAKER ANCHOR & 6-DIM LATENT STATE FOR {spk} (HumanLM, 1-Session)", json.dumps({"anchor": hlm_p[spk]["profile"], "latent_state": st_obj}, ensure_ascii=False, indent=2)
            elif m == "ours_bare":
                hdr, blk = f"INNER-WORLD USER MODEL FOR {spk} (Self Domain, 1-Session)", json.dumps(ours_sd[spk], ensure_ascii=False, indent=2)
            else:
                raise ValueError(m)

            usr_p = USER_TMPL.format(
                profile_header=hdr,
                profile_block=blk,
                history=hist,
                current_session=point["target_session"],
                target_spoke_in_current_session=spoke,
                speaker=spk,
            )
            res = backend.chat(sys_p, usr_p, temperature=0.6, top_p=0.9, max_tokens=300, enable_thinking=False)
            msg = ours._normalize_generated_message(res.content, spk)
            out = {"result_id": rid, "speaker": spk, "arm": f"s1s2-{m}", "generated_message": msg, "raw": res.content, "model": res.model, "error": None}
            out.update(extra)
            return out
        except Exception as exc:  # noqa: BLE001
            return {"result_id": rid, "speaker": spk, "arm": f"s1s2-{m}", "generated_message": None, "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(work, i) for i in todo]):
            item = fut.result()
            with lock:
                cnt["n"] += 1
                if item.get("error"):
                    cnt["err"] += 1
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
                if cnt["n"] % 30 == 0 or cnt["n"] == len(todo):
                    print(f"[s1s2-{m}] {cnt['n']}/{len(todo)} err={cnt['err']} ({time.time()-t0:.1f}s)", flush=True)
    fh.close()
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    print(f"[s1s2-{m}] DONE ok={ok}/{len(ids)} elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("profiles", "retrieval", "phf_field", "generate"), required=True)
    ap.add_argument("--method", default="memory")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    ap.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parents[2] / "ours_v9_ruleab/frozen_refs")
    ap.add_argument("--tools-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    if args.phase == "profiles":
        phase_profiles_s1(args)
    elif args.phase == "retrieval":
        phase_retrieval_s1s2(args)
    elif args.phase == "phf_field":
        phase_phf_field_s2(args)
    elif args.phase == "generate":
        phase_generate(args)


if __name__ == "__main__":
    main()
