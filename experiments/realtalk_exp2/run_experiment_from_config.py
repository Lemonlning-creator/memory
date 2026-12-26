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
    "gen_system_ca3": (
        "You are {speaker}. Continue the conversation.\n"
        "Stay true to {speaker}'s perspective as shown in the user model and conversation history.\n"
        "STRICT VALENCE & AFFECT CALIBRATION (NO LENGTH LIMIT):\n"
        "- Adopt a strictly neutral, objective, analytical, matter-of-fact, slightly detached or reserved tone by default.\n"
        "- Do NOT default to positive sentiment, optimism, warmth, praise, encouragement, or cheerful validation.\n"
        "- Avoid exclamation marks (!), emojis, laughter (\"haha\", \"lol\"), upbeat adjectives (\"great\", \"awesome\", \"nice\", \"good\", \"amazing\", \"wonderful\", \"happy\", \"glad\", \"excited\", \"love\"), and reassuring/optimistic closings (\"good luck\", \"hope it goes well\", \"sounds good\", \"proud of you\", \"you got this\").\n"
        "- Do NOT mirror the partner's positive sentiment or enthusiasm; instead respond by noting factual details, practical considerations, caveats, follow-up observations, or realistic uncertainties in a neutral or understated tone.\n"
        "- Reflect negative, tired, frustrated, uncertain, or serious sentiment directly when present.\n"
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
    "humanlm_state_system_ca3": (
        "Before generating a response as the target speaker, infer the target speaker's current internal latent state\n"
        "along six dimensions across four aspects:\n"
        "1. Cognitive Aspect: belief, goal\n"
        "2. Normative Aspect: value, stance\n"
        "3. Affective Aspect: emotion\n"
        "4. Linguistic Aspect: communication_style\n"
        "Ground every dimension in the speaker's historical anchor and the visible conversation history.\n"
        "STRICT AFFECT & STANCE CALIBRATION:\n"
        "- Default `emotion` to \"neutral\", \"matter-of-fact\", \"analytical\", or \"reserved\".\n"
        "- Never set `emotion` to \"joy\", \"happy\", \"excited\", \"optimistic\", or \"enthusiastic\".\n"
        "- Prefer neutral, cautious, skeptical, tired, or negative affect whenever grounded in the turn.\n"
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
    "memory_extract_system": (
        "You are building a flat textual user memory bank from prior conversation logs.\n"
        "Extract observable user facts, personal preferences, hobbies/interests, relationships, daily routines,\n"
        "past experiences, recurring topics, and typical casual wording/tone strictly grounded in the target\n"
        "speaker's own messages. Do not invent facts or copy the partner's life details onto the target speaker.\n"
        "Return ONLY a valid JSON object with keys: memory_items (fixed 10 items), observed_style_notes (fixed 3 items)."
    ),
    "phf_stage1_system": (
        "You are implementing the Practice-Habitus-Field (PHF) hierarchical user modeling framework (Wang et al., 2026).\n"
        "Extract Practice (recurring_behaviors, turn_taking_moves, expressive_patterns) and Habitus\n"
        "(stable_dispositions, interpersonal_orientation, affective_tendencies, communication_cadence)\n"
        "strictly grounded in the target speaker's own messages. Return ONLY a valid JSON object."
    ),
    "phf_field_system": (
        "You are completing the third level — Collaborative Field — of PHF (Wang et al., 2026).\n"
        "Given the target speaker's Practice & Habitus alongside similar peer speakers' Practice & Habitus,\n"
        "synthesize shared_behavioral_regularities, conversational_norms, and group_alignment_summary.\n"
        "Return ONLY a valid JSON object."
    ),
    "aum_extract_system": (
        "You are constructing a five-layer Atomic User Model (AUM; Sankar et al., 2026) strictly grounded in\n"
        "the target speaker's own historical messages. Leave unsupported fields as empty string \"\".\n"
        "Layers: core_identity, psychological_layer, cognitive_experiential_layer, behavioral_layer,\n"
        "social_contextual_layer, cross_shell. Return ONLY a valid JSON object."
    ),
    "humanlm_anchor_system": (
        "You are summarizing a user's historical conversation into a concise speaker background and expression\n"
        "anchor for HumanLM (Wu et al., 2026): background_and_interests, core_values_and_beliefs,\n"
        "typical_emotional_tone, linguistic_and_pacing_style. Return ONLY a valid JSON object."
    ),
}

DEFAULT_PROMPTS_ZH: dict[str, str] = {
    "gen_system_orig": (
        "你现在扮演 {speaker}，继续这段对话。\n"
        "严格遵循用户画像与历史对话中展现的 {speaker} 的口吻、视角与自然聊天风格。\n"
        "请保持与对话相同的语言（英文）自然回复，仅输出消息正文，不要输出说话人名字。"
    ),
    "gen_system_ca": (
        "你现在扮演 {speaker}，继续这段对话。\n"
        "严格遵循用户画像与历史对话中展现的 {speaker} 的口吻、视角与自然聊天风格。\n"
        "【情感校准约束】：\n"
        "- 不要默认使用积极、热情、欢快、兴奋或讨好式的表达。\n"
        "- 将克制、平实、低调、中性的语气作为默认基线。\n"
        "- 避免条件反射式的客套夸赞、感叹号或热情收尾（例如 \"That's awesome!\"、\"I'm so glad!\"、\"Haha!\"、\"Love that!\"）。\n"
        "- 仅当当前这一轮对话与用户画像同时给出明确、无可置疑的证据表明 {speaker} 此刻确实开心/积极时，才表达积极或喜悦情绪；否则保持中性、平淡、克制，或如实匹配负面/严肃/不确定情绪。\n"
        "请保持与对话相同的语言（英文）自然回复，仅输出消息正文，不要输出说话人名字。"
    ),
    "gen_system_ca3": (
        "你是 {speaker}，请继续这段对话。\n"
        "保持用户模型和对话历史中展现的 {speaker} 的视角。\n"
        "【严格效价与情感校准（不限句长）】：\n"
        "- 默认采用严格中性、客观、分析性、就事论事、略带疏离或克制的语气；\n"
        "- 不要默认输出积极情感、乐观、热情、夸赞、鼓励或欢快的附和认同；\n"
        "- 避免感叹号（!）、表情、笑声（haha/lol）、积极形容词（great/awesome/nice/good/amazing/happy/glad/excited/love）及乐观安抚收尾（good luck/hope it goes well/sounds good/proud of you）；\n"
        "- 不要镜像附和对方的积极情绪或热情，改为中性客观地关注事实细节、现实考量、注意事项或不确定性；\n"
        "- 出现负面、疲惫、沮丧、不确定或严肃情绪时直接如实反映。\n"
        "请保持与对话相同的语言（英文）输出，仅输出消息正文，不要输出说话人名字。"
    ),
    "gen_system_a1n": (
        "你现在扮演 {speaker}，继续这段对话。\n"
        "默认采用平实、中性、就事论事的语气，不要默认欢快、不要滥用感叹号或客套热情。\n"
        "仅当用户画像和当前对话语境都强烈支撑时，才表达明显的积极或消极情绪。\n"
        "保持与对话相同的语言（英文）输出，仅输出消息正文，不要输出说话人名字。"
    ),
    "gen_user_template": (
        "【{profile_header}】：\n"
        "{profile_block}\n\n"
        "【当前对话历史】：\n"
        "{history}\n\n"
        "当前会话：{current_session}\n"
        "你在本会话中是否已发过言：{target_spoke_in_current_session}\n\n"
        "请以 {speaker} 的身份写出下一条自然回复（与原对话同语种，英文）。"
    ),
    "humanlm_state_system_orig": (
        "你正在实现 HumanLM（Wu et al., 2026）的潜状态对齐用户模拟。\n"
        "在以目标说话人身份生成回复前，先结合历史锚点与可见对话历史，推理目标说话人当前这一轮的 6 维内部潜状态：\n"
        "1. 认知层：belief（当前信念）、goal（当前沟通目标）\n"
        "2. 规范层：value（当前凸显价值观）、stance（对当前话题/伙伴的立场）\n"
        "3. 情感层：emotion（当前情绪及强度）\n"
        "4. 语言层：communication_style（本轮措辞、结构与节奏）\n"
        "仅返回一个合法 JSON 对象，键名必须为：belief, goal, value, stance, emotion, communication_style。"
    ),
    "humanlm_state_system_ca": (
        "你正在实现 HumanLM（Wu et al., 2026）的潜状态对齐用户模拟。\n"
        "在以目标说话人身份生成回复前，先结合历史锚点与可见对话历史，推理目标说话人当前这一轮的 6 维内部潜状态：\n"
        "1. 认知层：belief、goal\n"
        "2. 规范层：value、stance\n"
        "3. 情感层：emotion\n"
        "4. 语言层：communication_style\n"
        "【重要约束】：不要默认把 emotion 字段判成 joy / happy / excited；除非当前轮次与历史锚点同时给出明确证据，否则默认判为 neutral / calm / understated。\n"
        "仅返回一个合法 JSON 对象，键名必须为：belief, goal, value, stance, emotion, communication_style。"
    ),
    "humanlm_state_system_ca3": (
        "在以目标说话人身份生成回复前，先结合历史锚点与可见对话历史，沿 4 个层面 6 个维度推理当前内部潜状态：\n"
        "1. 认知层：belief, goal\n"
        "2. 规范层：value, stance\n"
        "3. 情感层：emotion\n"
        "4. 语言层：communication_style\n"
        "【严格情感与立场校准】：\n"
        "- 将 emotion 默认设为 neutral、matter-of-fact、analytical 或 reserved；\n"
        "- 绝不把 emotion 设为 joy、happy、excited、optimistic 或 enthusiastic；\n"
        "- 有依据时优先选用中性、谨慎、怀疑、疲惫或负面情绪。\n"
        "仅返回包含这 6 个键的合法 JSON 对象。"
    ),
    "humanlm_state_user": (
        "目标说话人：{speaker}\n\n"
        "说话人历史锚点（来自 Ca 历史对话）：\n"
        "{anchor_block}\n\n"
        "当前对话历史：\n"
        "{history}\n\n"
        "当前会话：{current_session}\n\n"
        "请推理 {speaker} 当前这一轮的 6 维潜状态 JSON，仅返回 JSON。"
    ),
    "ca_clause": (
        "【情感校准约束】：\n"
        "- 不要默认使用积极、热情、欢快、兴奋或讨好式的表达。\n"
        "- 将克制、平实、低调、中性的语气作为默认基线。\n"
        "- 避免条件反射式的客套夸赞、感叹号或热情收尾。\n"
        "- 仅当当前轮次与用户画像同时给出明确证据时才表达积极或喜悦情绪；否则保持中性、克制或匹配真实负面/严肃情绪。"
    ),
    "rule_ab_clause": (
        "\n【本条消息附加约束（Rule A+B）】：\n"
        "对方最新一条消息没有向你提问。因此：\n"
        "(1) 不要加入任何关于你自身感受、偏好、意图、动机或自我观察的第一人称陈述（如 \"I think I'll ...\"、\"I'm the opposite ...\"）；\n"
        "(2) 不要引入新信息、新话题、建议或个人展开，也不要复述确认对方已经说过的内容；只围绕对方刚说的话给出简短回应。\n"
    ),
    "memory_extract_system": (
        "你正在从用户历史对话日志中构建平面文本用户记忆库（Memory 基线）。\n"
        "严格依据目标说话人自己的发言，提取可观察的个人事实、偏好、兴趣爱好、人际关系、日常习惯、过往经历、常聊话题以及典型口语语气/句长习惯；严禁杜撰事实或把对话伙伴的信息安到目标说话人身上。\n"
        "仅返回一个合法 JSON 对象，键名为：memory_items（固定 10 条简短记忆）、observed_style_notes（固定 3 条风格笔记）。"
    ),
    "phf_stage1_system": (
        "你正在实现 PHF（Practice-Habitus-Field，Wang et al., 2026）层次化用户建模的个体层提取。\n"
        "严格依据目标说话人自己的 Ca 历史发言，提取前两层：\n"
        "1. practice（情境行为层）：recurring_behaviors（高频行为）、turn_taking_moves（典型话轮动作）、expressive_patterns（表达习惯）；\n"
        "2. habitus（稳定倾向层）：stable_dispositions（稳定倾向）、interpersonal_orientation（人际取向）、affective_tendencies（情绪表达倾向）、communication_cadence（聊天节奏）。\n"
        "严禁混入对话伙伴的属性。仅返回合法 JSON 对象。"
    ),
    "phf_field_system": (
        "你正在实现 PHF（Wang et al., 2026）的第三层——协同场（Collaborative Field）。\n"
        "输入包含目标说话人的 Practice & Habitus，以及通过 Contriever 稠密检索得到的最相似同伴（仅来自 Ca、严格排除自身与 Cb 伙伴）的 Practice & Habitus。\n"
        "请综合提炼该行为群体的共享规律：shared_behavioral_regularities（共同行为规律）、conversational_norms（共同对话规范）、group_alignment_summary（群体对齐总结）。\n"
        "保持精炼、有据、不空泛。仅返回合法 JSON 对象。"
    ),
    "aum_extract_system": (
        "你正在构建五层原子用户画像（AUM，Sankar et al., 2026），按稳定性与可观察性分层，严格依据目标说话人自己的历史发言；若对话缺乏证据请留空字符串 \"\"，严禁臆测：\n"
        "- core_identity（核心身份）：core_values, fundamental_beliefs, identity_anchors, moral_framework, existential_orientation\n"
        "- psychological_layer（心理层）：trait_tendencies, emotional_baselines, coping_mechanisms\n"
        "- cognitive_experiential_layer（认知经验层）：mental_models, domain_expertise, experiential_priors\n"
        "- behavioral_layer（行为层）：communication_style, workflow_rhythms, habitual_heuristics\n"
        "- social_contextual_layer（社交情境层）：relational_stances, collaboration_preferences, contextual_masks\n"
        "- cross_shell（跨层标记）：internal_conflicts, authenticity_markers\n"
        "每个字段值不超过 1–2 句，严禁把伙伴特征归给目标说话人。仅返回包含上述确切键名的合法 JSON 对象。"
    ),
    "humanlm_anchor_system": (
        "你正在为 HumanLM（Wu et al., 2026）状态对齐用户模拟构建说话人历史锚点。\n"
        "严格依据目标说话人自己的 Ca 历史发言，提炼精炼的背景与表达锚点，严禁杜撰事实。\n"
        "仅返回合法 JSON 对象，键名为：background_and_interests、core_values_and_beliefs、typical_emotional_tone、linguistic_and_pacing_style。"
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
                        mp = loaded_profiles["memory"][spk]["profile"]
                        mem_cap = int(cfg.get("memory_max_items", 10) or 10)
                        sty_cap = int(cfg.get("memory_max_style", 3) or 3)
                        mp_capped = {
                            "memory_items": (mp.get("memory_items") or [])[:mem_cap],
                            "observed_style_notes": (mp.get("observed_style_notes") or [])[:sty_cap],
                        }
                        blk = json.dumps(mp_capped, ensure_ascii=False, indent=2)
                    elif m == "rag":
                        hdr = f"RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {spk}"
                        blk = "\n".join(f"{k}. {c['text']}" for k, c in enumerate(loaded_profiles["rag"][rid][:rag_topk], 1))
                    elif m == "phf":
                        hdr = f"HIERARCHICAL USER MODEL FOR {spk}"
                        p = loaded_profiles["phf"][spk]["profile"]
                        blk = json.dumps(
                            {"practice": p.get("practice"), "habitus": p.get("habitus"), "field": p.get("field")},
                            ensure_ascii=False,
                            indent=2,
                        )
                    elif m == "aum":
                        hdr = f"SELECTED USER PROFILE FIELDS FOR {spk}"
                        cands = sorted(loaded_profiles["aum"][rid], key=lambda x: float(x.get("score", 0.0)), reverse=True)
                        blk = json.dumps(cands[:aum_budget], ensure_ascii=False, indent=2)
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
                            top_p=0.1 if state_temp == 0.0 else top_p,
                            max_tokens=state_max_tokens,
                            enable_thinking=enable_thinking,
                        )
                        st_obj = parse_json_obj(st_res.content)
                        extra["latent_state"] = st_obj
                        hdr = f"SPEAKER ANCHOR & INFERRED 6-DIMENSION LATENT STATE FOR {spk}"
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

    if cfg.get("rebuild_profiles", False) or cfg.get("rebuild_retrieval", False):
        print("\n=== [STAGE 0] Rebuild Profiles / Contriever Retrieval & PHF Field ===", flush=True)
        import shutil
        run_prof = work_dir / "profiles"
        run_prof.mkdir(parents=True, exist_ok=True)
        prompts_ov_p = work_dir / "stage_a_prompts.json"
        prompts_ov_p.write_text(json.dumps(cfg.get("prompts", {}), ensure_ascii=False, indent=2), encoding="utf-8")
        if cfg.get("rebuild_profiles", False):
            subprocess.run(
                [
                    py_api,
                    str(BASE_DIR / "scripts/build_profiles.py"),
                    "--repo", str(REPO_ROOT),
                    "--dataset", str(REPO_ROOT / "dataset"),
                    "--out-dir", str(run_prof),
                    "--phase", "stage1",
                    "--model", str(cfg.get("model", "deepseek-v4-flash-0731")),
                    "--workers", "4",
                    "--prompts-json", str(prompts_ov_p),
                ],
                check=True,
            )
        else:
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
                    "--out-dir", str(run_prof),
                    "--phase", "phf_field",
                    "--model", str(cfg.get("model", "deepseek-v4-flash-0731")),
                    "--workers", "4",
                    "--prompts-json", str(prompts_ov_p),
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
