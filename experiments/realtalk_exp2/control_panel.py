#!/usr/bin/env python3
"""Zero-dependency Web Control Panel for REALTALK Table 2 Experiments.

Controls hyperparameters, retrieval top-k, context disclosure knobs,
ALL Stage-B (online generation/state) AND Stage-A (intermediate profile extraction)
prompts in Chinese (default) or English, live run logs, and 8-metric result tables.

Usage:
  python experiments/realtalk_exp2/control_panel.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
WORK_RUNS_DIR = EXP_DIR / "work_runs"
RUNNER_SCRIPT = EXP_DIR / "run_experiment_from_config.py"

sys.path.insert(0, str(EXP_DIR))
from run_experiment_from_config import DEFAULT_PROMPTS, DEFAULT_PROMPTS_ZH, load_dotenv_file  # noqa: E402


def _make_prompts(pbank: dict[str, str], mode: str) -> dict[str, str]:
    sys_key = {"orig": "gen_system_orig", "ca": "gen_system_ca", "ca3": "gen_system_ca3", "a1n": "gen_system_a1n"}[mode]
    hlm_key = {"ca": "humanlm_state_system_ca", "ca3": "humanlm_state_system_ca3"}.get(mode, "humanlm_state_system_orig")
    return {
        "gen_system_prompt": pbank[sys_key],
        "gen_user_template": pbank["gen_user_template"],
        "humanlm_state_system": pbank[hlm_key],
        "humanlm_state_user": pbank["humanlm_state_user"],
        "ours_v9ab_extra_system": pbank["ca_clause"] if mode == "ca" else "",
        "rule_ab_clause": pbank["rule_ab_clause"],
        "memory_extract_system": pbank["memory_extract_system"],
        "phf_stage1_system": pbank["phf_stage1_system"],
        "phf_field_system": pbank["phf_field_system"],
        "aum_extract_system": pbank["aum_extract_system"],
        "humanlm_anchor_system": pbank["humanlm_anchor_system"],
    }


def _build_presets(pbank: dict[str, str]) -> dict[str, dict[str, Any]]:
    base = {
        "limit": 0,
        "model": "deepseek-v4-flash-0731",
        "temperature": 0.6,
        "top_p": 0.9,
        "max_tokens": 300,
        "enable_thinking": False,
        "state_temperature": 0.2,
        "state_max_tokens": 450,
        "workers": 10,
        "judge_model": "gpt-4o-mini-2024-07-18",
        "judge_workers": 12,
        "rag_topk": 3,
        "aum_budget": 3,
        "phf_topk": 2,
        "memory_max_items": 10,
        "memory_max_style": 3,
        "rebuild_profiles": False,
        "rebuild_retrieval": False,
        "max_cb_turns": 0,
        "apply_rule_ab": True,
        "run_gen": True,
        "run_local5": True,
        "run_judge": True,
        "run_summary": True,
    }
    return {
        "orig_150": {
            **base,
            "run_name": "orig_150_pilot",
            "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare"],
            "ids_preset": "stratified150",
            "mask_self_turns": False,
            "prompts": _make_prompts(pbank, "orig"),
        },
        "orig_519": {
            **base,
            "run_name": "orig_full519",
            "methods": ["memory", "rag", "phf", "aum", "humanlm"],
            "ids_preset": "all519",
            "mask_self_turns": False,
            "prompts": _make_prompts(pbank, "orig"),
        },
        "ca_150": {
            **base,
            "run_name": "ca_150_analysis",
            "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare", "ours_v9ab"],
            "ids_preset": "stratified150",
            "mask_self_turns": False,
            "prompts": _make_prompts(pbank, "ca"),
        },
        "ca3_519": {
            **base,
            "run_name": "ca3_k111_t08_519",
            "methods": ["memory", "rag", "phf", "aum", "humanlm"],
            "ids_preset": "all519",
            "temperature": 0.8,
            "top_p": 0.9,
            "state_temperature": 0.0,
            "rag_topk": 1,
            "aum_budget": 1,
            "phf_topk": 1,
            "memory_max_items": 3,
            "memory_max_style": 1,
            "mask_self_turns": False,
            "run_judge": False,
            "prompts": _make_prompts(pbank, "ca3"),
        },
        "a1n_150": {
            **base,
            "run_name": "a1n_150_stress",
            "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare"],
            "ids_preset": "stratified150",
            "mask_self_turns": True,
            "prompts": _make_prompts(pbank, "a1n"),
        },
    }


PRESETS_BY_LANG = {
    "zh": _build_presets(DEFAULT_PROMPTS_ZH),
    "en": _build_presets(DEFAULT_PROMPTS),
}


class RunManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self.run_name: str = ""
        self.started_at: float = 0.0
        self.exit_code: int | None = None

    def start(self, cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": f"Already running: {self.run_name} (PID {self.proc.pid})"}
            WORK_RUNS_DIR.mkdir(parents=True, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(cfg.get("run_name", "custom_run"))).strip("_") or "custom_run"
            run_dir = WORK_RUNS_DIR / safe
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = run_dir / "run_config.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            log_path = run_dir / ("dry_run.log" if dry_run else "run.log")

            py_exe = str(cfg.get("py_api") or sys.executable)
            cmd = [py_exe, str(RUNNER_SCRIPT), "--config", str(cfg_path)]
            if dry_run:
                cmd.append("--dry-run")

            fh = log_path.open("w", encoding="utf-8")
            self.proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
            self.log_path = log_path
            self.run_name = safe
            self.started_at = time.time()
            self.exit_code = None

            def _watch(p: subprocess.Popen, f: Any) -> None:
                rc = p.wait()
                f.close()
                with self.lock:
                    if self.proc is p:
                        self.exit_code = rc

            threading.Thread(target=_watch, args=(self.proc, fh), daemon=True).start()
            return {"ok": True, "pid": self.proc.pid, "run_name": safe, "config_path": str(cfg_path)}

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {"ok": False, "error": "No active run"}
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}
            self.exit_code = self.proc.returncode
            return {"ok": True, "stopped": self.run_name}

    def status(self) -> dict[str, Any]:
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            rc = None if running else (self.proc.returncode if self.proc is not None else self.exit_code)
            log_text = ""
            if self.log_path and self.log_path.exists():
                lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                log_text = "\n".join(lines[-200:])
            return {
                "running": running,
                "run_name": self.run_name,
                "pid": self.proc.pid if (self.proc and running) else None,
                "elapsed_sec": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
                "exit_code": rc,
                "log": log_text,
            }


MANAGER = RunManager()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>REALTALK Exp2 实验控制台（中英文提示词 + 全方法中间步）</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --fg:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); font-size:14px; }
  header { padding:14px 22px; background:#0b1220; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  .badge { padding:3px 9px; border-radius:999px; font-size:12px; background:#1e293b; border:1px solid var(--line); }
  .badge.ok { border-color:var(--ok); color:#86efac; }
  .badge.miss { border-color:var(--warn); color:#fde68a; }
  .wrap { max-width:1460px; margin:0 auto; padding:16px; display:grid; grid-template-columns: 420px 1fr; gap:16px; }
  @media (max-width: 980px) { .wrap { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:14px; }
  .card h2 { margin:0 0 10px 0; font-size:14px; color:var(--accent); letter-spacing:.3px; }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-bottom:9px; }
  .row3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:8px; margin-bottom:9px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:3px; }
  input[type=text], input[type=number], select, textarea {
    width:100%; background:#0f172a; color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:7px 9px; font-size:13px;
  }
  textarea { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:12px; line-height:1.5; resize:vertical; }
  .checks { display:flex; flex-wrap:wrap; gap:10px; margin:6px 0 10px 0; }
  .checks label { display:flex; align-items:center; gap:5px; color:var(--fg); font-size:13px; cursor:pointer; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
  button { border:1px solid var(--line); background:#0f172a; color:var(--fg); padding:7px 12px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:500; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#0284c7; border-color:#38bdf8; color:#fff; }
  button.active { background:#0369a1; border-color:#38bdf8; color:#fff; }
  button.danger { background:#991b1b; border-color:#ef4444; color:#fff; }
  button.preset { font-size:12px; padding:5px 10px; }
  .tabs { display:flex; gap:8px; margin-bottom:12px; border-bottom:1px solid var(--line); padding-bottom:8px; }
  .tabpane { display:none; }
  .tabpane.show { display:block; }
  .note { background:#0b1220; border-left:3px solid var(--accent); padding:8px 10px; border-radius:4px; font-size:12px; color:#cbd5e1; margin-bottom:10px; line-height:1.5; }
  pre.log { background:#020617; border:1px solid var(--line); border-radius:8px; padding:10px; height:210px; overflow:auto; font-size:12px; line-height:1.45; color:#cbd5e1; white-space:pre-wrap; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { border-bottom:1px solid var(--line); padding:6px 7px; text-align:right; }
  th:first-child, td:first-child { text-align:left; font-weight:600; }
  th { color:var(--accent); background:#0f172a; }
  .hint { font-size:11.5px; color:var(--muted); margin-top:3px; }
</style>
</head>
<body>
<header>
  <h1>REALTALK Exp2 调参控制台（支持中文提示词 &amp; 全方法中间步）</h1>
  <div style="display:flex;gap:8px;align-items:center;">
    <button id="btnZh" class="preset active" onclick="setLang('zh')">中文提示词</button>
    <button id="btnEn" class="preset" onclick="setLang('en')">英文原版提示词</button>
    <span id="envOurs" class="badge">OURS KEY: ...</span>
    <span id="envJudge" class="badge">JUDGE KEY: ...</span>
    <span id="runState" class="badge">待命</span>
  </div>
</header>

<div class="wrap">
  <div>
    <div class="card">
      <h2>1. 快速预设模板</h2>
      <div class="btns">
        <button class="preset" onclick="loadPreset('orig_150')">Orig 标准 150</button>
        <button class="preset" onclick="loadPreset('orig_519')">Orig 标准 519</button>
        <button class="preset" onclick="loadPreset('ca_150')">CA 去积极偏置 150</button>
        <button class="preset" onclick="loadPreset('ca3_519')">CA3 不限句长 519 (无Judge)</button>
        <button class="preset" onclick="loadPreset('a1n_150')">A1N 掩码+中性 150</button>
      </div>
      <div class="hint">调完后直接点下方 <b>「导出 JSON」</b> 或 <b>「Dry-Run 保存配置」</b> 发给助手去远程服务器跑。</div>
    </div>

    <div class="card">
      <h2>2. 实验范围与阶段</h2>
      <div style="margin-bottom:9px;">
        <label>实验名称 (run_name)</label>
        <input id="run_name" type="text" value="custom_pilot" />
      </div>
      <label>参与方法 (Methods)</label>
      <div class="checks" id="methodChecks">
        <label><input type="checkbox" value="memory" checked />memory</label>
        <label><input type="checkbox" value="rag" checked />rag</label>
        <label><input type="checkbox" value="phf" checked />phf</label>
        <label><input type="checkbox" value="aum" checked />aum</label>
        <label><input type="checkbox" value="humanlm" checked />humanlm</label>
        <label><input type="checkbox" value="ours_bare" checked />ours_bare</label>
        <label><input type="checkbox" value="ours_v9ab" />ours_v9ab</label>
      </div>
      <div class="row">
        <div>
          <label>样本集 (ids_preset)</label>
          <select id="ids_preset">
            <option value="stratified150">150 条分层快测 (10人×15)</option>
            <option value="all519">全量 519 条 (论文标准)</option>
          </select>
        </div>
        <div>
          <label>条数截断 limit (0=不截断)</label>
          <input id="limit" type="number" min="0" value="0" />
        </div>
      </div>
      <label>执行阶段 (Pipeline Stages)</label>
      <div class="checks">
        <label><input id="run_gen" type="checkbox" checked />生成</label>
        <label><input id="run_local5" type="checkbox" checked />本地 5 指标</label>
        <label><input id="run_judge" type="checkbox" checked />GPT Judge</label>
        <label><input id="run_summary" type="checkbox" checked />汇总表格</label>
      </div>
    </div>

    <div class="card">
      <h2>3. 模型、检索 top-k 与超参数</h2>
      <div class="row">
        <div><label>生成模型 (model)</label><input id="model" type="text" value="deepseek-v4-flash-0731" /></div>
        <div><label>Judge 模型 (judge_model)</label><input id="judge_model" type="text" value="gpt-4o-mini-2024-07-18" /></div>
      </div>
      <div class="row3">
        <div><label>temperature</label><input id="temperature" type="number" step="0.05" min="0" max="2" value="0.6" /></div>
        <div><label>top_p</label><input id="top_p" type="number" step="0.05" min="0" max="1" value="0.9" /></div>
        <div><label>max_tokens</label><input id="max_tokens" type="number" min="16" max="2048" value="300" /></div>
      </div>
      <div class="row3">
        <div><label>RAG top-k</label><input id="rag_topk" type="number" min="1" max="20" value="3" /></div>
        <div><label>AUM top-k</label><input id="aum_budget" type="number" min="1" max="20" value="3" /></div>
        <div><label>PHF 邻居 top-k</label><input id="phf_topk" type="number" min="1" max="8" value="2" /></div>
      </div>
      <div class="row3">
        <div><label>潜状态 temp</label><input id="state_temperature" type="number" step="0.05" min="0" max="2" value="0.2" /></div>
        <div><label>生成并发 workers</label><input id="workers" type="number" min="1" max="32" value="10" /></div>
        <div><label>Judge 并发</label><input id="judge_workers" type="number" min="1" max="32" value="12" /></div>
      </div>
      <div class="row">
        <div><label>Cb 最大历史轮数 (0=全保留)</label><input id="max_cb_turns" type="number" min="0" value="0" /></div>
        <div><label>评测 Python (py_eval，留空默认)</label><input id="py_eval" type="text" placeholder="交给服务器自动选" /></div>
      </div>
      <div class="checks">
        <label><input id="rebuild_profiles" type="checkbox" />按阶段 A 提示词重建用户画像</label>
        <label><input id="rebuild_retrieval" type="checkbox" />按上方 top-k 重建检索与 PHF Field</label>
        <label><input id="mask_self_turns" type="checkbox" />A1 遮蔽目标说话人历史</label>
        <label><input id="apply_rule_ab" type="checkbox" checked />ours_v9ab 启用 Rule A+B</label>
        <label><input id="enable_thinking" type="checkbox" />enable_thinking</label>
      </div>
      <div class="btns">
        <button class="primary" onclick="downloadConfig()">导出 JSON（发给助手跑）</button>
        <button onclick="triggerRun(true)">Dry-Run 保存配置</button>
        <button onclick="triggerRun(false)">本机直接运行</button>
        <button class="danger" onclick="stopRun()">停止</button>
      </div>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>4. 全流程提示词编辑器（覆盖阶段 A 前置/中间画像提取 + 阶段 B 在线生成）</h2>
      <div class="tabs">
        <button id="tabBtnB" class="preset active" onclick="switchTab('B')">阶段 B：在线生成与推理提示词（5 项）</button>
        <button id="tabBtnA" class="preset" onclick="switchTab('A')">阶段 A：各方法前置/中间画像提取提示词（5 项）</button>
      </div>

      <div id="tabPaneB" class="tabpane show">
        <div class="note">
          <b>调用链说明：</b><code>Memory / RAG / PHF / AUM / Ours-bare</code> 在线回复只有 1 步（共用下方「统一生成系统提示词 + 用户模板」）；
          <b>HumanLM</b> 在线有 2 步（先走「HumanLM 6 维潜状态推理」再生成）；<b>Ours (V9+AB)</b> 复用 V9 冻结规划后走 Actor + Rule A+B。
        </div>
        <div style="margin-bottom:10px;">
          <label>① 统一生成 System Prompt（Memory / RAG / PHF / AUM / HumanLM / Ours-bare 共用，变量：<code>{speaker}</code>）</label>
          <textarea id="gen_system_prompt" rows="6"></textarea>
        </div>
        <div style="margin-bottom:10px;">
          <label>② 统一生成 User Template（变量：<code>{profile_header} {profile_block} {history} {current_session} {target_spoke_in_current_session} {speaker}</code>）</label>
          <textarea id="gen_user_template" rows="5"></textarea>
        </div>
        <div class="row">
          <div>
            <label>③ HumanLM 在线中间步：6 维潜状态推理 System Prompt</label>
            <textarea id="humanlm_state_system" rows="6"></textarea>
          </div>
          <div>
            <label>④ Ours (V9+AB) 追加 System 约束（如 CA 约束，留空即原版）</label>
            <textarea id="ours_v9ab_extra_system" rows="6"></textarea>
          </div>
        </div>
        <div>
          <label>⑤ Ours (V9+AB) Rule A+B 条件约束原文</label>
          <textarea id="rule_ab_clause" rows="4"></textarea>
        </div>
      </div>

      <div id="tabPaneA" class="tabpane">
        <div class="note">
          <b>为什么之前没看到它们？</b>这 5 个是各方法从 Ca 前 3 轮提取用户画像的<b>前置/中间提示词</b>（平时复用已缓存的画像 JSON，所以不会每次重跑）。
          如果你改了这里任意一项，请勾选左侧 <b>「按阶段 A 提示词重建用户画像」</b>，服务端就会按你修改后的提示词重新提取画像再跑！
          （注：<code>RAG</code> 直接用 Contriever 稠密检索原始 Ca 对话，没有画像提取提示词。）
        </div>
        <div class="row">
          <div>
            <label>① Memory：Ca 事实与风格记忆提取 System Prompt</label>
            <textarea id="memory_extract_system" rows="5"></textarea>
          </div>
          <div>
            <label>② HumanLM 阶段 0：说话人历史锚点提取 System Prompt</label>
            <textarea id="humanlm_anchor_system" rows="5"></textarea>
          </div>
        </div>
        <div class="row">
          <div>
            <label>③ PHF 阶段 1：个体层 Practice + Habitus 提取 System Prompt</label>
            <textarea id="phf_stage1_system" rows="6"></textarea>
          </div>
          <div>
            <label>④ PHF 阶段 2（中间步）：协同场 Field 提炼 System Prompt（输入含 top-2 同伴画像）</label>
            <textarea id="phf_field_system" rows="6"></textarea>
          </div>
        </div>
        <div>
          <label>⑤ AUM：五层原子用户画像 + Cross-Shell 提取 System Prompt</label>
          <textarea id="aum_extract_system" rows="6"></textarea>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>5. 校验 / 运行日志</h2>
      <pre id="logBox" class="log">等待操作...（建议调完直接点「导出 JSON」或「Dry-Run 保存配置」发给助手去远程服务器跑）</pre>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <h2 style="margin:0;">6. 已完成结果表（8 项官方指标）</h2>
        <div style="display:flex;gap:8px;align-items:center;">
          <select id="runSelect" style="width:220px;" onchange="loadSummary(this.value)"></select>
          <button onclick="refreshRuns()">刷新</button>
        </div>
      </div>
      <div style="overflow:auto;">
        <table id="resultTable">
          <thead>
            <tr>
              <th>Method</th><th>Lex↑</th><th>Sem↑</th><th>Refl↑</th><th>Grnd↑</th><th>Sent↑</th><th>Emo↑</th><th>Int↓</th><th>Emp↓</th><th>n</th><th>字数</th><th>pos%</th><th>joy%</th>
            </tr>
          </thead>
          <tbody><tr><td colspan="13" style="text-align:center;color:#94a3b8;">暂无本地 work_runs 汇总</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let PRESETS_BY_LANG = {};
let CUR_LANG = 'zh';
let CUR_PRESET = 'orig_150';

function switchTab(which) {
  document.getElementById('tabPaneB').className = 'tabpane' + (which === 'B' ? ' show' : '');
  document.getElementById('tabPaneA').className = 'tabpane' + (which === 'A' ? ' show' : '');
  document.getElementById('tabBtnB').className = 'preset' + (which === 'B' ? ' active' : '');
  document.getElementById('tabBtnA').className = 'preset' + (which === 'A' ? ' active' : '');
}

function setLang(lang) {
  CUR_LANG = lang;
  document.getElementById('btnZh').className = 'preset' + (lang === 'zh' ? ' active' : '');
  document.getElementById('btnEn').className = 'preset' + (lang === 'en' ? ' active' : '');
  loadPreset(CUR_PRESET);
}

async function init() {
  const r = await fetch('/api/init');
  const d = await r.json();
  PRESETS_BY_LANG = d.presets_by_lang;
  const o = document.getElementById('envOurs');
  const j = document.getElementById('envJudge');
  o.textContent = 'OURS KEY: ' + (d.env.ours ? '已配置' : '远程服务器已配');
  o.className = 'badge ' + (d.env.ours ? 'ok' : 'miss');
  j.textContent = 'JUDGE KEY: ' + (d.env.judge ? '已配置' : '远程服务器已配');
  j.className = 'badge ' + (d.env.judge ? 'ok' : 'miss');
  if (d.default_py_eval) document.getElementById('py_eval').value = d.default_py_eval;
  loadPreset('orig_150');
  refreshRuns();
  pollStatus();
  setInterval(pollStatus, 2500);
}

function loadPreset(key) {
  CUR_PRESET = key;
  const p = (PRESETS_BY_LANG[CUR_LANG] || {})[key];
  if (!p) return;
  document.getElementById('run_name').value = p.run_name + '_' + CUR_LANG;
  document.querySelectorAll('#methodChecks input').forEach(cb => cb.checked = p.methods.includes(cb.value));
  document.getElementById('ids_preset').value = p.ids_preset;
  document.getElementById('limit').value = p.limit;
  document.getElementById('model').value = p.model;
  document.getElementById('judge_model').value = p.judge_model;
  document.getElementById('temperature').value = p.temperature;
  document.getElementById('top_p').value = p.top_p;
  document.getElementById('max_tokens').value = p.max_tokens;
  document.getElementById('state_temperature').value = p.state_temperature;
  document.getElementById('workers').value = p.workers;
  document.getElementById('judge_workers').value = p.judge_workers;
  document.getElementById('max_cb_turns').value = p.max_cb_turns;
  document.getElementById('rag_topk').value = p.rag_topk ?? 3;
  document.getElementById('aum_budget').value = p.aum_budget ?? 3;
  document.getElementById('phf_topk').value = p.phf_topk ?? 2;
  document.getElementById('rebuild_profiles').checked = !!p.rebuild_profiles;
  document.getElementById('rebuild_retrieval').checked = !!p.rebuild_retrieval;
  document.getElementById('mask_self_turns').checked = p.mask_self_turns;
  document.getElementById('apply_rule_ab').checked = p.apply_rule_ab;
  document.getElementById('enable_thinking').checked = p.enable_thinking;
  document.getElementById('run_gen').checked = p.run_gen;
  document.getElementById('run_local5').checked = p.run_local5;
  document.getElementById('run_judge').checked = p.run_judge;
  document.getElementById('run_summary').checked = p.run_summary;
  const pr = p.prompts;
  document.getElementById('gen_system_prompt').value = pr.gen_system_prompt;
  document.getElementById('gen_user_template').value = pr.gen_user_template;
  document.getElementById('humanlm_state_system').value = pr.humanlm_state_system;
  document.getElementById('ours_v9ab_extra_system').value = pr.ours_v9ab_extra_system;
  document.getElementById('rule_ab_clause').value = pr.rule_ab_clause;
  document.getElementById('memory_extract_system').value = pr.memory_extract_system;
  document.getElementById('phf_stage1_system').value = pr.phf_stage1_system;
  document.getElementById('phf_field_system').value = pr.phf_field_system;
  document.getElementById('aum_extract_system').value = pr.aum_extract_system;
  document.getElementById('humanlm_anchor_system').value = pr.humanlm_anchor_system;
}

function collectConfig() {
  const methods = Array.from(document.querySelectorAll('#methodChecks input:checked')).map(cb => cb.value);
  const curP = (PRESETS_BY_LANG[CUR_LANG] || {}).orig_150;
  return {
    run_name: document.getElementById('run_name').value.trim() || 'custom_run',
    prompt_lang: CUR_LANG,
    methods,
    ids_preset: document.getElementById('ids_preset').value,
    limit: parseInt(document.getElementById('limit').value || '0', 10),
    model: document.getElementById('model').value.trim(),
    judge_model: document.getElementById('judge_model').value.trim(),
    temperature: parseFloat(document.getElementById('temperature').value),
    top_p: parseFloat(document.getElementById('top_p').value),
    max_tokens: parseInt(document.getElementById('max_tokens').value, 10),
    state_temperature: parseFloat(document.getElementById('state_temperature').value),
    state_max_tokens: 450,
    workers: parseInt(document.getElementById('workers').value, 10),
    judge_workers: parseInt(document.getElementById('judge_workers').value, 10),
    max_cb_turns: parseInt(document.getElementById('max_cb_turns').value || '0', 10),
    rag_topk: parseInt(document.getElementById('rag_topk').value || '3', 10),
    aum_budget: parseInt(document.getElementById('aum_budget').value || '3', 10),
    phf_topk: parseInt(document.getElementById('phf_topk').value || '2', 10),
    rebuild_profiles: document.getElementById('rebuild_profiles').checked,
    rebuild_retrieval: document.getElementById('rebuild_retrieval').checked,
    mask_self_turns: document.getElementById('mask_self_turns').checked,
    apply_rule_ab: document.getElementById('apply_rule_ab').checked,
    enable_thinking: document.getElementById('enable_thinking').checked,
    py_eval: document.getElementById('py_eval').value.trim(),
    run_gen: document.getElementById('run_gen').checked,
    run_local5: document.getElementById('run_local5').checked,
    run_judge: document.getElementById('run_judge').checked,
    run_summary: document.getElementById('run_summary').checked,
    prompts: {
      gen_system_prompt: document.getElementById('gen_system_prompt').value,
      gen_user_template: document.getElementById('gen_user_template').value,
      humanlm_state_system: document.getElementById('humanlm_state_system').value,
      humanlm_state_user: curP ? curP.prompts.humanlm_state_user : '',
      ours_v9ab_extra_system: document.getElementById('ours_v9ab_extra_system').value,
      rule_ab_clause: document.getElementById('rule_ab_clause').value,
      memory_extract_system: document.getElementById('memory_extract_system').value,
      phf_stage1_system: document.getElementById('phf_stage1_system').value,
      phf_field_system: document.getElementById('phf_field_system').value,
      aum_extract_system: document.getElementById('aum_extract_system').value,
      humanlm_anchor_system: document.getElementById('humanlm_anchor_system').value
    }
  };
}

async function triggerRun(dryRun) {
  const cfg = collectConfig();
  if (!cfg.methods.length) { alert('请至少勾选一个方法'); return; }
  const r = await fetch('/api/run', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({config: cfg, dry_run: dryRun})
  });
  const d = await r.json();
  if (!d.ok) alert('启动失败: ' + d.error);
  else pollStatus();
}

async function stopRun() {
  const r = await fetch('/api/stop', {method: 'POST'});
  const d = await r.json();
  if (!d.ok) alert(d.error);
  pollStatus();
}

function downloadConfig() {
  const blob = new Blob([JSON.stringify(collectConfig(), null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (document.getElementById('run_name').value.trim() || 'run_config') + '.json';
  a.click();
}

async function pollStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  const st = document.getElementById('runState');
  if (d.running) {
    st.textContent = `运行中: ${d.run_name} (${d.elapsed_sec}s)`;
    st.className = 'badge ok';
  } else if (d.run_name) {
    st.textContent = `已保存/结束: ${d.run_name} (RC=${d.exit_code})`;
    st.className = 'badge ' + (d.exit_code === 0 ? 'ok' : 'miss');
  }
  if (d.log) {
    const box = document.getElementById('logBox');
    box.textContent = d.log;
    box.scrollTop = box.scrollHeight;
  }
}

async function refreshRuns() {
  const r = await fetch('/api/runs');
  const d = await r.json();
  const sel = document.getElementById('runSelect');
  sel.innerHTML = '';
  d.runs.forEach(name => {
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = name;
    sel.appendChild(opt);
  });
  if (d.runs.length) loadSummary(d.runs[0]);
}

async function loadSummary(name) {
  if (!name) return;
  const r = await fetch('/api/summary?run=' + encodeURIComponent(name));
  const d = await r.json();
  const tb = document.querySelector('#resultTable tbody');
  tb.innerHTML = '';
  if (!d.ok) { tb.innerHTML = `<tr><td colspan="13" style="text-align:center;color:#94a3b8;">${d.error}</td></tr>`; return; }
  const cols = ['Lex','Sem','Refl','Grnd','Sent','Emo','Int','Emp'];
  const rows = Object.entries(d.summary.arms || {}).map(([k,v]) => [k, v]);
  if (d.summary.reference_ours_v9ab) rows.push(['Ref: Orig-Ours (V9+AB)', d.summary.reference_ours_v9ab]);
  rows.forEach(([k, row]) => {
    if (!row || row.missing) return;
    const tr = document.createElement('tr');
    const tds = [`<td>${k}</td>`];
    cols.forEach(c => {
      const v = row.macro?.[c], s = row.std_n1?.[c];
      tds.push(`<td>${v!=null && s!=null ? `${v.toFixed(2)}±${s.toFixed(2)}` : (v!=null ? v.toFixed(3) : '-')}</td>`);
    });
    tds.push(`<td>${row.n ?? '-'}</td>`);
    tds.push(`<td>${row.avg_chars ?? '-'}</td>`);
    tds.push(`<td>${row.pos_rate!=null ? (row.pos_rate*100).toFixed(1)+'%' : '-'}</td>`);
    tds.push(`<td>${row.joy_rate!=null ? (row.joy_rate*100).toFixed(1)+'%' : '-'}</td>`);
    tr.innerHTML = tds.join('');
    tb.appendChild(tr);
  });
}

init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        if u.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if u.path == "/api/init":
            load_dotenv_file(EXP_DIR / ".env")
            self._send_json(
                {
                    "presets_by_lang": PRESETS_BY_LANG,
                    "env": {
                        "ours": bool(os.environ.get("REALTALK_OURS_API_KEY")),
                        "judge": bool(os.environ.get("REALTALK_JUDGE_API_KEY")),
                    },
                    "default_py_eval": os.environ.get("PY_EVAL", ""),
                }
            )
            return
        if u.path == "/api/status":
            self._send_json(MANAGER.status())
            return
        if u.path == "/api/runs":
            runs = []
            if WORK_RUNS_DIR.exists():
                for p in sorted(WORK_RUNS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p.is_dir() and (p / "summary.json").exists():
                        runs.append(p.name)
            self._send_json({"runs": runs})
            return
        if u.path == "/api/summary":
            qs = parse_qs(u.query)
            run = (qs.get("run") or [""])[0]
            p = (WORK_RUNS_DIR / run / "summary.json").resolve()
            if not run or WORK_RUNS_DIR.resolve() not in p.parents or not p.exists():
                self._send_json({"ok": False, "error": "未找到对应 summary.json"}, status=404)
                return
            self._send_json({"ok": True, "summary": json.loads(p.read_text(encoding="utf-8"))})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        if u.path == "/api/run":
            self._send_json(MANAGER.start(body.get("config", {}), dry_run=bool(body.get("dry_run", False))))
            return
        if u.path == "/api/stop":
            self._send_json(MANAGER.stop())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="REALTALK Exp2 Web Control Panel")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"REALTALK Exp2 Control Panel listening on http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
