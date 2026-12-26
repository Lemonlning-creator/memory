#!/usr/bin/env python3
"""Zero-dependency Web Control Panel for REALTALK Table 2 Experiments.

Controls hyperparameters, context disclosure knobs, editable system/user prompts,
pipeline stages, live run logs, and 8-metric result comparison tables.

Usage:
  python experiments/realtalk_exp2/control_panel.py --port 8765
  # On a remote server, forward locally via:
  #   ssh -L 8765:127.0.0.1:8765 <user>@<server>
  # Then open http://127.0.0.1:8765 in your browser.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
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
from run_experiment_from_config import DEFAULT_PROMPTS, load_dotenv_file  # noqa: E402


PRESETS: dict[str, dict[str, Any]] = {
    "orig_150": {
        "run_name": "orig_150_pilot",
        "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare"],
        "ids_preset": "stratified150",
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
        "mask_self_turns": False,
        "max_cb_turns": 0,
        "rag_topk": 3,
        "aum_budget": 3,
        "phf_topk": 2,
        "rebuild_retrieval": False,
        "apply_rule_ab": True,
        "run_gen": True,
        "run_local5": True,
        "run_judge": True,
        "run_summary": True,
        "prompts": {
            "gen_system_prompt": DEFAULT_PROMPTS["gen_system_orig"],
            "gen_user_template": DEFAULT_PROMPTS["gen_user_template"],
            "humanlm_state_system": DEFAULT_PROMPTS["humanlm_state_system_orig"],
            "humanlm_state_user": DEFAULT_PROMPTS["humanlm_state_user"],
            "ours_v9ab_extra_system": "",
            "rule_ab_clause": DEFAULT_PROMPTS["rule_ab_clause"],
        },
    },
    "orig_519": {
        "run_name": "orig_full519",
        "methods": ["memory", "rag", "phf", "aum", "humanlm"],
        "ids_preset": "all519",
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
        "mask_self_turns": False,
        "max_cb_turns": 0,
        "rag_topk": 3,
        "aum_budget": 3,
        "phf_topk": 2,
        "rebuild_retrieval": False,
        "apply_rule_ab": True,
        "run_gen": True,
        "run_local5": True,
        "run_judge": True,
        "run_summary": True,
        "prompts": {
            "gen_system_prompt": DEFAULT_PROMPTS["gen_system_orig"],
            "gen_user_template": DEFAULT_PROMPTS["gen_user_template"],
            "humanlm_state_system": DEFAULT_PROMPTS["humanlm_state_system_orig"],
            "humanlm_state_user": DEFAULT_PROMPTS["humanlm_state_user"],
            "ours_v9ab_extra_system": "",
            "rule_ab_clause": DEFAULT_PROMPTS["rule_ab_clause"],
        },
    },
    "ca_150": {
        "run_name": "ca_150_analysis",
        "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare", "ours_v9ab"],
        "ids_preset": "stratified150",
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
        "mask_self_turns": False,
        "max_cb_turns": 0,
        "rag_topk": 3,
        "aum_budget": 3,
        "phf_topk": 2,
        "rebuild_retrieval": False,
        "apply_rule_ab": True,
        "run_gen": True,
        "run_local5": True,
        "run_judge": True,
        "run_summary": True,
        "prompts": {
            "gen_system_prompt": DEFAULT_PROMPTS["gen_system_ca"],
            "gen_user_template": DEFAULT_PROMPTS["gen_user_template"],
            "humanlm_state_system": DEFAULT_PROMPTS["humanlm_state_system_ca"],
            "humanlm_state_user": DEFAULT_PROMPTS["humanlm_state_user"],
            "ours_v9ab_extra_system": DEFAULT_PROMPTS["ca_clause"],
            "rule_ab_clause": DEFAULT_PROMPTS["rule_ab_clause"],
        },
    },
    "a1n_150": {
        "run_name": "a1n_150_stress",
        "methods": ["memory", "rag", "phf", "aum", "humanlm", "ours_bare"],
        "ids_preset": "stratified150",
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
        "mask_self_turns": True,
        "max_cb_turns": 0,
        "rag_topk": 3,
        "aum_budget": 3,
        "phf_topk": 2,
        "rebuild_retrieval": False,
        "apply_rule_ab": True,
        "run_gen": True,
        "run_local5": True,
        "run_judge": True,
        "run_summary": True,
        "prompts": {
            "gen_system_prompt": DEFAULT_PROMPTS["gen_system_a1n"],
            "gen_user_template": DEFAULT_PROMPTS["gen_user_template"],
            "humanlm_state_system": DEFAULT_PROMPTS["humanlm_state_system_orig"],
            "humanlm_state_user": DEFAULT_PROMPTS["humanlm_state_user"],
            "ours_v9ab_extra_system": "",
            "rule_ab_clause": DEFAULT_PROMPTS["rule_ab_clause"],
        },
    },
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
<title>REALTALK Exp2 实验控制台</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --fg:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); font-size:14px; }
  header { padding:14px 22px; background:#0b1220; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  .badge { padding:3px 9px; border-radius:999px; font-size:12px; background:#1e293b; border:1px solid var(--line); }
  .badge.ok { border-color:var(--ok); color:#86efac; }
  .badge.miss { border-color:var(--warn); color:#fde68a; }
  .wrap { max-width:1420px; margin:0 auto; padding:16px; display:grid; grid-template-columns: 420px 1fr; gap:16px; }
  @media (max-width: 980px) { .wrap { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:14px; }
  .card h2 { margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:.4px; }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-bottom:9px; }
  .row3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:8px; margin-bottom:9px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:3px; }
  input[type=text], input[type=number], select, textarea {
    width:100%; background:#0f172a; color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:7px 9px; font-size:13px;
  }
  textarea { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:12px; line-height:1.45; resize:vertical; }
  .checks { display:flex; flex-wrap:wrap; gap:10px; margin:6px 0 10px 0; }
  .checks label { display:flex; align-items:center; gap:5px; color:var(--fg); font-size:13px; cursor:pointer; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
  button { border:1px solid var(--line); background:#0f172a; color:var(--fg); padding:7px 13px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:500; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#0284c7; border-color:#38bdf8; color:#fff; }
  button.danger { background:#991b1b; border-color:#ef4444; color:#fff; }
  button.preset { font-size:12px; padding:5px 10px; }
  pre.log { background:#020617; border:1px solid var(--line); border-radius:8px; padding:10px; height:280px; overflow:auto; font-size:12px; line-height:1.45; color:#cbd5e1; white-space:pre-wrap; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { border-bottom:1px solid var(--line); padding:6px 7px; text-align:right; }
  th:first-child, td:first-child { text-align:left; font-weight:600; }
  th { color:var(--accent); background:#0f172a; }
  .hint { font-size:11.5px; color:var(--muted); margin-top:3px; }
</style>
</head>
<body>
<header>
  <h1>REALTALK Exp2 实验控制台（超参 + 提示词 + 评测流水线）</h1>
  <div style="display:flex;gap:8px;align-items:center;">
    <span id="envOurs" class="badge">OURS KEY: ...</span>
    <span id="envJudge" class="badge">JUDGE KEY: ...</span>
    <span id="runState" class="badge">空闲</span>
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
        <button class="preset" onclick="loadPreset('a1n_150')">A1N 掩码+中性 150</button>
      </div>
      <div class="hint">点预设会一次性填充超参与提示词，之后可自由微调任何字段。</div>
    </div>

    <div class="card">
      <h2>2. 实验范围与阶段</h2>
      <div style="margin-bottom:9px;">
        <label>实验名称 (run_name，产物写入 work_runs/&lt;run_name&gt;/)</label>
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
      <h2>3. 模型与超参数</h2>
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
        <div><label>潜状态 temp</label><input id="state_temperature" type="number" step="0.05" min="0" max="2" value="0.2" /></div>
        <div><label>生成并发 workers</label><input id="workers" type="number" min="1" max="32" value="10" /></div>
        <div><label>Judge 并发</label><input id="judge_workers" type="number" min="1" max="32" value="12" /></div>
      </div>
      <div class="row3">
        <div><label>RAG top-k</label><input id="rag_topk" type="number" min="1" max="20" value="3" /></div>
        <div><label>AUM top-k</label><input id="aum_budget" type="number" min="1" max="20" value="3" /></div>
        <div><label>PHF 邻居 top-k</label><input id="phf_topk" type="number" min="1" max="8" value="2" /></div>
      </div>
      <div class="row">
        <div><label>Cb 最大历史轮数 (0=全保留)</label><input id="max_cb_turns" type="number" min="0" value="0" /></div>
        <div><label>Python (评测环境 py_eval)</label><input id="py_eval" type="text" placeholder="留空则用当前 Python" /></div>
      </div>
      <div class="checks">
        <label><input id="rebuild_retrieval" type="checkbox" />按上方 top-k 重建 Contriever 检索与 PHF Field</label>
        <label><input id="mask_self_turns" type="checkbox" />A1 遮蔽目标说话人历史 (mask_self_turns)</label>
        <label><input id="apply_rule_ab" type="checkbox" checked />ours_v9ab 启用 Rule A+B</label>
        <label><input id="enable_thinking" type="checkbox" />enable_thinking</label>
      </div>
      <div class="btns">
        <button onclick="triggerRun(true)">Dry-Run 校验配置</button>
        <button class="primary" onclick="triggerRun(false)">开始运行</button>
        <button class="danger" onclick="stopRun()">停止任务</button>
        <button onclick="downloadConfig()">导出 JSON</button>
      </div>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>4. 提示词编辑器（所有变量均会实时生效并随 run_config.json 存档）</h2>
      <div style="margin-bottom:10px;">
        <label>统一生成 System Prompt (<code>{speaker}</code>)</label>
        <textarea id="gen_system_prompt" rows="6"></textarea>
      </div>
      <div style="margin-bottom:10px;">
        <label>统一生成 User Template (<code>{profile_header} {profile_block} {history} {current_session} {target_spoke_in_current_session} {speaker}</code>)</label>
        <textarea id="gen_user_template" rows="6"></textarea>
      </div>
      <div class="row">
        <div>
          <label>HumanLM 阶段 1 潜状态推理 System Prompt</label>
          <textarea id="humanlm_state_system" rows="6"></textarea>
        </div>
        <div>
          <label>Ours (V9+AB) 追加 System 约束（如 CA 约束，留空即原版）</label>
          <textarea id="ours_v9ab_extra_system" rows="6"></textarea>
        </div>
      </div>
      <div>
        <label>Ours (V9+AB) Rule A+B 条件约束原文</label>
        <textarea id="rule_ab_clause" rows="4"></textarea>
      </div>
    </div>

    <div class="card">
      <h2>5. 实时运行日志</h2>
      <pre id="logBox" class="log">等待启动...</pre>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <h2 style="margin:0;">6. 实验结果对比表（8 项官方指标）</h2>
        <div style="display:flex;gap:8px;align-items:center;">
          <select id="runSelect" style="width:220px;" onchange="loadSummary(this.value)"></select>
          <button onclick="refreshRuns()">刷新列表</button>
        </div>
      </div>
      <div style="overflow:auto;">
        <table id="resultTable">
          <thead>
            <tr>
              <th>Method</th><th>Lex↑</th><th>Sem↑</th><th>Refl↑</th><th>Grnd↑</th><th>Sent↑</th><th>Emo↑</th><th>Int↓</th><th>Emp↓</th><th>n</th><th>字数</th><th>pos%</th><th>joy%</th>
            </tr>
          </thead>
          <tbody><tr><td colspan="13" style="text-align:center;color:#94a3b8;">暂无已完成的 work_runs 汇总</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let PRESETS = {};
async function init() {
  const r = await fetch('/api/init');
  const d = await r.json();
  PRESETS = d.presets;
  const o = document.getElementById('envOurs');
  const j = document.getElementById('envJudge');
  o.textContent = 'OURS KEY: ' + (d.env.ours ? '已配置' : '缺失(.env)');
  o.className = 'badge ' + (d.env.ours ? 'ok' : 'miss');
  j.textContent = 'JUDGE KEY: ' + (d.env.judge ? '已配置' : '缺失(.env)');
  j.className = 'badge ' + (d.env.judge ? 'ok' : 'miss');
  if (d.default_py_eval) document.getElementById('py_eval').value = d.default_py_eval;
  loadPreset('ca_150');
  refreshRuns();
  pollStatus();
  setInterval(pollStatus, 2500);
}

function loadPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  document.getElementById('run_name').value = p.run_name;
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
  document.getElementById('rebuild_retrieval').checked = !!p.rebuild_retrieval;
  document.getElementById('mask_self_turns').checked = p.mask_self_turns;
  document.getElementById('apply_rule_ab').checked = p.apply_rule_ab;
  document.getElementById('enable_thinking').checked = p.enable_thinking;
  document.getElementById('run_gen').checked = p.run_gen;
  document.getElementById('run_local5').checked = p.run_local5;
  document.getElementById('run_judge').checked = p.run_judge;
  document.getElementById('run_summary').checked = p.run_summary;
  document.getElementById('gen_system_prompt').value = p.prompts.gen_system_prompt;
  document.getElementById('gen_user_template').value = p.prompts.gen_user_template;
  document.getElementById('humanlm_state_system').value = p.prompts.humanlm_state_system;
  document.getElementById('ours_v9ab_extra_system').value = p.prompts.ours_v9ab_extra_system;
  document.getElementById('rule_ab_clause').value = p.prompts.rule_ab_clause;
}

function collectConfig() {
  const methods = Array.from(document.querySelectorAll('#methodChecks input:checked')).map(cb => cb.value);
  return {
    run_name: document.getElementById('run_name').value.trim() || 'custom_run',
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
      humanlm_state_user: PRESETS.orig_150.prompts.humanlm_state_user,
      ours_v9ab_extra_system: document.getElementById('ours_v9ab_extra_system').value,
      rule_ab_clause: document.getElementById('rule_ab_clause').value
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
    st.textContent = `已结束: ${d.run_name} (RC=${d.exit_code})`;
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
                    "presets": PRESETS,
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
