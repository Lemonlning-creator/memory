# REALTALK 实验二（Table 2）干净复现版使用指南

本分支（`release/realtalk-exp2-clean-repro`）基于论文 Table 2 冻结代码版本（**V9 冻结提交 `5927bbff03fda74eebaeb99e0c57203a644cfd74`**）切出，**完整、干净地打包了以下两部分内容**，所有脚本均已去除私有服务器路径，任何人在任意 Linux / macOS / Windows 机器上均可直接克隆复现：

1. **原版 `Ours` 实现（`V9 + Rule A+B`，对应论文 Table 2 的 `Ours` 行）**：包含冻结 V9 源码 (`src/experiments/realtalk_ours.py`)、Rule A+B Actor 重放脚本 (`actor_replay.py`)、paper-align GPT Judge 评测脚本 (`judge_arm.py`)、冻结参考标签与最终产物。
2. **5 个新增对比基线实现（`Memory / RAG / PHF / AUM / HumanLM`，用于回复 Reviewer 3 W1）**：包含完整的 Ca 画像构建、Contriever 检索、全量 519 生成、8 项指标评测与汇总脚本，以及 **标准全量 519 (`Orig`)** 完整输出与 **分析实验（`CA` 去默认积极偏置全量 519、`A1`、`A1N`、`S1+S2`、`shared-skeleton`）** 脚本和汇总结果。

---

## 一、仓库与分支位置

| 项目 | 位置 |
| :--- | :--- |
| **GitHub 仓库（主仓库干净复现版）** | `https://github.com/Lemonlning-creator/memory.git` |
| **指定干净分支** | **`release/realtalk-exp2-clean-repro`** |
| **基础冻结代码提交（V9）** | `5927bbff03fda74eebaeb99e0c57203a644cfd74` |
| **镜像备份仓库** | `https://github.com/Nobody-ly/memory.git`（同分支同步） |

克隆指定干净分支：

```bash
git clone -b release/realtalk-exp2-clean-repro --single-branch \
  https://github.com/Lemonlning-creator/memory.git realtalk-exp2-clean
cd realtalk-exp2-clean
```

---

## 二、目录结构一览

```text
.
├── REALTALK_EXP2_REPRO_GUIDE.md                 # 本复现总文档
├── dataset/                                     # REALTALK 原始 10 份对话 JSON（Chat_1 ~ Chat_10）
├── src/experiments/                             # 原版冻结 V9 核心代码
│   ├── realtalk_ours.py                         #   Ours V9 主流程（Self-Domain / User-Domain / Decision / Actor）
│   ├── exp1_protocol.py                         #   REALTALK Table 8 划分与 519 条消息级评估点构造
│   ├── realtalk_evaluator.py                    #   CardiffNLP Sentiment / Emotion / Intimacy 评测器
│   └── realtalk_gpt_judge.py                    #   GPT Judge 解析与接口封装
└── experiments/realtalk_exp2/
    ├── .env.example                             # API 密钥环境变量模板（复制为 .env 后填写，切勿提交）
    ├── control_panel.py                         # 【可视化控制台】Web 界面（超参/top-k/提示词编辑/实时日志/结果表）
    ├── run_experiment_from_config.py            # 【配置驱动统一运行器】CLI 接收 JSON 配置跑生成+评测+汇总
    ├── ca3_calibrated_5baselines/               # 【独立隔离版：CA3 去正向偏置 + 3+1/1/1/1 全量 519（含独立 README）】
    ├── ours_v9_ruleab/                          # 【原版 Ours：V9 + Rule A+B】
    │   ├── actor_replay.py                      #   Actor + Rule A+B 重放脚本（复现论文 Ours 行）
    │   ├── judge_arm.py                         #   统一 paper-align GPT Judge 评分脚本
    │   ├── rule_clause.txt                      #   Rule A+B 条件约束原文
    │   ├── METHOD.md / RESULTS.md               #   方法与结果说明
    │   ├── prompts/paper-align/                 #   3 个固定 GPT Judge 提示词模板
    │   ├── frozen_refs/                         #   冻结 V9 中间状态、519/150 样本 ID、参考侧标签
    │   └── results/                             #   论文提交版 Ours (V9+AB r2) 完整 519 产物与 TABLE2.md
    └── baselines_5methods/                      # 【5 个对比基线 + 分析实验】
        ├── scripts/
        │   ├── build_profiles.py                #   步骤 1 & 3：构建 Memory / PHF / AUM / HumanLM 的 Ca 画像
        │   ├── build_retrieval.py               #   步骤 2：Contriever 稠密检索（默认 RAG top-3 / AUM top-3 / PHF top-2 邻居，支持参数调整）
        │   ├── run_baselines.py                 #   步骤 4：跑 5 个基线的全量 519 生成（Orig 标准协议）
        │   ├── eval_all8.py                     #   步骤 5：算本地 5 指标 + 汇总 8 指标 Table 2 与显著性检验
        │   ├── run_all.sh                       #   一键顺序跑通 5 基线全量 519 的脚本
        │   ├── run_cautious_affect_pilot.py     #   分析实验：CA（统一克制默认 positive/joy 偏置）
        │   ├── run_a1_stress_pilot.py           #   分析实验：A1（遮蔽自身 Cb 历史）与 A1N（A1+中性基调）
        │   ├── run_s1s2_stress.py               #   分析实验：S1+S2（Ca 缩 1 轮 + Cb 仅对方最后 2 句）
        │   └── run_shared_skeleton.py           #   分析实验：共享下游 Decision + Rule A+B 骨架对照
        ├── profiles/                            #   已生成的 8 份 Ca-only 画像与检索缓存（可直接复用）
        ├── out/                                 #   5 个标准基线全量 519 生成、本地标注、BERTScore、Judge 结果
        └── summaries/                           #   全部汇总 JSON / LaTeX / Markdown / 交接文档
            ├── summary_all_methods.json         #     标准全量 519 (Orig) 8 指标 + Wilcoxon 检验
            ├── TABLE2_UPDATED.tex               #     可直接贴入论文的 Table 2 LaTeX
            ├── SUMMARY_TABLE2.md                #     Table 2 汇总表
            ├── HANDOFF_FOR_PAPER_ZH.md          #     论文修改交接说明
            ├── REVIEWER3_W1_RESPONSE_AND_PAPER_UPDATES.md
            ├── summary_ca_full519.json          #     CA 去默认积极偏置全量 519（7 组）分析汇总
            ├── summary_a1n_full519.json         #     A1N 全量 519（6 组）压测汇总
            └── summary_a1_full519.json          #     A1 全量 519（5 基线）压测汇总
```

---

## 三、环境准备与 API 配置

### 1. Python 环境（推荐分两个虚拟环境，也可合并为一个）

- **环境 A（API 生成 + GPT Judge，轻量无 PyTorch）**：
  ```bash
  python3 -m venv .venv-api
  source .venv-api/bin/activate
  pip install -U pip
  pip install openai python-dotenv pydantic requests tqdm numpy
  ```
- **环境 B（本地 5 指标 + Contriever 检索，CPU 或 GPU 均可）**：
  ```bash
  python3 -m venv .venv-eval
  source .venv-eval/bin/activate
  pip install -U pip
  # CPU 版（或按 CUDA 版本安装对应 torch）
  pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  pip install transformers==4.49.0 bert-score==0.3.13 rouge-score scipy scikit-learn sentencepiece protobuf
  ```

> **中国大陆网络提示**：加载 `facebook/contriever`、`roberta-large` 与 CardiffNLP 模型前可设置：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> export HF_HUB_DISABLE_XET=1
> ```

### 2. 配置 API 密钥

```bash
cp experiments/realtalk_exp2/.env.example experiments/realtalk_exp2/.env
# 编辑 .env，填入你自己的 REALTALK_OURS_API_KEY 与 REALTALK_JUDGE_API_KEY
set -a; source experiments/realtalk_exp2/.env; set +a
```

- 统一生成模型快照：`deepseek-v4-flash-0731`（`temperature=0.6`, `top_p=0.9`, `max_tokens=300`, `enable_thinking=False`）
- 统一 Judge 模型快照：`gpt-4o-mini-2024-07-18`（`paper-align` 提示词）

---

## 四、如何运行

### A. 复现原版 `Ours`（V9 + Rule A+B，论文 Table 2 `Ours` 行）

#### 方式 1：复现 Actor + Rule A+B 重放（快速，直接复用冻结 V9 Self-Domain / Decision）

```bash
# 1. 重跑全量 519 条 Actor + Rule A+B 生成
.venv-api/bin/python experiments/realtalk_exp2/ours_v9_ruleab/actor_replay.py \
  --arm ruleAB \
  --output-dir work_ours/actor-ruleAB \
  --model deepseek-v4-flash-0731 \
  --workers 12

# 2. 运行 GPT Judge（Reflective / Grounding / Empathy）
.venv-api/bin/python experiments/realtalk_exp2/ours_v9_ruleab/judge_arm.py \
  --gen work_ours/actor-ruleAB/generated.jsonl \
  --out work_ours/judge-ruleAB \
  --label ours-ruleAB \
  --model gpt-4o-mini-2024-07-18 \
  --workers 12
```

#### 方式 2：从零重跑完整 V9 前置流程（Self-Domain + User-Domain + Decision + Actor）

```bash
.venv-api/bin/python -m src.experiments.realtalk_ours \
  --dataset-dir dataset \
  --output-dir work_ours/v9_from_scratch \
  --model deepseek-v4-flash-0731
```

---

### B. 复现 5 个新增对比基线（`Memory / RAG / PHF / AUM / HumanLM`，全量 519）

#### 一键完整重跑（包含画像构建 + 检索 + 519 生成 + 全部 8 项指标 + Table 2 汇总）

```bash
set -a; source experiments/realtalk_exp2/.env; set +a
PY_API=.venv-api/bin/python \
PY_EVAL=.venv-eval/bin/python \
WORK_DIR=work_baselines_repro \
bash experiments/realtalk_exp2/baselines_5methods/scripts/run_all.sh
```

#### 分步运行（可单步调试或断点续跑，所有脚本均支持断点缓存）

```bash
SCRIPTS=experiments/realtalk_exp2/baselines_5methods/scripts
OURS_DIR=experiments/realtalk_exp2/ours_v9_ruleab
WORK=work_baselines_repro

# Step 1: 构建 Ca-only 画像（Memory / PHF Stage1 / AUM / HumanLM）
.venv-api/bin/python $SCRIPTS/build_profiles.py \
  --output-dir $WORK/profiles --phase stage1 --model deepseek-v4-flash-0731 --workers 4

# Step 2: Contriever 稠密检索（默认 RAG top-3 / AUM top-3 / PHF top-2 同伴邻居）
.venv-eval/bin/python $SCRIPTS/build_retrieval.py \
  --profiles-dir $WORK/profiles --rag-topk 3 --aum-budget 3 --phf-topk 2

# Step 3: 提炼 PHF 第三层 Collaborative Field（仅使用 Ca-only 同伴，严禁泄漏自身或 Cb 伙伴）
.venv-api/bin/python $SCRIPTS/build_profiles.py \
  --output-dir $WORK/profiles --phase phf_field --model deepseek-v4-flash-0731 --workers 4

# Step 4: 5 个基线全量 519 生成（也可直接传 --profiles-dir experiments/realtalk_exp2/baselines_5methods/profiles 复用已有画像）
for m in memory rag phf aum humanlm; do
  .venv-api/bin/python $SCRIPTS/run_baselines.py \
    --profiles-dir $WORK/profiles --work-dir $WORK \
    --method $m --model deepseek-v4-flash-0731 --workers 10
done

# Step 5a: 本地 5 指标（ROUGE-L / BERTScore roberta-large L17 / CardiffNLP Sentiment, Emotion, Intimacy）
.venv-eval/bin/python $SCRIPTS/eval_all8.py \
  --mode local5 --work-dir $WORK --methods memory,rag,phf,aum,humanlm

# Step 5b: GPT Judge 3 指标（Reflective / Grounding / Empathy）
for m in memory rag phf aum humanlm; do
  .venv-api/bin/python $OURS_DIR/judge_arm.py \
    --gen $WORK/out/$m/generated.jsonl \
    --out $WORK/out/judge-$m \
    --label $m --model gpt-4o-mini-2024-07-18 --workers 12
done

# Step 5c: 汇总全量 519 Table 2（10-speaker macro mean ± std_n1 + 配对 Wilcoxon 检验）
.venv-eval/bin/python $SCRIPTS/eval_all8.py \
  --mode summarize --work-dir $WORK --methods memory,rag,phf,aum,humanlm
```

> **仅验证已有全量 519 结果（0 API 费用）**：
> ```bash
> .venv-eval/bin/python experiments/realtalk_exp2/baselines_5methods/scripts/eval_all8.py \
>   --mode summarize --work-dir experiments/realtalk_exp2/baselines_5methods
> ```

---

### C. 运行分析实验（`CA` 去默认积极偏置全量 519）

```bash
SCRIPTS=experiments/realtalk_exp2/baselines_5methods/scripts
OURS_DIR=experiments/realtalk_exp2/ours_v9_ruleab
PROFILES=experiments/realtalk_exp2/baselines_5methods/profiles
WORK=work_ca_analysis

# 1. 全量 519（去掉 --ids-file 默认跑 150 条分层样本；传入 all519_ids.json 跑全量 519）
for m in memory rag phf aum humanlm ours_bare ours_v9ab; do
  .venv-api/bin/python $SCRIPTS/run_cautious_affect_pilot.py \
    --profiles-dir $PROFILES --work-dir $WORK \
    --method $m --ids-file $OURS_DIR/frozen_refs/all519_ids.json --workers 10
done

# 2. 本地 5 指标 + GPT Judge
.venv-eval/bin/python $SCRIPTS/eval_all8.py \
  --mode local5 --work-dir $WORK \
  --methods ca-memory,ca-rag,ca-phf,ca-aum,ca-humanlm,ca-ours_bare,ca-ours_v9ab

for m in memory rag phf aum humanlm ours_bare ours_v9ab; do
  .venv-api/bin/python $OURS_DIR/judge_arm.py \
    --gen $WORK/out/ca-$m/generated.jsonl --out $WORK/out/judge-ca-$m \
    --label ca-$m --model gpt-4o-mini-2024-07-18 --workers 12
done
```

---

## 五、预期结果参考（全量 519，10-speaker macro mean ± sample std）

### 1. 正式主表 Table 2（`Orig` 标准协议，全量 519）

| Category | Method | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Published | `REALTALK [9]` *(w/ FT)* | `0.14 ± 0.05` | `0.78 ± 0.04` | `0.77 ± 0.09` | `0.62 ± 0.08` | `0.59 ± 0.18` | `0.46 ± 0.21` | `0.07 ± 0.01` | `1.24 ± 0.12` |
| Memory-Based | `Memory` | `0.14 ± 0.03` | `0.85 ± 0.01` | `0.63 ± 0.09` | `0.52 ± 0.10` | `0.67 ± 0.20` | `0.57 ± 0.23` | `0.07 ± 0.01` | `1.49 ± 0.26` |
| Memory-Based | `RAG` | `0.16 ± 0.03` | `0.85 ± 0.01` | `0.63 ± 0.09` | `0.54 ± 0.08` | `0.66 ± 0.19` | `0.55 ± 0.20` | `0.07 ± 0.01` | `1.44 ± 0.17` |
| Structured | `PHF [37]` | `0.15 ± 0.04` | `0.85 ± 0.01` | `0.63 ± 0.12` | `0.47 ± 0.13` | `0.68 ± 0.20` | `0.55 ± 0.22` | `0.07 ± 0.01` | `1.58 ± 0.10` |
| Structured | `AUM [39]` | `0.14 ± 0.02` | `0.85 ± 0.01` | `0.61 ± 0.09` | `0.47 ± 0.11` | `0.66 ± 0.20` | `0.56 ± 0.23` | `0.07 ± 0.01` | `1.60 ± 0.16` |
| Latent State | `HumanLM [38]` | `0.14 ± 0.03` | `0.85 ± 0.01` | `0.60 ± 0.10` | `0.49 ± 0.12` | `0.68 ± 0.22` | `0.57 ± 0.23` | `0.07 ± 0.01` | `1.79 ± 0.26` |
| **Inner-World** | **`Ours (V9+AB)`** | `0.14 ± 0.04` | **`0.86 ± 0.01`** | **`0.77 ± 0.07`** | **`0.62 ± 0.10`** | `0.65 ± 0.18` | `0.52 ± 0.22` | `0.07 ± 0.01` | **`1.08 ± 0.15`** |

*(补充诊断事实：10-speaker 宏平均下盲猜 `always positive / always joy` 即可得 `Sentiment = 0.64 ± 0.26`、`Emotion = 0.60 ± 0.23`；在非 `joy` 子集 `n=253` 与负面情感子集 `n=91` 中，`Ours` 分别取得 Emotion #1 `0.178` 与 Sentiment #1 `0.352`。)*

### 2. 分析实验（`CA` 统一克制默认积极偏置，全量 519）

| Method (`CA`, n=519) | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ | `eF1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CA-Memory` | `0.14 ± 0.03` | `0.85 ± 0.01` | `0.67 ± 0.10` | `0.55 ± 0.09` | `0.65 ± 0.16` | `0.50 ± 0.23` | `0.07 ± 0.01` | `1.34 ± 0.23` | `0.162` |
| `CA-RAG` *(n=518)* | `0.15 ± 0.03` | `0.85 ± 0.01` | `0.68 ± 0.08` | `0.56 ± 0.07` | `0.62 ± 0.16` | `0.49 ± 0.20` | `0.07 ± 0.02` | `1.20 ± 0.16` | `0.175` |
| `CA-PHF` | `0.15 ± 0.03` | `0.85 ± 0.01` | `0.64 ± 0.09` | `0.52 ± 0.09` | `0.66 ± 0.19` | `0.52 ± 0.22` | `0.07 ± 0.01` | `1.32 ± 0.24` | `0.200` |
| `CA-AUM` | `0.15 ± 0.03` | `0.85 ± 0.01` | `0.60 ± 0.06` | `0.52 ± 0.09` | `0.64 ± 0.20` | `0.48 ± 0.20` | `0.07 ± 0.01` | `1.35 ± 0.14` | `0.188` |
| `CA-HumanLM` | `0.15 ± 0.03` | `0.85 ± 0.01` | `0.66 ± 0.09` | `0.51 ± 0.11` | `0.63 ± 0.19` | `0.50 ± 0.18` | `0.07 ± 0.01` | `1.30 ± 0.20` | `0.169` |
| `CA-Ours (bare)` *(同裸骨架)* | **`0.15 ± 0.03`** | `0.85 ± 0.01` | `0.65 ± 0.14` | `0.55 ± 0.08` | **`0.67 ± 0.20`** | `0.51 ± 0.20` | `0.07 ± 0.01` | `1.25 ± 0.16` | `0.182` |
| **`CA-Ours (V9+AB)`** *(完整版)* | `0.14 ± 0.04` | **`0.85 ± 0.01`** | **`0.79 ± 0.06`** | **`0.63 ± 0.12`** | `0.63 ± 0.16` | `0.46 ± 0.21` | `0.08 ± 0.01` | **`1.12 ± 0.22`** | **`0.215`** |

---

## 六、可视化实验控制台（超参 + 提示词 + top-k 一体化控制界面）

不想手敲命令行时，可以直接启动零依赖内置 Web 控制台（仅依赖 Python 标准库，Windows / Linux 通用）：

```bash
# 本地直接启动
python experiments/realtalk_exp2/control_panel.py --port 8765
# 浏览器打开 http://127.0.0.1:8765

# 如果跑在远程 Linux 服务器上，先本地端口转发：
ssh -L 8765:127.0.0.1:8765 <user>@<server>
# 然后本机浏览器打开 http://127.0.0.1:8765
```

控制台支持：
- **一键预设切换**：`Orig 标准 150` / `Orig 标准 519` / `CA 去积极偏置 150` / `A1N 掩码+中性 150`；
- **全量超参实时控制**：`model`、`judge_model`、`temperature`、`top_p`、`max_tokens`、`state_temperature`、`workers`、`judge_workers`、**`RAG top-k`（默认 `3`）**、**`AUM top-k`（默认 `3`）**、**`PHF 邻居 top-k`（默认 `2`）**、`mask_self_turns`、`max_cb_turns`、`apply_rule_ab`、`limit`；
- **全量提示词可视化编辑**：统一生成 `System Prompt` / `User Template`、`HumanLM` 潜状态提示词、`Ours (V9+AB)` 追加约束及 `Rule A+B` 条款；每次运行自动存档 `work_runs/<run_name>/run_config.json`；
- **安全校验与实时监控**：支持 `Dry-Run 校验配置`（0 API 费用）、启动/停止任务、实时滚动日志、自动渲染 8 项官方指标结果对比表，并支持导出 JSON 配置给 CLI 复跑：
  ```bash
  python experiments/realtalk_exp2/run_experiment_from_config.py --config my_run.json
  ```
