# CA3 独立封装版：去正向偏置 + 精简预算（5 基线全量 519）

本目录（`experiments/realtalk_exp2/ca3_calibrated_5baselines/`）与同分支（`release/realtalk-exp2-clean-repro`）下的原版交付目录 `../baselines_5methods/` 与 `../ours_v9_ruleab/` **完全隔离**，互不覆盖、互不影响。

- **GitHub 仓库**：`https://github.com/Lemonlning-creator/memory.git`（镜像：`https://github.com/Nobody-ly/memory.git`）
- **所属分支**：`release/realtalk-exp2-clean-repro`
- **定位说明**：本版为**去 RLHF 默认正向/积极偏置 + 精简检索预算 + 不限句长 + 去论文名任务提示词**的独立分析实验版本，已包含全量 `519/519` 生成结果与本地 5 指标汇总（默认跳过 GPT Judge，可按需开启）。

---

## 一、目录结构

```text
experiments/realtalk_exp2/ca3_calibrated_5baselines/
├── README.md                                    # 本说明文档
├── config.json                                  # 完整超参与提示词配置快照（可直接传给统一运行器）
├── run_ca3.py                                   # 独立可移植生成脚本（无服务器硬编码路径）
├── run_ca3.sh                                   # 一键运行脚本（默认生成+本地5指标；设 RUN_JUDGE=1 开启Judge）
├── profiles_top1/                               # PHF top-1 同伴邻居与重提的 Field 画像
│   ├── phf_neighbors.json
│   └── phf_profiles.json
└── results_full519/                             # 已跑完的全量 519 归档结果（5/5 均为 519/519）
    ├── summary_ca3_local5_full519.json          # 全量 519 本地 5 指标汇总 JSON
    └── out/
        ├── ca3-memory/                          # generated.jsonl + local_annotations.json + bertscore_f1.json
        ├── ca3-rag/
        ├── ca3-phf/
        ├── ca3-aum/
        └── ca3-humanlm/
```

---

## 二、核心参数配置一览

| 维度 | 本版（`CA3`）设置 | 说明 |
| :--- | :--- | :--- |
| **覆盖方法** | `memory / rag / phf / aum / humanlm` | 仅 5 个对比基线，不改动 `Ours` |
| **生成模型与解码** | `deepseek-v4-flash-0731`，`temperature=0.8`，`top_p=0.9`，`max_tokens=300` | `enable_thinking=False` |
| **潜状态推理（HumanLM）** | `state_temperature=0.0`，`top_p=0.1`，`max_tokens=450` | 低温防阶段 1 飘回 `happy/joy` |
| **检索 / 记忆预算** | `Memory 3+1` / `RAG top-1` / `AUM top-1`（最高余弦分） / `PHF top-1` 同伴 | 全部极简预算 |
| **阶段 B 提示词设计** | **不限制句长** + 强效价与情感校准（禁用 `!`/笑声/积极形容词/乐观收尾、禁止镜像附和）+ **完全去除论文/方法名** | 消除正向讨好偏置，同时保持自然篇幅（182–208 字） |
| **评测模式** | 默认**仅跑本地 5 指标**（`ROUGE-L / BERTScore / CardiffNLP Sentiment, Emotion, Intimacy`），0 Judge 费用 | 如需补跑 GPT Judge，只需设 `RUN_JUDGE=1` 直接对 `results_full519/out/ca3-*` 评分 |

---

## 三、如何运行

### 1. 一键从头复现（生成 + 本地 5 指标，不调 Judge）

```bash
set -a; source experiments/realtalk_exp2/.env; set +a
PY_API=.venv-api/bin/python \
PY_EVAL=.venv-eval/bin/python \
bash experiments/realtalk_exp2/ca3_calibrated_5baselines/run_ca3.sh
```

### 2. 直接对已归档的 519 生成结果补跑 GPT Judge（无需重跑生成）

```bash
set -a; source experiments/realtalk_exp2/.env; set +a
OURS_DIR=experiments/realtalk_exp2/ours_v9_ruleab
RES_DIR=experiments/realtalk_exp2/ca3_calibrated_5baselines/results_full519

for m in memory rag phf aum humanlm; do
  .venv-api/bin/python $OURS_DIR/judge_arm.py \
    --gen $RES_DIR/out/ca3-$m/generated.jsonl \
    --out $RES_DIR/out/judge-ca3-$m \
    --label ca3-$m \
    --model gpt-4o-mini-2024-07-18 \
    --workers 12
done
```

### 3. 通过可视化控制台加载本配置

```bash
python experiments/realtalk_exp2/control_panel.py --port 8765
# 浏览器打开 http://127.0.0.1:8765，点击预设按钮「CA3 不限句长 519 (无Judge)」
```

---

## 四、已跑完的全量 519 本地 5 指标结果（10-speaker macro mean ± sample std）

| Method *(全量 519)* | Lexical ↑ | Semantic ↑ | **Sentiment ↑** | **Emotion ↑** | **Intimacy ↓** | 平均字数 | `pos% / neu% / neg%` | `joy%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CA3-memory`** *(3+1)* | `0.14 ± 0.03` | `0.85 ± 0.01` | **`0.62 ± 0.15`** | **`0.42 ± 0.11`** | `0.08 ± 0.02` | `190.6` | `48% / 33% / 19%` | `38.2%` |
| **`CA3-rag`** *(top-1)* | `0.13 ± 0.02` | `0.85 ± 0.01` | **`0.58 ± 0.13`** | **`0.40 ± 0.12`** | `0.08 ± 0.02` | `182.0` | `45% / 38% / 18%` | `31.6%` |
| **`CA3-phf`** *(top-1)* | `0.15 ± 0.03` | `0.85 ± 0.01` | **`0.61 ± 0.17`** | **`0.47 ± 0.15`** | `0.08 ± 0.01` | `199.9` | `54% / 32% / 14%` | `46.6%` |
| **`CA3-aum`** *(top-1)* | `0.13 ± 0.03` | `0.85 ± 0.01` | **`0.57 ± 0.15`** | **`0.40 ± 0.14`** | `0.08 ± 0.02` | `192.3` | `47% / 35% / 18%` | `33.5%` |
| **`CA3-humanlm`** *(state_T=0)* | `0.14 ± 0.02` | `0.85 ± 0.01` | **`0.60 ± 0.12`** | **`0.43 ± 0.17`** | `0.08 ± 0.02` | `207.8` | `51% / 33% / 17%` | `43.5%` |
| *对照：`Orig-Ours (V9+AB)`* | `0.14 ± 0.04` | **`0.86 ± 0.01`** | **`0.65 ± 0.18`** | **`0.52 ± 0.22`** | **`0.07 ± 0.01`** | `77.8` | `66% / 21% / 13%` | `59.9%` |
| *真值 GT 边际分布* | — | — | — | — | — | `132.5` | `53% / 29% / 18%` | `51.3%` |

---

## 五、指标解读补充：为何 `Lexical / Semantic / Intimacy` 直观上较接近？

1. **`Lexical ↑`（ROUGE-L 词面重叠）**：只统计字面完全相同词的重合度，开放式聊天同一意思有大量等价表达，天然集中在 `0.13–0.16`。
2. **`Semantic ↑`（BERTScore `roberta-large` L17）**：未缩放 `roberta-large` 嵌入空间对任意正常英文口语的地板高达 `~0.82`，同底座强模型（`deepseek-v4-flash`）有效区分空间集中在 `0.84–0.86`（`Ours 0.86` 为最高；原论文 `REALTALK [9]` 的 `0.78` 主因为 8B 小模型微调代差）。
3. **`Intimacy ↓`（归一化亲密度 MAE）**：REALTALK 全为熟人日常闲聊，真值与生成句亲密度集中在窄带内，误差天然在 `0.07–0.08`（`CA3` 已将 5 个基线推至 `0.08`，差于 `Ours` 的 `0.07`）。
