# REALTALK 实验二（Table 2）干净复现版必读入口

本分支（**`release/realtalk-exp2-clean-repro`**）基于论文 Table 2 冻结代码（V9：`5927bbff03fda74eebaeb99e0c57203a644cfd74`）整理，提供可直接克隆运行的**原版 `Ours`、5 个标准对比基线（`Orig`）与独立封装的 `CA3` 分析版**，所有脚本均已去私有服务器路径并通过密钥扫描：

- **仓库地址**：`https://github.com/Lemonlning-creator/memory.git`（分支：`release/realtalk-exp2-clean-repro`；镜像：`https://github.com/Nobody-ly/memory.git`）

## 核心文档索引（必读）

| 文档 | 内容说明 |
| :--- | :--- |
| [**`REALTALK_EXP2_REPRO_GUIDE.md`**](REALTALK_EXP2_REPRO_GUIDE.md) | **总复现指南**：环境搭建、`.env` 配置、原版 `Ours (V9 + Rule A+B)` 复现、5 个标准基线（`Memory / RAG / PHF / AUM / HumanLM`）全量 519 复现命令、可视化控制台（`control_panel.py`）用法与预期结果表 |
| [**`experiments/realtalk_exp2/ca3_calibrated_5baselines/README.md`**](experiments/realtalk_exp2/ca3_calibrated_5baselines/README.md) | **`CA3` 独立隔离版说明**：相对原版 `Orig` 的 5 项修改清单（`Memory 3+1 / RAG 1 / AUM 1 / PHF 1`、`T=0.8 / state_T=0.0`、不限句长效价校准、去论文名、纯本地 5 指标模式）、核心提示词中英文对照、一键复现与全量 519 结果表 |
| [**`experiments/realtalk_exp2/baselines_5methods/summaries/HANDOFF_FOR_PAPER_ZH.md`**](experiments/realtalk_exp2/baselines_5methods/summaries/HANDOFF_FOR_PAPER_ZH.md) | **论文修改交接说明**：用于回复 Reviewer 3 W1 的正式全量 519 Table 2 数据、配对 Wilcoxon 显著性检验及 [`TABLE2_UPDATED.tex`](experiments/realtalk_exp2/baselines_5methods/summaries/TABLE2_UPDATED.tex) |
| [**`experiments/realtalk_exp2/ours_v9_ruleab/METHOD.md`**](experiments/realtalk_exp2/ours_v9_ruleab/METHOD.md) | **原版 `Ours (V9 + Rule A+B)` 方法与重放说明**：冻结 V9 产物、Rule A+B 条件条款与 [`RESULTS.md`](experiments/realtalk_exp2/ours_v9_ruleab/RESULTS.md) |

---

# 用户画像对话 Agent

这是一个个性化对话系统。系统会在对话过程中读取用户画像、生成个性化回复，并根据用户输入尝试更新画像中的长期信息和近期状态。

## 当前系统架构

当前项目由 4 个核心部分组成：

1. `app.py`
   Flask 服务入口，负责提供页面和后端 API。
2. `frontend/`
   前端静态页面，包含聊天界面和画像展示界面。
3. `agent.py`
   用户画像 Agent 的核心逻辑，包括：
   - 加载/保存用户画像
   - 组装提示词并调用大模型
   - 基于模型分析更新画像
   - ...
4. `user_profile.json`
   本地用户画像数据文件，系统运行过程中会持续读取和更新。

## 环境要求

- Python `3.10+`，建议 `3.11`
- 可访问的 OpenAI 兼容模型服务
- Windows、macOS、Linux 均可运行

## 启动步骤

1. 安装依赖：`pip install -r requirements.txt`
2. 修改 `agent.py` 中的 `api_key`、`base_url`、`MODEL`
3. 检查或编辑 `user_profile.json` 的初始画像
4. 运行：`python app.py`
5. 打开浏览器访问 `http://127.0.0.1:5000`
