#!/usr/bin/env bash
set -euo pipefail

# Portable end-to-end runner for REALTALK Table 2 (5 Baselines + 8-metric evaluation)
# Usage:
#   source experiments/realtalk_exp2/.env
#   bash experiments/realtalk_exp2/baselines_5methods/scripts/run_all.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/realtalk_exp2"
OURS_DIR="$EXP_DIR/ours_v9_ruleab"
BASE_DIR="$EXP_DIR/baselines_5methods"
SCRIPTS="$BASE_DIR/scripts"

PY_API="${PY_API:-python3}"
PY_EVAL="${PY_EVAL:-$PY_API}"
WORK_DIR="${WORK_DIR:-$BASE_DIR/work_repro}"
MODEL="${MODEL:-deepseek-v4-flash-0731}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o-mini-2024-07-18}"

mkdir -p "$WORK_DIR/profiles" "$WORK_DIR/out"

echo "=== [1/5] Build Ca-only profiles (Memory, PHF stage1, AUM, HumanLM) ==="
"$PY_API" "$SCRIPTS/build_profiles.py" \
  --repo "$REPO_ROOT" \
  --dataset "$REPO_ROOT/dataset" \
  --output-dir "$WORK_DIR/profiles" \
  --phase stage1 --model "$MODEL" --workers 4

echo "=== [2/5] Build Contriever retrieval (RAG top-3, AUM top-3, PHF top-2 peers) ==="
"$PY_EVAL" "$SCRIPTS/build_retrieval.py" \
  --repo "$REPO_ROOT" \
  --dataset "$REPO_ROOT/dataset" \
  --profiles-dir "$WORK_DIR/profiles" \
  --rag-topk 3 --aum-budget 3 --phf-topk 2

echo "=== [3/5] Distill PHF Collaborative Field (Ca-only peers) ==="
"$PY_API" "$SCRIPTS/build_profiles.py" \
  --repo "$REPO_ROOT" \
  --dataset "$REPO_ROOT/dataset" \
  --output-dir "$WORK_DIR/profiles" \
  --phase phf_field --model "$MODEL" --workers 4

echo "=== [4/5] Generate 519 responses for all 5 baselines ==="
for m in memory rag phf aum humanlm; do
  "$PY_API" "$SCRIPTS/run_baselines.py" \
    --repo "$REPO_ROOT" \
    --frozen "$OURS_DIR/frozen_refs" \
    --profiles-dir "$WORK_DIR/profiles" \
    --work-dir "$WORK_DIR" \
    --method "$m" --model "$MODEL" --workers 10
done

echo "=== [5/5] Evaluate Local 5 + GPT Judge 3 + Compile Table 2 ==="
"$PY_EVAL" "$SCRIPTS/eval_all8.py" \
  --mode local5 \
  --repo "$REPO_ROOT" \
  --frozen "$OURS_DIR/frozen_refs" \
  --work-dir "$WORK_DIR" \
  --methods memory,rag,phf,aum,humanlm

for m in memory rag phf aum humanlm; do
  "$PY_API" "$OURS_DIR/judge_arm.py" \
    --repo "$REPO_ROOT" \
    --dataset "$REPO_ROOT/dataset" \
    --frozen-local "$OURS_DIR/frozen_refs/results_with_local_metrics.jsonl" \
    --ref-judge "$OURS_DIR/frozen_refs/ref_judge_scored.jsonl" \
    --prompt-dir "$OURS_DIR/prompts/paper-align" \
    --gen "$WORK_DIR/out/$m/generated.jsonl" \
    --out "$WORK_DIR/out/judge-$m" \
    --label "$m" --model "$JUDGE_MODEL" --workers 12
done

"$PY_EVAL" "$SCRIPTS/eval_all8.py" \
  --mode summarize \
  --repo "$REPO_ROOT" \
  --frozen "$OURS_DIR/frozen_refs" \
  --work-dir "$WORK_DIR" \
  --methods memory,rag,phf,aum,humanlm

echo "ALL DONE. Summary written to: $WORK_DIR/SUMMARY_TABLE2.md"
