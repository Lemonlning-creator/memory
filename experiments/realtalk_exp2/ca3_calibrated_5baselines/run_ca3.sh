#!/usr/bin/env bash
set -euo pipefail

# Standalone runner for CA3 (No-Length-Limit Valence Calibration + 3+1/1/1/1)
# Default runs Generation + Local 5 metrics (NO GPT Judge cost).
# Set RUN_JUDGE=1 to also run GPT Judge on the 519 outputs.

CA3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$CA3_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
OURS_DIR="$EXP_DIR/ours_v9_ruleab"
BASE_SCRIPTS="$EXP_DIR/baselines_5methods/scripts"

PY_API="${PY_API:-python3}"
PY_EVAL="${PY_EVAL:-$PY_API}"
WORK_DIR="${WORK_DIR:-$CA3_DIR/work_ca3_repro}"
RUN_JUDGE="${RUN_JUDGE:-0}"
MODEL="${MODEL:-deepseek-v4-flash-0731}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o-mini-2024-07-18}"

echo "=== [1/3] CA3 Full-519 Generation (5 baselines, Mem 3+1 / RAG 1 / AUM 1 / PHF 1, T=0.8, top_p=0.9, state_T=0.0) ==="
for m in memory rag phf aum humanlm; do
  "$PY_API" "$CA3_DIR/run_ca3.py" \
    --work-dir "$WORK_DIR" \
    --method "$m" \
    --model "$MODEL" \
    --temperature 0.8 --top-p 0.9 --state-temperature 0.0 \
    --rag-topk 1 --aum-budget 1 --mem-items 3 --mem-style 1 \
    --workers 10
done

echo "=== [2/3] Local 5 Metrics (ROUGE-L / BERTScore / CardiffNLP Sentiment, Emotion, Intimacy) ==="
"$PY_EVAL" "$BASE_SCRIPTS/eval_all8.py" \
  --mode local5 \
  --repo "$REPO_ROOT" \
  --frozen "$OURS_DIR/frozen_refs" \
  --work-dir "$WORK_DIR" \
  --methods ca3-memory,ca3-rag,ca3-phf,ca3-aum,ca3-humanlm

if [ "$RUN_JUDGE" = "1" ]; then
  echo "=== [3/3] Optional GPT Judge (Reflective / Grounding / Empathy) ==="
  for m in memory rag phf aum humanlm; do
    "$PY_API" "$OURS_DIR/judge_arm.py" \
      --repo "$REPO_ROOT" \
      --dataset "$REPO_ROOT/dataset" \
      --frozen-local "$OURS_DIR/frozen_refs/results_with_local_metrics.jsonl" \
      --ref-judge "$OURS_DIR/frozen_refs/ref_judge_scored.jsonl" \
      --prompt-dir "$OURS_DIR/prompts/paper-align" \
      --gen "$WORK_DIR/out/ca3-$m/generated.jsonl" \
      --out "$WORK_DIR/out/judge-ca3-$m" \
      --label "ca3-$m" \
      --model "$JUDGE_MODEL" \
      --workers 12
  done
else
  echo "=== [3/3] Skipped GPT Judge (set RUN_JUDGE=1 to enable) ==="
fi

echo "CA3_DONE -> $WORK_DIR"
