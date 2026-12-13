#!/usr/bin/env bash
# The whole training loop after labelling, in one command (run from anywhere):
#     bash training/run_all.sh                 # prepare -> train (MPS) -> best.pt -> evaluate
#     EPOCHS=30 bash training/run_all.sh       # fewer epochs
#     bash training/run_all.sh --device cpu    # extra args go to train.py
# Environment: EPOCHS (60), IMGSZ (640), BATCH (16), FRESH (training/data/fresh), PY (.venv/bin/python)
#              LABELED (training/data/labeled), DATASET (training/dataset), NO_DEPLOY=1 (don't copy best.pt)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
EPOCHS="${EPOCHS:-60}"; IMGSZ="${IMGSZ:-640}"; BATCH="${BATCH:-16}"
FRESH="${FRESH:-$HERE/data/fresh}"
LABELED="${LABELED:-$HERE/data/labeled}"
DATASET="${DATASET:-$HERE/dataset}"
OUT="${OUT:-$HERE/eyereach.pt}"
DEPLOY_ARGS=()
[[ "${NO_DEPLOY:-0}" == "1" ]] && DEPLOY_ARGS=(--no-deploy)
[[ -n "${DEPLOY:-}" ]] && DEPLOY_ARGS=(--deploy "$DEPLOY")
NAME="eyereach_$(date +%Y%m%d_%H%M%S)"

echo "=== 1/3 prepare dataset ($LABELED -> $DATASET)"
"$PY" "$HERE/prepare.py" --src "$LABELED" --out "$DATASET"

echo; echo "=== 2/3 train ($EPOCHS epochs, imgsz $IMGSZ) -> $OUT + best.pt"
"$PY" "$HERE/train.py" --data "$DATASET/data.yaml" --epochs "$EPOCHS" --imgsz "$IMGSZ" --batch "$BATCH" \
    --name "$NAME" --out "$OUT" ${DEPLOY_ARGS[@]+"${DEPLOY_ARGS[@]}"} "$@"

echo; echo "=== 3/3 evaluate on fresh photos ($FRESH)"
if compgen -G "$FRESH/labels/*.txt" >/dev/null || compgen -G "$FRESH/*.txt" >/dev/null; then
  "$PY" "$HERE/evaluate.py" "$FRESH" --model "$OUT" --imgsz "$IMGSZ" --save-images 6 ${EVAL_OUT:+--out "$EVAL_OUT"}
else
  echo "No labelled fresh photos in $FRESH - skipped. To get the comparison chart:"
  echo "  capture 15-30 NEW photos -> training/data/fresh_raw, then"
  echo "  $PY training/autolabel.py training/data/fresh_raw --out training/data/fresh"
  echo "  $PY training/review.py --dir training/data/fresh        # check every photo"
  echo "  $PY training/evaluate.py training/data/fresh"
fi
echo; echo "Done. Model: $OUT$([[ "${NO_DEPLOY:-0}" == "1" ]] || echo " and best.pt (hot-swapped by the app)")"
