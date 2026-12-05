#!/usr/bin/env bash
# Gate R2 Phases 1-2 on a Colab A100 (foreground via vm_run_job.py after vm_setup.sh).
# Fetches train_distill + val_tune scenes only (test_eval is never on this VM), picks the
# Teacher on val_tune, labels train_distill, renders the three arms, trains them with identical
# settings, and freezes the checkpoints with their val_tune thresholds. Every step is skipped
# when its output already exists, so a restarted job resumes.
set -euo pipefail
cd /content/repo
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
OUT=/content/out/r2; DATA=/content/r2; RUNS=/content/r2_runs
mkdir -p "$OUT" "$DATA" "$RUNS" /content/ckpt
SCENES="$(python3 - <<'PY'
import json
lock = json.load(open("benchmarks/frozen/rgbd-eval-v1.lock.json"))
print(",".join(str(s) for k in ("train_distill", "val_tune") for s in lock["splits"][k]["scenes"]))
PY
)"
echo "scenes on this VM (train_distill + val_tune): ${SCENES}"
[[ -f /content/out/fetch_log.json ]] || python3 -u benchmarks/colab/r0_fetch_data.py --scenes "${SCENES}"
bash benchmarks/colab/r2_install.sh sam2
python3 -m pip freeze > "$OUT/pip_freeze_a100.txt"
if [[ -f /content/r2_labels.tgz && ! -f "$DATA/label_manifest.json" ]]; then
  # Labels saved from an earlier VM of this gate: reuse them after checking every file's hash.
  tar -xzf /content/r2_labels.tgz -C "$DATA"
  python3 - "$DATA" <<'PY'
import json, sys
from pathlib import Path
from rgbd_lab.data.bop import sha256_file
root = Path(sys.argv[1])
man = json.loads((root / "label_manifest.json").read_text())
bad = [f for f, h in man["files"].items() if sha256_file(root / f) != h]
if bad or len(man["files"]) != len(list((root / "labels").glob("scene_*.jsonl"))):
    sys.exit(f"reused labels do not match their manifest: {bad}")
print("REUSED_LABELS", man["set_sha256"], man["n_frames"], flush=True)
PY
fi
[[ -f "$DATA/teacher_choice_val.json" ]] || \
  python3 -u benchmarks/colab/r2_data.py --stage teacher_val --out "$DATA"
cp "$DATA/teacher_choice_val.json" "$OUT/"
[[ -f "$DATA/label_manifest.json" ]] || python3 -u benchmarks/colab/r2_data.py --stage label --out "$DATA"
cp "$DATA/label_manifest.json" "$OUT/"
tar -czf /content/out/r2_labels.tgz -C "$DATA" labels label_manifest.json teacher_choice_val.json
echo "R2_LABELS_READY"
[[ -f "$DATA/dataset_manifest.json" ]] || python3 -u benchmarks/colab/r2_data.py --stage build --out "$DATA"
cp "$DATA/dataset_manifest.json" "$OUT/"
[[ -f /content/ckpt/rf-detr-seg-nano.pt ]] || \
  curl -sSfL -o /content/ckpt/rf-detr-seg-nano.pt "https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth"
[[ -f "$RUNS/widened_checkpoint.json" ]] || \
  python3 -u benchmarks/colab/r2_train.py --stage prepare --out "$RUNS"
cp "$RUNS/widened_checkpoint.json" "$OUT/"
for ARM in student_static student_motion_aware student_gt_ref; do
  if [[ ! -f "$RUNS/$ARM/run_meta.json" ]]; then
    rm -rf "${RUNS:?}/$ARM"
    python3 -u benchmarks/colab/r2_train.py --stage train --arm "$ARM" --data "$DATA" --out "$RUNS" \
      --budget-hours-per-arm "${TRAIN_BUDGET_H:-1.5}"
  fi
  python3 -u benchmarks/colab/r2_train.py --stage summarise --arm "$ARM" --data "$DATA" \
    --out "$RUNS" --artifacts "$OUT"
  tar -czf "/content/out/r2_ckpt_$ARM.tgz" -C "$RUNS" "$ARM/checkpoint_best_total.pth" \
    "$ARM/run_meta.json" "$ARM/metrics.csv"
  echo "R2_TRAINED $ARM"
done
python3 -u benchmarks/colab/r2_eval.py --stage val --data "$DATA" --runs "$RUNS" --out "$OUT" \
  | tee /content/out/r2_val.log
tar -czf /content/out/r2_results.tgz -C /content/out r2
tar -czf /content/out/r2_checkpoints.tgz -C "$RUNS" \
  student_static/checkpoint_best_total.pth student_motion_aware/checkpoint_best_total.pth \
  student_gt_ref/checkpoint_best_total.pth widened_checkpoint.json
if grep -q SIZE_RULE_SMALL /content/out/r2_val.log; then
  echo "R2_SIZE_RULE_SMALL: Nano is below the depth baseline on val_tune; stop and report"
  exit 3
fi
echo "R2_A100_DONE"
