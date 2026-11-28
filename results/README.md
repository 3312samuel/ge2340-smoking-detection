# Results (Google Colab, NVIDIA Tesla T4, 28 Nov 2026)

Produced by `notebooks/colab_eval.ipynb`. Person crops used by SAM 3 (`results/crops/`) are not
published because they show participants' faces.

| File | What it is | Report |
|---|---|---|
| `frozen_thresholds.json` | Thresholds chosen on the dev split before the test run (Stage 1 ratio 1.15, A2 0.55, A3 0.30) | §2.4 |
| `dev_sweep_stage1.csv`, `dev_sweep_A2.csv`, `dev_sweep_A3.csv`, `fig_dev_threshold_A3.png` | Dev-split threshold sweeps | §2.4 |
| `raw_scores.csv` | One row per clip: min hand-mouth ratio, SAM 3 score, detector score, per-stage latency | — |
| `pose_seqs.json` | Per-frame hand-mouth ratio for every tracked person (lets Stage 1 be re-evaluated without a GPU) | — |
| `metrics_test.csv`, `fig_metrics_test.png` | Test precision / recall / F1 for A1, A2, A3 | Table 2 |
| `false_alarms_by_gesture.csv`, `fig_false_alarms.png` | False alarms per non-smoking gesture | Table 3 |
| `recall_by_distance.csv` | Test recall at near / far distance | §4.3 |
| `latency_summary.csv` | Measured latency per component | Table 1 |
| `image_eval_raw.csv` | Roboflow v11 validation images (400): SAM 3 and YOLO26n scores, size bucket, latency | — |
| `image_eval_summary.csv`, `image_eval_recall_by_size.csv`, `fig_recall_by_size.png` | Image-level results at the frozen thresholds | Table 4 |
| `image_eval_yolo_thresholds.csv` | YOLO26n at 0.25 vs 0.55 (from `scripts/image_eval_thresholds.py`) | Table 4 |
| `cigarette_detector/` | Training curves and validation metrics of the A2 detector | §3 |

Re-run the analysis without a GPU:
```
python src/analyze.py                      # test tables from raw_scores.csv + pose_seqs.json
python scripts/image_eval_thresholds.py    # image-level threshold comparison
```
