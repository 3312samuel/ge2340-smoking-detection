"""Recompute image-level YOLO26n recall at several thresholds from results/image_eval_raw.csv.

Used for Table 4 of the report (YOLO26n at 0.25 vs. the video-tuned 0.55).
Usage: python scripts/image_eval_thresholds.py > results/image_eval_yolo_thresholds.csv
"""
import sys
import pandas as pd

raw = sys.argv[1] if len(sys.argv) > 1 else "results/image_eval_raw.csv"
d = pd.read_csv(raw)
y = d["gt_positive"] == 1
rows = []
for name, col, t in [("SAM 3 (zero-shot)", "sam3_score", 0.30),
                     ("YOLO26n detector", "det_score", 0.25),
                     ("YOLO26n detector", "det_score", 0.55)]:
    p = d[col] >= t
    row = {"model": name, "threshold": t,
           "recall": p[y].mean(), "FP_on_background": int((p & ~y).sum()),
           "n_background": int((~y).sum()), "precision": (p & y).sum() / max(p.sum(), 1)}
    for s in ["small", "medium", "large"]:
        row[f"recall_{s}"] = p[y & (d["gt_size"] == s)].mean()
    rows.append(row)
pd.DataFrame(rows).to_csv(sys.stdout, index=False, float_format="%.3f")
