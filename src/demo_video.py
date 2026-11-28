"""Make an annotated demo video of the two-stage pipeline (for the presentation).

For each clip the video shows, frame by frame:
  * the YOLO26n-pose skeleton and a nose-wrist line,
  * the live hand-mouth ratio and the Stage-1 status (watching / hand at mouth / TRIGGERED),
  * once Stage 1 triggers: the person crop sent to SAM 3, its "cigarette" score,
    and the final decision (ALERT if score >= the frozen threshold).
The same frozen thresholds as in the evaluation are used (results/frozen_thresholds.json).
Clips are joined one after another into a single 1280x720 H.264 video.

Usage (Colab, after the setup cells of colab_eval.ipynb):
  python -u src/demo_video.py --clips /content/drive/MyDrive/ge2340/clips \
      p1_smoking_near_3.mp4 p1_pen_mouth_near_3.mp4 p2_smoking_mime_near_2.mov p3_smoking_far_1.mov
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import crop_person  # noqa: E402
from stage1_pose import NOSE, L_WRIST, R_WRIST, mouth_ratio  # noqa: E402

W, H = 1280, 720
GREEN, RED, AMBER, WHITE, GREY = (60, 200, 60), (40, 40, 230), (0, 190, 255), (255, 255, 255), (170, 170, 170)


def letterbox(img, w=W, h=H):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out, s, x, y


def panel(img, lines, x=16, y=16, width=430):
    h = 18 + 30 * len(lines)
    over = img.copy()
    cv2.rectangle(over, (x, y), (x + width, y + h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (x + 12, y + 32 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)


def title_card(text, sub, n=45):
    frames = []
    for _ in range(n):
        f = np.full((H, W, 3), 30, np.uint8)
        cv2.putText(f, text, (60, H // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, WHITE, 3, cv2.LINE_AA)
        cv2.putText(f, sub, (60, H // 2 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREY, 2, cv2.LINE_AA)
        frames.append(f)
    return frames


def process_clip(path, pose, sam3, th, sustain_s, writer):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    theta, tau = th["stage1_ratio"], th["A3"]
    run_start, prev_ok, best = {}, {}, {}
    triggered_at, sam3_score, sam3_crop = None, None, None
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = k / fps
        res = pose.track(frame, persist=True, conf=0.5, imgsz=640, verbose=False,
                         tracker="bytetrack.yaml")[0]
        vis = res.plot(boxes=False, labels=False, conf=False)
        ratio_now = None
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            ids = res.boxes.id.int().cpu().tolist()
            boxes = res.boxes.xyxy.cpu().numpy()
            kxy = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for i, tid in enumerate(ids):
                r = mouth_ratio(kxy[i], kc[i])
                if r is None:
                    run_start.pop(tid, None)
                    continue
                ratio_now = r if ratio_now is None else min(ratio_now, r)
                # nose-wrist line to the closer wrist
                w = min((L_WRIST, R_WRIST), key=lambda j: np.linalg.norm(kxy[i][NOSE] - kxy[i][j]))
                col = RED if r < theta else GREEN
                cv2.line(vis, tuple(int(v) for v in kxy[i][NOSE]), tuple(int(v) for v in kxy[i][w]), col, 3)
                if r < theta:
                    if tid not in run_start or prev_ok.get(tid) != k - 1:
                        run_start[tid] = t
                        best[tid] = (r, frame.copy(), boxes[i])
                    elif r < best[tid][0]:
                        best[tid] = (r, frame.copy(), boxes[i])
                    prev_ok[tid] = k
                    if triggered_at is None and t - run_start[tid] >= sustain_s:
                        triggered_at = t
                        _, bf, bb = best[tid]
                        sam3_crop = crop_person(bf, bb, pad=0.3)
                        if sam3_crop is not None:
                            sam3_score, _ = sam3.score(sam3_crop)
                else:
                    run_start.pop(tid, None)

        out, s, ox, oy = letterbox(vis)
        lines = [(f"hand-mouth ratio: {ratio_now:.2f}  (theta = {theta:.2f})" if ratio_now is not None
                  else "hand-mouth ratio: -", WHITE)]
        if triggered_at is None:
            held = max((t - st for st in run_start.values()), default=0.0)
            lines.append((f"Stage 1: hand at mouth {held:.1f} s / {sustain_s:.0f} s" if run_start
                          else "Stage 1: watching", AMBER if run_start else GREY))
        else:
            lines.append((f"Stage 1: TRIGGERED at {triggered_at:.1f} s", AMBER))
            if sam3_score is not None:
                alert = sam3_score >= tau
                lines.append((f"Stage 2 SAM 3 'cigarette': {sam3_score:.2f}  (tau = {tau:.2f})", WHITE))
                lines.append(("ALERT: smoking suspected" if alert else "NO ALERT: no cigarette found",
                              RED if alert else GREEN))
        panel(out, lines)
        if sam3_crop is not None:  # show what SAM 3 looked at
            c = sam3_crop
            cs = 200 / max(c.shape[:2])
            c = cv2.resize(c, (int(c.shape[1] * cs), int(c.shape[0] * cs)))
            x0, y0 = W - c.shape[1] - 16, H - c.shape[0] - 40
            out[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c
            cv2.putText(out, "crop sent to SAM 3", (x0, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        writer.write(out)
        k += 1
    cap.release()
    return sam3_score, triggered_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="clip file names inside --clips")
    ap.add_argument("--clips", default="/content/drive/MyDrive/ge2340/clips")
    ap.add_argument("--pose", default="yolo26n-pose.pt")
    ap.add_argument("--sam3", default="models/sam3.pt")
    ap.add_argument("--thresholds", default="results/frozen_thresholds.json")
    ap.add_argument("--out", default="results/demo.mp4")
    args = ap.parse_args()

    from ultralytics import YOLO
    from stage2_sam3 import Sam3Verifier
    th = json.loads(Path(args.thresholds).read_text())
    sustain = th.get("sustain_s", 1.0)
    print("Loading models...", flush=True)
    sam3 = Sam3Verifier(args.sam3, prompt="cigarette")

    raw = Path(args.out).with_suffix(".raw.mp4")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for name in args.files:
        path = Path(args.clips) / name
        gesture = "_".join(Path(name).stem.split("_")[1:-2])
        for f in title_card(gesture.replace("_", " "), name):
            writer.write(f)
        pose = YOLO(args.pose)  # fresh tracker per clip
        score, trig = process_clip(path, pose, sam3, th, sustain, writer)
        print(f"{name}: triggered={trig} sam3={score}", flush=True)
    writer.release()

    if shutil.which("ffmpeg"):  # re-encode to H.264 so it plays in browsers, QuickTime and Zoom
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", args.out], check=True)
        raw.unlink()
    else:
        raw.rename(args.out)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
