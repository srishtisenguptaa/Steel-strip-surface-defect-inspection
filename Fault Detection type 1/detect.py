"""Curl / damage warning on trim-shear video.
Score = % of zone pixels with a strong edge that the normal reference frames never had there."""

import cv2, numpy as np, csv, sys, os
from collections import deque

# Zone polygons are in pixels of the 1280x960 frame. Redo them if a camera moves.
CAMS = {
 "C28": {"ref": (0, 4), "zones": {
   "near": [(1110,440),(800,610),(740,690),(590,790),(470,830),(470,950),(650,900),(830,760),(900,640),(1150,490)],
   "far":  [(100,640),(230,590),(480,500),(600,430),(640,470),(500,560),(250,660),(130,710)]}},
 "C29": {"ref": (31, 35), "zones": {   # no clean stretch in this clip: calmest one used
   "far":  [(620,270),(760,260),(880,370),(1000,470),(1260,620),(1190,660),(1000,590),(870,490),(760,370)],
   "near": [(470,540),(560,540),(640,660),(760,780),(690,800),(560,690)]}},
}
EDGE_MARGIN = 40      # how much stronger than the reference an edge must be
WINDOW = 18           # about 1 s at 18 fps

def gradient(frame):
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5,5), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

def frames(path):
    v = cv2.VideoCapture(path); fps = v.get(cv2.CAP_PROP_FPS); i = 0
    while True:
        ok, f = v.read()
        if not ok: return
        yield i / fps, f, fps
        i += 1

def run(cam, path, ref_time=None):
    if not os.path.isfile(path): sys.exit(f"video not found: {os.path.abspath(path)}")
    if not cv2.VideoCapture(path).isOpened(): sys.exit(f"OpenCV cannot open: {path}")
    cfg = CAMS[cam]; t0, t1 = ref_time or cfg["ref"]; ref = None
    for t, f, _ in frames(path):
        if t0 <= t <= t1:
            g = gradient(f); ref = g if ref is None else np.maximum(ref, g)
        if t > t1: break
    if ref is None: sys.exit(f"the video has no frames between {t0} s and {t1} s")
    limit = cv2.dilate(ref, np.ones((9,9))) + EDGE_MARGIN   # tolerate small vibration
    masks = {}
    for z, p in cfg["zones"].items():
        m = np.zeros(ref.shape, np.uint8); cv2.fillPoly(m, [np.array(p)], 1); masks[z] = m > 0
    hist = {z: deque(maxlen=WINDOW) for z in masks}
    out, rows = None, []
    for t, f, fps in frames(path):
        excess = gradient(f) > limit
        row = {"time_s": round(t, 2)}; vis = f.copy(); worst = 0
        for z, m in masks.items():
            s = 100 * excess[m].mean(); hist[z].append(s)
            med = float(np.median(hist[z])); row[z] = round(med, 2)
            level = 2 if med > 6 else 1 if med > 2 else 0     # starting thresholds, tune these
            worst = max(worst, level)
            col = [(0,200,0), (0,200,255), (0,0,255)][level]
            cv2.polylines(vis, [np.array(cfg["zones"][z])], True, col, 3)
            vis[m & excess] = col
            cv2.putText(vis, f"{z}: {med:.1f}", cfg["zones"][z][0], 0, 1, col, 3)
        label = ["NORMAL", "WATCH", "DAMAGE ALARM"][worst]
        cv2.rectangle(vis, (0,900), (520,960), (0,0,0), -1)
        cv2.putText(vis, f"{t:5.1f}s  {label}", (10,942), 0, 1.2,
                    [(0,200,0), (0,200,255), (0,0,255)][worst], 3)
        if out is None:
            out = cv2.VideoWriter(f"{cam}_detection.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (960,720))
        out.write(cv2.resize(vis, (960,720)))
        row["state"] = label; rows.append(row)
    out.release()
    with open(f"{cam}_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    return rows

if __name__ == "__main__":
    if len(sys.argv) not in (3, 5) or sys.argv[1] not in CAMS:
        sys.exit("usage: python detect.py C28|C29 video.mp4 [ref_start_sec ref_end_sec]")
    ref_time = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) == 5 else None
    run(sys.argv[1], sys.argv[2], ref_time)