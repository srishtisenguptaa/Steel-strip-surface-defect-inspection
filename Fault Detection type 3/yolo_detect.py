"""Train a YOLO classifier (normal / breakdown) from videos, then mark a video with it.

  python yolo_shear.py train --video BS.mp4 4:50 --video AS.mp4 4:50
  python yolo_shear.py run   --video BS.mp4

For each training video give the time up to which it is normal.
"""
import argparse, csv, json, shutil
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASSES = ("breakdown", "normal")


def seconds(text):
    total = 0.0
    for part in str(text).split(":"):
        total = total * 60 + float(part)
    return total


def square(frame, size):
    """Pad to a square so YOLO's centre crop cannot cut off the strip edges."""
    h, w = frame.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    padded = cv2.copyMakeBorder(frame, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.resize(padded, (size, size), interpolation=cv2.INTER_AREA)


def read(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"cannot open video: {Path(path).resolve()}")
    fps = video.get(cv2.CAP_PROP_FPS)
    index = 0
    while True:
        ok, frame = video.read()
        if not ok:
            return
        yield index / fps, fps, frame
        index += 1


def prepare(args):
    """Split by time blocks (not random frames): of every 5 blocks, 3 train, 1 val, 1 test."""
    data = Path(args.work) / "dataset"
    shutil.rmtree(data, ignore_errors=True)
    for split in ("train", "val", "test"):
        for name in CLASSES:
            (data / split / name).mkdir(parents=True, exist_ok=True)
    for number, (path, until) in enumerate(args.video):
        normal_until = seconds(until)
        next_time = 0.0
        for t, _, frame in read(path):
            if t < next_time:
                continue
            next_time += 1.0 / args.sample_fps
            if abs(t - normal_until) < args.transition:   # unclear frames near the change
                continue
            split = ("train", "train", "train", "val", "test")[int(t // args.block) % 5]
            name = "normal" if t < normal_until else "breakdown"
            cv2.imwrite(str(data / split / name / f"v{number}_{int(t * 1000):08d}.jpg"),
                        square(frame, args.imgsz))
    counts = {s: {c: len(list((data / s / c).glob("*.jpg"))) for c in CLASSES}
              for s in ("train", "val", "test")}
    print("frames:", counts)
    empty = [f"{s}/{c}" for s in counts for c, n in counts[s].items() if n == 0]
    if empty:
        raise SystemExit(f"no frames in {empty}: use longer videos or a smaller --block")
    return data


def probability(model, images, imgsz, device):
    index = next(i for i, n in model.names.items() if n == "breakdown")
    results = model.predict(images, imgsz=imgsz, device=device, verbose=False)
    return [float(r.probs.data[index]) for r in results]


def train(args):
    data = prepare(args)
    model = YOLO(args.weights)
    model.train(data=str(data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, patience=10,
                project=str(Path(args.work).resolve() / "runs"), name="cls", exist_ok=True,
                # keep the edges in view: no flips, little cropping, no erasing
                fliplr=0.0, scale=0.1, erasing=0.0, auto_augment=None)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    model = YOLO(str(best))

    def score(split, name):
        files = sorted(str(f) for f in (data / split / name).glob("*.jpg"))
        out = []
        for i in range(0, len(files), args.batch):
            out += probability(model, files[i:i + args.batch], args.imgsz, args.device)
        return np.array(out), np.array([Path(f).name.split("_")[0] for f in files])

    # alarm limit comes from the data: above 99.5 % of the normal validation frames
    limit = float(np.clip(np.percentile(score("val", "normal")[0], 99.5), 0.5, 0.99))
    (normal, normal_video), (broken, broken_video) = score("test", "normal"), score("test", "breakdown")
    report = {
        "limit": round(limit, 3), "imgsz": args.imgsz,
        "test_false_alarm_percent": round(100 * float((normal > limit).mean()), 1),
        "test_breakdown_found_percent": round(100 * float((broken > limit).mean()), 1),
    }
    percent = lambda values: round(100 * float((values > limit).mean()), 1) if len(values) else None
    # one line per video, so a failure on one camera is not hidden by the other
    report["per_video"] = {Path(path).name: {
        "false_alarm_percent": percent(normal[normal_video == f"v{i}"]),
        "breakdown_found_percent": percent(broken[broken_video == f"v{i}"]),
    } for i, (path, _) in enumerate(args.video)}
    shutil.copy(best, Path(args.work) / "model.pt")
    (Path(args.work) / "model.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def run(args):
    work = Path(args.work)
    settings = json.loads((work / "model.json").read_text())
    model = YOLO(str(work / "model.pt"))
    limit, imgsz = settings["limit"], settings["imgsz"]
    for path in args.video:
        stem = Path(path).stem
        writer, history = None, None
        with open(work / f"{stem}_scores.csv", "w", newline="") as handle:
            table = csv.writer(handle)
            table.writerow(["time_s", "breakdown_probability", "state"])
            for t, fps, frame in read(path):
                if writer is None:
                    history = deque(maxlen=max(1, round(fps * args.smooth)))
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(work / f"{stem}_marked.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                history.append(probability(model, square(frame, imgsz), imgsz, args.device)[0])
                value = float(np.median(history))
                alarm = value > limit
                state = "BREAKDOWN" if alarm else "NORMAL"
                colour = (0, 0, 255) if alarm else (0, 200, 0)
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 10)
                cv2.rectangle(frame, (0, h - 70), (650, h), (0, 0, 0), -1)
                cv2.putText(frame, f"{int(t // 60)}:{t % 60:04.1f}  {state}  {value:.2f}",
                            (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, 3)
                writer.write(frame)
                table.writerow([round(t, 2), round(value, 3), state])
        writer.release()
        print("saved", work / f"{stem}_marked.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "run"):
        p = sub.add_parser(name)
        p.add_argument("--work", default="yolo_work", help="folder for dataset, model and results")
        p.add_argument("--device", default=None, help="0 for first GPU, cpu for no GPU")
        if name == "train":
            p.add_argument("--video", nargs=2, action="append", required=True, metavar=("FILE", "NORMAL_UNTIL"))
            p.add_argument("--weights", default="yolo26s-cls.pt")
            p.add_argument("--imgsz", type=int, default=640)
            p.add_argument("--epochs", type=int, default=5)
            p.add_argument("--batch", type=int, default=16)
            p.add_argument("--sample-fps", type=float, default=2.0)
            p.add_argument("--block", type=float, default=20.0, help="seconds per split block")
            p.add_argument("--transition", type=float, default=10.0, help="seconds skipped around the change")
        else:
            p.add_argument("--video", nargs="+", required=True)
            p.add_argument("--smooth", type=float, default=1.0, help="seconds")
    args = parser.parse_args()
    (train if args.command == "train" else run)(args)


if __name__ == "__main__":
    main()