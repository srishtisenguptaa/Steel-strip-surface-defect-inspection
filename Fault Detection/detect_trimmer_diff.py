from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent  # Project root folder
VIDEO_PATH = BASE_DIR / "C28_Besaeumschere_BS_org.mp4"
OUT_PATH = Path(__file__).resolve().parent / "preview_0450_contour.mp4"

START_SEC = 4 * 60 + 50   # 04:50 -> 290 s
END_SEC = 5 * 60 + 20     # 05:20 -> 320 s

DIFF_THRESHOLD = 28       # Minimum brightness change (0-255)
MIN_AREA_PX = 400         # Ignore tiny noise contours
PERSIST_FRAMES = 4        # Consecutive frames before drawing green outline

# Normalized polygon (x, y in 0..1) around the lower trimmer edge; tune to your camera
EDGE_ZONE_NORM = [
    (0.22, 0.72),
    (0.68, 0.56),
    (0.75, 0.72),
    (0.35, 0.92),
]


def build_edge_mask(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    poly_pts = np.array(
        [[int(x * width), int(y * height)] for x, y in EDGE_ZONE_NORM],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_pts], 255)  # White inside zone, black outside
    return mask, poly_pts


def describe_contour(contour: np.ndarray, width: int) -> str:
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    side = "left" if (x + w / 2) < width * 0.5 else "right"
    shape = "long edge ripple" if w > h * 1.6 else "local tear/curl"
    return f"{shape} ({side}, area={int(area)})"


def main() -> None:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Formula: frame = seconds x fps
    start_frame = int(START_SEC * fps)
    end_frame = int(END_SEC * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    zone_mask, poly_pts = build_edge_mask(height, width)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    writer = cv2.VideoWriter(
        str(OUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    prev_blur = None
    streak = 0
    frame_idx = start_frame

    while frame_idx <= end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        defect_contours = []
        if prev_blur is not None:
            diff = cv2.absdiff(blur, prev_blur)
            _, motion = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
            motion = cv2.bitwise_and(motion, zone_mask)  # Keep only trimmer edge zone
            closed = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel, iterations=2)

            contours, _ = cv2.findContours(
                closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            defect_contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA_PX]

        streak = streak + 1 if defect_contours else 0

        # Faint guide polygon so you can see where the detector looks
        cv2.polylines(
            frame, [poly_pts], isClosed=True, color=(180, 180, 180), thickness=1
        )

        if streak >= PERSIST_FRAMES:
            cv2.drawContours(frame, defect_contours, -1, (0, 255, 0), 2)
            largest = max(defect_contours, key=cv2.contourArea)
            brief = describe_contour(largest, width)
            cv2.putText(
                frame,
                f"DEFECT: {brief} (streak={streak})",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

        t_sec = frame_idx / fps
        cv2.putText(
            frame,
            f"t={t_sec:.1f}s f={frame_idx}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        writer.write(frame)
        prev_blur = blur
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Saved {OUT_PATH} (frames {start_frame}..{end_frame} at {fps:.2f} fps)")


if __name__ == "__main__":
    main()