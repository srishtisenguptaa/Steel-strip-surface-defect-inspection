# yolo_shear.py: Code and Output Guide

## 1. What it does
It trains a YOLO classifier to tell **normal** running from **breakdown**, then marks videos with the result. It labels the whole frame and does not locate the damage.

```
train: video -> frames -> labels -> dataset -> YOLO training -> alarm limit -> report
run:   video -> frame -> probability -> smoothing -> marked video + CSV
```

## 2. Commands
Run from the `Fault Detection type 3` folder.

```powershell
pip install ultralytics

python yolo_detect.py train --video "..\C28_Besaeumschere_BS_org.mp4" 4:50 --video "..\C29_Besaeumschere_AS.mp4" 4:50

python yolo_detect.py run --video "..\C28_Besaeumschere_BS_org.mp4" "..\C29_Besaeumschere_AS.mp4"
```

Without an NVIDIA GPU, add `--device cpu --weights yolo26n-cls.pt --imgsz 320` to the train command.
for video : python yolo_detect.py run --video "..\C28_Besaeumschere_BS_org.mp4" "..\C29_Besaeumschere_AS.mp4" --device cpu
## 3. Functions
| Function | What it does |
|---|---|
| `seconds()` | Turns `4:50` into 290 seconds|
| `square()` | Pads the frame to a square and resizes it, so the sides are not cropped |
| `read()` | Returns video frames one by one with timestamps |
| `prepare()` | Builds the labelled dataset |
| `probability()` | Returns the chance that a frame is breakdown, 0 to 1 |
| `train()` | Trains, sets the alarm limit and writes the report |
| `run()` | Marks a video |
| `main()` | Reads the command line |

## 4. Training steps
1. Take 2 frames per second.
2. Label frames before the given time `normal`, the rest `breakdown`.
3. Skip 10 seconds on each side of that time.
4. Split by 20-second blocks: of every 5, 3 train, 1 validation, 1 test.
5. Fine-tune a pretrained YOLO classifier. No flips or erasing, little cropping.
6. Stop early if validation does not improve for 10 rounds.
7. Set the alarm limit above 99.5% of normal validation scores, kept between 0.5 and 0.99.
8. Measure false alarms and breakdown found on the test blocks.

## 5. Running steps
1. Score every frame.
2. Take the median of the last 1 second.
3. Above the limit is `BREAKDOWN`, otherwise `NORMAL`.
4. Write the marked video and CSV.

## 6. Output
Everything is saved in `yolo_work`.

| File or folder | Contents |
|---|---|
| `dataset/` | Extracted frames in `train`, `val`, `test` |
| `runs/cls/` | YOLO training logs, curves and weights |
| `model.pt` | The trained model |
| `model.json` | Alarm limit, image size and test report |
| `<video name>_marked.mp4` | The video with the result drawn on it |
| `<video name>_scores.csv` | Result for every frame |

### 6.1 Marked video
- Border **green** with `NORMAL`, or **red** with `BREAKDOWN`.
- Bottom-left text: time, state and probability, for example `5:12.4  BREAKDOWN  0.97`.
- No boxes or highlighted areas.
- Saved as MPEG-4. Open it in VLC.

### 6.2 CSV (example values)
```
time_s,breakdown_probability,state
12.0,0.03,NORMAL
312.4,0.97,BREAKDOWN
```

### 6.3 Report (example layout, not your results)
```json
{
  "limit": 0.5,
  "imgsz": 640,
  "test_false_alarm_percent": 1.2,
  "test_breakdown_found_percent": 94.0,
  "per_video": {
    "C28_Besaeumschere_BS_org.mp4": {"false_alarm_percent": 1.0, "breakdown_found_percent": 93.0},
    "C29_Besaeumschere_AS.mp4": {"false_alarm_percent": 1.4, "breakdown_found_percent": 95.0}
  }
}
```
- **False alarm percent:** normal test frames wrongly called breakdown. Lower is better.
- **Breakdown found percent:** breakdown test frames caught. Higher is better.
- `null` means that video had no test frames of that kind.

## 7. What to expect
`NORMAL` for most of 0:00 to 4:50 and `BREAKDOWN` after it, with possible mistakes near the change. This is an expectation: the full videos have not been tested by me.

Much of the marked video was also used for training, so it will look better than the model really is. Judge it by the test report, and better still by footage from another day.

## 8. Limits
- One breakdown per camera is very little to learn from.
- The model may learn details specific to this recording.
- Flat moments after 4:50 are still labelled breakdown.
- Ultralytics YOLO is AGPL-3.0. Check the licence before company use.
- It must not replace machine safety interlocks.