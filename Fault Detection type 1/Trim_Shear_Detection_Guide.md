# Trim Shear Curl and Damage Detection

## 1. Goal
The steel strip can curl and tear at the trimmer. `detect.py` watches the strip edges in the camera video and warns when they stop looking like normal running.

It is a **first prototype**. It reports "damage" and does not yet tell a curl from a tear.

## 2. Cameras
| Name | Side | Video |
|---|---|---|
| C28 | BS | `C28_Besaeumschere_BS_org.mp4` |
| C29 | AS | `C29_Besaeumschere_AS.mp4` |

## 3. Process flow
```
Video -> Read reference seconds -> Learn "normal" edges
      -> For every frame: pre-process -> compare -> score each zone
      -> Smooth -> Decide status -> Save video and CSV
```

## 4. Step by step

### 4.1 Zones (set by hand)
- Each camera has a `near` and a `far` zone, one along each strip edge.
- A zone is a list of corner points in a 1280x960 frame.
- Only pixels inside a zone are scored.

### 4.2 Pre-processing (every frame)
1. **Grayscale:** removes colour.
2. **Gaussian blur, 5x5:** reduces noise.
3. **Sobel gradient:** measures how sharply brightness changes. Flat strip is low. Folds, creases and curled edges are high.

### 4.3 Learning "normal"
1. Read the reference seconds, which must show good, flat strip.
2. Keep the strongest edge seen at each pixel.
3. Widen those edges (9x9 dilation) to allow for small vibration.
4. Add a margin of 40 (`EDGE_MARGIN`). The result is the limit for each pixel.

### 4.4 Detection
- A pixel is **flagged** if its edge is stronger than its limit.
- **Score** = percentage of flagged pixels in a zone.
- The score is the **median of the last 18 frames** (about 1 second).

### 4.5 Decision
The worst zone sets the status.

| Score | Status | Colour |
|---|---|---|
| 2 or below | NORMAL | Green |
| Above 2 | WATCH | Orange |
| Above 6 | DAMAGE ALARM | Red |

### 4.6 Output
- `C28_detection.mp4` or `C29_detection.mp4`: video with zones, highlights, scores and status.
- `C28_scores.csv` or `C29_scores.csv`: time, score per zone and status for every frame.
- Running the same camera name again **overwrites** these files.

## 5. How to run
From the `Fault Detection` folder:

```powershell
pip install opencv-python numpy
python detect.py C28 "..\C28_Besaeumschere_BS_org.mp4" 0 4
python detect.py C29 "..\C29_Besaeumschere_AS.mp4" START END
```

- The first word (`C28` or `C29`) selects the zones and the output names. It must match the video.
- Replace `START` and `END` with the start and end seconds of a flat stretch in the C29 video.

## 6. Results on the trimmed clips
| Camera | Result | Weakness |
|---|---|---|
| C28 | Watch at 9.7 s, Alarm at 11.0 s | A curl seems visible from about 6 s, so the warning is late |
| C29 | Alarm first at 42 s | Mostly Normal before 40 s although the edge is wavy. The clip had no clean reference |

These results do not apply to the full 10-minute videos, which have not been tested by me.

## 7. Limits
- No trained AI model.
- No camera stabilisation, contrast enhancement or glare masking.
- Zones are wrong if a camera moves.
- Lighting changes can cause false alarms.
- Thresholds are not validated. It must not replace machine safety interlocks.

## 8. Next steps
1. Collect 2-5 minutes of good running from each camera.
2. Note when curl and tear start in each clip.
3. Track the strip edge position to catch curl earlier.
4. Hold the alarm until an operator resets it.
5. Try an anomaly model such as EfficientAD on the same zones.
