# Computer Vision-Based Early Fault Detection at the Side Trimmer

## 1. Video Material

Two original recordings show the same production process from different camera perspectives. An example analysis is also available.

| # | File | Description |
|---|------|-------------|
| 1 | `C28_Besaeumschere_BS_org.mp4` | Original recording, Operating Side (OS) |
| 2 | `C29_Besaeumschere_AS.mp4` | Original recording, Drive Side (DS) |
| 3 | `C28_Besaeumschere_BS_MIT_FEHLER.mp4` | Example analysis |

## 2. Observed Production Fault

At approximately **04:30**, a production fault occurs. The strip is deformed and torn at the **side trimmer**. The operator does not notice the fault immediately, so the strip continues moving despite the damage.

## 3. Objective

Develop an **early fault detection system based on Computer Vision (CV)**. The aim is to identify visible signs of abnormal strip behavior, deformation, or an emerging strip tear as early as possible and enable a timely warning.

## 4. Analysis Tasks

- Examine both camera perspectives before, during, and after the fault (around 04:30).
- Identify the earliest visible indications of the fault.
- Evaluate which camera perspective is most suitable and whether combining both views improves detection.

**Open point:** The exact onset of the fault and reliable visual detection features still need to be determined from the recordings.

---

## 5. Suggested First Steps

1. **Review the footage backwards from 04:30** (about 04:00 to 04:30), frame by frame, in both videos. Note:
   - t0: first visible anomaly
   - t1: fault clearly visible
   - t2: operator reacts
   - The gap t0 to t2 is the possible lead time.
2. **Check what the example analysis (`MIT_FEHLER`) already shows.**
3. **Check that both videos are synchronized** (same time base or known offset).

## 6. What to Look for in the Image

- Strip edge: waviness, buckling, curling, lateral drift near the trimmer
- Trim scrap (cut-off edge ribbon): changed shape, bunching, tangling, piling up
- Strip movement: sudden speed or direction changes, flutter, leaving the normal path
- New elements: sparks, different reflections, debris

## 7. Approach (Simple to Advanced)

1. **Simple baseline, no AI**
   - Fix a region of interest (ROI) around the trimmer.
   - Track the strip edge and movement (frame differences, optical flow).
   - Alarm when movement or edge shape leaves its normal range.
2. **Learn "normal"**
   - We have one fault example but probably hours of normal footage.
   - Train an anomaly detector on normal footage only; it flags anything that looks different.
   - Candidates: PatchCore and Anomalib-type tools, autoencoders.
3. **Supervised model (later)**
   - Only once more fault and near-miss examples exist.

## 8. Camera Views

- Test each view alone, then combined.
- Which view shows the first sign earlier?
- Simple combination rules: "alarm if either view is suspicious" or "alarm only if both agree". This trades missed faults against false alarms.

## 9. Combine with Process Data

- Check whether trimmer drive current or torque, strip tension, strip speed, or strip position (e.g. from IBA) change before the visible fault.
- Video plus signals is likely more robust than video alone.

## 10. How to Judge Success

- **Lead time:** how many seconds before the operator reacts does the warning come?
- **False alarms:** how many per shift? Too many and operators will ignore the system.
- Require the anomaly to persist over several frames before alarming.

## 11. Open Questions and Risks

- Only one fault example: request more footage (other faults, near-misses, different strip widths, thicknesses, speeds, lighting).
- Steam, dirt, glare, and camera shake can mimic anomalies.
- Where does it run (edge PC or GPU), and what latency is acceptable?
- Alarm destination: HMI alarm, operator message, or automatic stop?

---

## 12. CV Introduction for the Team

### 12.1 Licensing (important for commercial use)

- **Ultralytics YOLO (v5/v8/11 and later):** very popular and easy, but licensed **AGPL-3.0**. Commercial use requires either open-sourcing our code or buying their enterprise license. Clarify with legal before using it in customer-facing products.
- **Permissive alternatives (free for commercial use, to be verified per repo and per pretrained weights):**

| Tool | License | Use |
|------|---------|-----|
| OpenCV | Apache 2.0 | Video I/O, filters, edges, optical flow |
| PyTorch / torchvision | BSD | Ready-made detection models (Faster R-CNN, RetinaNet) |
| YOLOX | Apache 2.0 | YOLO-style detector |
| RT-DETR / RF-DETR | Apache 2.0 (depends on model size) | Modern, fast detectors |
| MMDetection | Apache 2.0 | Large model zoo |
| Anomalib | Apache 2.0 | Anomaly detection, trained on normal images only |
| SAM 2 | Apache 2.0 | Segmentation, helpful for quick labeling |
| ONNX Runtime / OpenVINO | MIT / Apache 2.0 | Fast inference on normal PCs |

Licenses change and weights can have different terms than the code, so always check before committing.

### 12.2 Learning Path

1. **Python + OpenCV basics:** read video, show frames, draw an ROI, compute frame differences (about half a day).
2. **Classical methods:** edge detection, thresholding, optical flow.
3. **Object detection:** where is the object and what is it?
4. **Segmentation:** outline the exact shape (strip, scrap) instead of a box.
5. **Anomaly detection:** the model learns what normal looks like and flags deviations. Best fit for our fault case.

### 12.3 Which Tool for Which Problem

| Question | Tool type |
|----------|-----------|
| Is something moving or deforming oddly? | Optical flow, frame differences (OpenCV) |
| Where is the strip edge or scrap? | Segmentation or classical edge detection |
| Is a known object present, and where? | Object detector (YOLOX, RT-DETR) |
| Does this look unusual? (few or no fault examples) | Anomaly detection (Anomalib) |

For the side trimmer fault, an object detector is probably not the first choice, since there is no clear object to detect. Start with motion analysis and anomaly detection.

### 12.4 Practical Tips

- Data matters more than the model. Collect varied footage (strips, speeds, lighting, day and night).
- Free labeling tools: CVAT (MIT), Label Studio (Apache 2.0).
- A few hundred well-labeled images often beat thousands of sloppy ones.
- Always keep a test set the model never saw in training, ideally from a different day or coil.
- Training needs a GPU; running a trained model often works on a normal industrial PC.
- Use a virtual environment (venv or conda) and pin package versions.

### 12.5 First Hands-On Exercise

Take the trimmer video, set an ROI around the trimmer, and plot the amount of movement per frame over time with OpenCV. Does the curve change before 04:30? This takes about an hour and shows whether the fault is visible in the image at all.

---

## 13. Roadmap

1. Frame-by-frame review and timeline (t0, fault, operator reaction)
2. ROI plus simple motion and edge baseline
3. Compare camera views
4. Check process signals for earlier hints
5. Anomaly detector trained on normal footage
6. Request more footage and define the alarm logic
