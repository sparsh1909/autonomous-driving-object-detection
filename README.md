# Autonomous Driving Object Detection + Tracking
### YOLOv8 + DeepSORT Multi-Object Tracking on Real Dashcam Footage

A computer vision project that applies YOLOv8 object detection and DeepSORT tracking to real dashcam video footage. Each vehicle and pedestrian gets a persistent ID and movement trail across frames - replicating what real autonomous driving perception systems do.

---

## What This Project Does

- Runs YOLOv8 inference on every frame of a dashcam video
- Filters detections to autonomous driving relevant classes only
- Assigns persistent track IDs to each object using DeepSORT
- Draws color coded bounding boxes, labels, and movement trails
- Generates detection analytics across 300 frames
- Outputs a fully annotated tracking video

---

## Results on Real Dashcam Video

### Tracking Analytics
![Analytics](plots/tracking_analytics.png)

**300 frames processed (~10 seconds of dashcam footage)**

| Class | Total Detections | Unique Objects Tracked |
|-------|-----------------|----------------------|
| Car | 1,480 | 17 unique vehicles |
| Truck | 365 | 8 unique vehicles |
| Bus | 50 | 4 unique vehicles |
| Person | 85 | 3 unique pedestrians |

The "Objects Per Frame" chart shows 10-12 simultaneous detections in busy road sections, dropping to 5 as the scene clears. DeepSORT maintained consistent IDs across occlusions and camera movement.

### Detection Output (Static Images)
![Detections](plots/detections.png)

---

## How YOLOv8 + DeepSORT Works Together

**Step 1 - Detection (YOLOv8)**
Each frame is passed through YOLOv8 which outputs bounding boxes, class labels, and confidence scores in a single forward pass (~75ms on CPU).

**Step 2 - Filtering**
Detections are filtered to autonomous driving relevant classes: car, truck, bus, person, motorcycle, bicycle, traffic light, stop sign.

**Step 3 - Tracking (DeepSORT)**
DeepSORT uses two signals to maintain object identity across frames:
- Kalman filter predicts where each object will be in the next frame
- Appearance features match detections to existing tracks even through occlusion

**Step 4 - Trail Rendering**
Each track maintains a history of center positions. The last 20 positions are drawn as a fading trail showing object movement direction and speed.

---

## Detected Object Classes

| Class | Color | Relevance |
|-------|-------|-----------|
| Person | Red | Pedestrian detection - critical for safety |
| Car | Teal | Vehicle detection and tracking |
| Bus | Yellow | Large vehicle awareness |
| Truck | Orange | Heavy vehicle detection |
| Traffic Light | Green | Signal recognition |
| Stop Sign | Red-Orange | Road sign detection |
| Motorcycle | Purple | Two-wheeler detection |
| Bicycle | Light Blue | Cyclist detection |

---

## Tech Stack

- **Python 3.14**
- **Ultralytics YOLOv8** - Real-time object detection
- **DeepSORT** - Multi-object tracking with Kalman filter + appearance matching
- **OpenCV** - Video I/O, frame processing, annotation rendering
- **Matplotlib** - Analytics visualization
- **PyTorch** - Deep learning backend

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/sparsh1909/autonomous-driving-object-detection.git
cd autonomous-driving-object-detection
```

**2. Install dependencies**
```bash
pip install ultralytics opencv-python matplotlib deep-sort-realtime
```

**3. Add your dashcam video**
Place a driving video as `driving.mp4` in the project root.

**4. Run object detection on images**
```bash
python3 detect.py
```

**5. Run multi-object tracking on video**
```bash
python3 track.py
```

Output video saved to `results/tracked_output.mp4`. Analytics plots saved to `plots/`.

---

## Key Observations

**Cars dominate the scene** - 17 unique vehicles tracked vs 3 pedestrians, consistent with highway driving footage.

**Tracking stability** - DeepSORT maintained consistent IDs across 300 frames despite camera movement and partial occlusions. Max age of 30 frames allows re-identification after brief disappearances.

**Detection density** - Peak of 12 simultaneous objects in frame during busy road sections, dropping to 5 in clearer sections. Matches expected traffic density patterns.

**Inference speed** - YOLOv8n processes each frame in ~75ms on CPU (Apple M-series), achieving near real-time performance without GPU.

---

## Next Steps

- Fine-tune on KITTI or BDD100K for higher automotive accuracy
- Add distance estimation from bounding box size and camera calibration
- Implement collision risk scoring based on object proximity and velocity
- Deploy as real-time webcam or dashcam stream processor
- Experiment with YOLOv8m for higher accuracy at cost of speed

---

## Author

**Sparsh Harwani**
[LinkedIn](https://linkedin.com/in/sparsh-harwani-313873213) | [GitHub](https://github.com/sparsh1909)

*AI and Data Science graduate targeting roles in automotive AI and computer vision.*