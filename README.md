# Autonomous Driving Object Detection
### Real-Time Object Detection Using YOLOv8

A computer vision project that applies YOLOv8 deep learning to detect and classify objects relevant to autonomous driving - pedestrians, vehicles, traffic signs, and more. Built with Ultralytics YOLOv8 pretrained on the COCO dataset.

---

## What This Project Does

Autonomous vehicles need to identify and locate objects in their environment in real time. This project demonstrates that pipeline:

- Loads a pretrained YOLOv8 model (trained on 80 COCO classes)
- Filters detections to only autonomous driving relevant classes
- Draws color coded bounding boxes with confidence scores
- Analyzes detection statistics across multiple images
- Runs inference in under 100ms per image on CPU

---

## Detected Object Classes

The model filters COCO detections to focus on autonomous driving relevant objects:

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

## Results

### Detection Output
![Detections](plots/detections.png)

Bus image: 1 bus detected at 0.87 confidence, 3 pedestrians at 0.83-0.87 confidence.
Cars image: car detected at 0.63 confidence on a highway scene.

### Detection Statistics
![Stats](plots/detection_stats.png)

Bus and person detections show high confidence (0.85-0.87), demonstrating strong model performance on common road objects.

---

## Model Details

- **Architecture:** YOLOv8n (nano variant - optimized for speed)
- **Pretrained on:** COCO dataset (80 classes, 118k training images)
- **Inference speed:** ~75ms per image on CPU (Apple M-series)
- **Confidence threshold:** 0.30 (filters low confidence detections)
- **Framework:** Ultralytics YOLOv8

YOLOv8 uses a single-stage detection approach - it predicts bounding boxes and class probabilities in one forward pass, making it fast enough for real-time applications.

---

## Why YOLOv8 for Autonomous Driving

Traditional computer vision approaches required separate pipelines for object detection, classification, and localization. YOLO (You Only Look Once) unified this into a single neural network pass.

YOLOv8 specifically offers:
- State-of-the-art accuracy on COCO benchmarks
- Real-time inference suitable for edge deployment
- Anchor-free detection head for improved small object detection
- Easy fine-tuning on custom datasets (e.g., KITTI or BDD100K for automotive)

For production autonomous driving systems, this pretrained model would be fine-tuned on automotive-specific datasets like KITTI, nuScenes, or Waymo Open Dataset.

---

## Tech Stack

- **Python 3.14**
- **Ultralytics YOLOv8** - Object detection model
- **OpenCV** - Image loading and preprocessing
- **Matplotlib** - Visualization and bounding box rendering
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
pip install ultralytics opencv-python matplotlib
```

**3. Add images to detect**

Place any driving scene images in the project root folder as `.jpg` files.

**4. Run detection**
```bash
python3 detect.py
```

Plots are saved to the `/plots` folder automatically. YOLOv8 weights download automatically on first run.

**5. Run on your own image**
```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
results = model('your_image.jpg', conf=0.3)
results[0].show()
```

---

## Next Steps

- Fine-tune on KITTI or BDD100K automotive dataset for higher accuracy on road scenes
- Add video inference for real-time detection on dashcam footage
- Implement object tracking across frames using YOLOv8 + DeepSORT
- Deploy as a Streamlit app for live webcam detection
- Experiment with YOLOv8m or YOLOv8l for higher accuracy at the cost of speed

---

## Author

**Sparsh Harwani**
[LinkedIn](https://linkedin.com/in/sparsh-harwani-313873213) | [GitHub](https://github.com/sparsh1909)

*AI and Data Science graduate targeting roles in automotive AI and computer vision.*