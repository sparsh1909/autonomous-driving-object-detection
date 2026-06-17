import os
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

os.makedirs('plots', exist_ok=True)

# Load YOLOv8
model = YOLO('yolov8n.pt')

# Autonomous driving relevant classes from COCO
AD_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
    5: 'bus', 7: 'truck', 9: 'traffic light', 11: 'stop sign',
    12: 'parking meter', 13: 'bench'
}

CLASS_COLORS = {
    'person': '#FF6B6B', 'car': '#00D2BE', 'bus': '#FFD700',
    'truck': '#FF8C00', 'traffic light': '#00FF7F', 'motorcycle': '#DA70D6',
    'bicycle': '#87CEEB', 'stop sign': '#FF4500', 'parking meter': '#DDA0DD',
    'bench': '#F0E68C'
}

BG = '#1a1a2e'

def run_detection(image_path, conf_threshold=0.3):
    results = model(image_path, conf=conf_threshold, verbose=False)
    result = results[0]
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        if cls_id in AD_CLASSES:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                'class': AD_CLASSES[cls_id],
                'confidence': conf,
                'bbox': (x1, y1, x2, y2)
            })
    return img_rgb, detections

# Use local images
image_files = ['bus.jpg', 'cars.jpg']
image_files = [f for f in image_files if os.path.exists(f)]

print(f"Running detection on {len(image_files)} images...")

fig, axes = plt.subplots(1, len(image_files), figsize=(16, 8))
fig.patch.set_facecolor(BG)

if len(image_files) == 1:
    axes = [axes]

all_detections = []

for idx, img_file in enumerate(image_files):
    img_rgb, detections = run_detection(img_file)
    all_detections.extend(detections)

    ax = axes[idx]
    ax.imshow(img_rgb)
    ax.set_facecolor(BG)
    ax.axis('off')
    ax.set_title(f'{img_file} - {len(detections)} objects detected',
                 color='white', fontsize=11, fontweight='bold')

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        color = CLASS_COLORS.get(det['class'], '#FFFFFF')
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                  linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1-5, f"{det['class']} {det['confidence']:.2f}",
                color=color, fontsize=8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

    print(f"\n{img_file} detections:")
    for det in detections:
        print(f"  {det['class']}: {det['confidence']:.3f}")

plt.tight_layout()
plt.savefig('plots/detections.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\nDetection plot saved!")
plt.show()

# Stats plot
if all_detections:
    class_counts = Counter(d['class'] for d in all_detections)
    avg_conf = {cls: np.mean([d['confidence'] for d in all_detections if d['class'] == cls])
                for cls in class_counts}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(BG)

    ax1.set_facecolor(BG)
    colors = [CLASS_COLORS.get(c, '#FFFFFF') for c in class_counts.keys()]
    bars = ax1.bar(class_counts.keys(), class_counts.values(), color=colors)
    ax1.set_title('Objects Detected by Class', color='white', fontsize=12, fontweight='bold')
    ax1.tick_params(colors='white', labelsize=9)
    ax1.spines[['top','right','left','bottom']].set_visible(False)
    ax1.grid(axis='y', alpha=0.2, color='white')
    plt.setp(ax1.get_xticklabels(), rotation=30, ha='right')
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 str(int(bar.get_height())), ha='center', color='white', fontsize=10)

    ax2.set_facecolor(BG)
    colors2 = [CLASS_COLORS.get(c, '#FFFFFF') for c in avg_conf.keys()]
    bars2 = ax2.bar(avg_conf.keys(), avg_conf.values(), color=colors2)
    ax2.set_title('Average Confidence by Class', color='white', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.tick_params(colors='white', labelsize=9)
    ax2.spines[['top','right','left','bottom']].set_visible(False)
    ax2.grid(axis='y', alpha=0.2, color='white')
    plt.setp(ax2.get_xticklabels(), rotation=30, ha='right')
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{bar.get_height():.2f}', ha='center', color='white', fontsize=10)

    plt.tight_layout()
    plt.savefig('plots/detection_stats.png', dpi=150, bbox_inches='tight', facecolor=BG)
    print("Stats plot saved!")

plt.show()
print("\nAll done!")