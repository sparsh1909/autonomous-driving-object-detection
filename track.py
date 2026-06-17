import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import Counter, defaultdict
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('plots', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Load YOLOv8
model = YOLO('yolov8n.pt')

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, n_init=3, max_iou_distance=0.7)

# Autonomous driving classes
AD_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
    5: 'bus', 7: 'truck', 9: 'traffic light', 11: 'stop sign'
}

CLASS_COLORS_BGR = {
    'person': (80, 107, 255), 'car': (190, 210, 0), 'bus': (0, 215, 255),
    'truck': (0, 140, 255), 'traffic light': (127, 255, 0),
    'motorcycle': (211, 112, 218), 'bicycle': (235, 206, 135),
    'stop sign': (0, 69, 255)
}

BG = '#1a1a2e'

cap = cv2.VideoCapture('driving.mp4')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames ({total_frames/fps:.1f}s)")

# Output video
out = cv2.VideoWriter('results/tracked_output.mp4',
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

# Analytics
frame_counts = []
all_class_detections = []
track_history = defaultdict(list)
unique_objects = defaultdict(set)

frame_num = 0
max_frames = min(300, total_frames)  # Process max 300 frames (~10s)

print(f"Processing {max_frames} frames...")

while frame_num < max_frames:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, conf=0.3, verbose=False)
    result = results[0]

    # Prepare detections for DeepSORT
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        if cls_id in AD_CLASSES:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append(([x1, y1, x2-x1, y2-y1], conf, AD_CLASSES[cls_id]))
            all_class_detections.append(AD_CLASSES[cls_id])

    # Update tracker
    tracks = tracker.update_tracks(detections, frame=frame)

    frame_object_count = 0

    # Draw tracked objects
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        cls_name = track.get_det_class()
        if cls_name is None:
            continue

        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)

        color = CLASS_COLORS_BGR.get(cls_name, (255, 255, 255))
        unique_objects[cls_name].add(track_id)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label with track ID
        label = f"{cls_name} #{track_id}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(frame, (x1, y1-20), (x1+label_size[0], y1), color, -1)
        cv2.putText(frame, label, (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # Track center history
        cx, cy = (x1+x2)//2, (y1+y2)//2
        track_history[track_id].append((cx, cy))

        # Draw trail
        if len(track_history[track_id]) > 2:
            pts = np.array(track_history[track_id][-20:], dtype=np.int32)
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                c = tuple(int(x * alpha) for x in color)
                cv2.line(frame, tuple(pts[i-1]), tuple(pts[i]), c, 2)

        frame_object_count += 1

    # Frame counter overlay
    cv2.putText(frame, f"Frame: {frame_num} | Objects: {frame_object_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    frame_counts.append(frame_object_count)
    out.write(frame)
    frame_num += 1

    if frame_num % 50 == 0:
        print(f"Processed {frame_num}/{max_frames} frames...")

cap.release()
out.release()
print(f"\nTracked video saved to results/tracked_output.mp4")

# ── ANALYTICS ──
print("\n--- Detection Analytics ---")
class_counts = Counter(all_class_detections)
print("Total detections by class:")
for cls, count in class_counts.most_common():
    print(f"  {cls}: {count} detections across {frame_num} frames")

print("\nUnique objects tracked:")
for cls, ids in unique_objects.items():
    print(f"  {cls}: {len(ids)} unique objects")

# ── PLOTS ──
BG = '#1a1a2e'

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor(BG)

CLASS_COLORS_HEX = {
    'person': '#FF6B6B', 'car': '#00D2BE', 'bus': '#FFD700',
    'truck': '#FF8C00', 'traffic light': '#00FF7F',
    'motorcycle': '#DA70D6', 'bicycle': '#87CEEB', 'stop sign': '#FF4500'
}

# Plot 1 - Objects per frame over time
ax1 = axes[0]
ax1.set_facecolor(BG)
ax1.plot(frame_counts, color='#00D2BE', linewidth=1.5, alpha=0.8)
ax1.fill_between(range(len(frame_counts)), frame_counts, alpha=0.2, color='#00D2BE')
ax1.set_title('Objects Detected Per Frame', color='white', fontsize=12, fontweight='bold')
ax1.set_xlabel('Frame', color='white')
ax1.set_ylabel('Object Count', color='white')
ax1.tick_params(colors='white')
ax1.spines[['top','right','left','bottom']].set_visible(False)
ax1.grid(alpha=0.15, color='white')

# Plot 2 - Total detections by class
ax2 = axes[1]
ax2.set_facecolor(BG)
classes = list(class_counts.keys())
counts = list(class_counts.values())
colors = [CLASS_COLORS_HEX.get(c, '#FFFFFF') for c in classes]
bars = ax2.bar(classes, counts, color=colors)
ax2.set_title('Total Detections by Class', color='white', fontsize=12, fontweight='bold')
ax2.tick_params(colors='white', labelsize=9)
ax2.spines[['top','right','left','bottom']].set_visible(False)
ax2.grid(axis='y', alpha=0.2, color='white')
plt.setp(ax2.get_xticklabels(), rotation=30, ha='right')
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(int(bar.get_height())), ha='center', color='white', fontsize=9)

# Plot 3 - Unique objects tracked
ax3 = axes[2]
ax3.set_facecolor(BG)
u_classes = list(unique_objects.keys())
u_counts = [len(unique_objects[c]) for c in u_classes]
u_colors = [CLASS_COLORS_HEX.get(c, '#FFFFFF') for c in u_classes]
bars3 = ax3.bar(u_classes, u_counts, color=u_colors)
ax3.set_title('Unique Objects Tracked\n(DeepSORT IDs)', color='white', fontsize=12, fontweight='bold')
ax3.tick_params(colors='white', labelsize=9)
ax3.spines[['top','right','left','bottom']].set_visible(False)
ax3.grid(axis='y', alpha=0.2, color='white')
plt.setp(ax3.get_xticklabels(), rotation=30, ha='right')
for bar in bars3:
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             str(int(bar.get_height())), ha='center', color='white', fontsize=9)

plt.tight_layout()
plt.savefig('plots/tracking_analytics.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\nAnalytics plot saved!")
plt.show()
print("\nAll done!")