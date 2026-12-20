
from ultralytics import YOLO
import cv2
import time

# =====================================
# 1. LOAD AI MODEL
# =====================================

model = YOLO("yolov8n.pt")

# =====================================
# 2. OPEN TRAFFIC VIDEO
# =====================================

video = cv2.VideoCapture(
    r"G:\AI_Vehicle_Detection\traffic.mp4"
)

if not video.isOpened():
    print("ERROR: Traffic video not found!")
    exit()

# =====================================
# 3. VEHICLE CLASSES
# =====================================

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

vehicle_ids = {
    "Car": set(),
    "Motorcycle": set(),
    "Bus": set(),
    "Truck": set()
}

# =====================================
# 4. PERFORMANCE SETTINGS
# =====================================

CONFIDENCE = 0.20
IMAGE_SIZE = 640
FRAME_SKIP = 1

frame_number = 0
start_time = time.time()

print("AI VEHICLE DETECTION STARTED")

# =====================================
# 5. VIDEO PROCESSING
# =====================================

while True:

    ret, frame = video.read()

    if not ret:
        break

    frame_number += 1

    # Skip selected frames if required
    if frame_number % (FRAME_SKIP + 1) != 0:
        continue

    # Resize frame for faster processing
    height, width = frame.shape[:2]

    # YOLO vehicle detection and tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[2, 3, 5, 7],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    output = results[0].plot()

    boxes = results[0].boxes

    # =================================
    # 6. UNIQUE VEHICLE COUNTING
    # =================================

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()

        for track_id, class_id in zip(track_ids, class_ids):

            vehicle_name = vehicle_classes.get(class_id)

            if vehicle_name:
                vehicle_ids[vehicle_name].add(track_id)

    # =================================
    # 7. LIVE VEHICLE REPORT
    # =================================

    y = 35

    for name, ids in vehicle_ids.items():

        cv2.putText(
            output,
            f"{name}: {len(ids)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        y += 32

    total = sum(len(ids) for ids in vehicle_ids.values())

    # Processing FPS
    elapsed = time.time() - start_time
    fps = frame_number / elapsed if elapsed > 0 else 0

    cv2.putText(
        output,
        f"Total Unique Vehicles: {total}",
        (20, y + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Processing FPS: {fps:.1f}",
        (20, y + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    # =================================
    # 8. DISPLAY VIDEO
    # =================================

    cv2.imshow(
        "AI Vehicle Detection System",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# 9. FINAL REPORT
# =====================================

video.release()
cv2.destroyAllWindows()

print("\n========== FINAL VEHICLE REPORT ==========")

for name, ids in vehicle_ids.items():
    print(f"{name}: {len(ids)}")

total = sum(len(ids) for ids in vehicle_ids.values())

print("------------------------------------------")
print("TOTAL UNIQUE VEHICLES:", total)
print("VIDEO FRAMES READ:", frame_number)
print("PROCESSING TIME:", round(time.time() - start_time, 2), "seconds")
print("DETECTION COMPLETED!")
