import cv2
import time
from ultralytics import YOLO

# Load bigger YOLO model
model = YOLO("yolov8l.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Camera resolution
cap.set(3, 1280)
cap.set(4, 720)

# FPS
prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO detection + tracking
    results = model.track(
        frame,
        persist=True,
        conf=0.35,
        iou=0.5,
        verbose=False
    )

    # Total object count
    object_count = 0

    # Check detections
    if results[0].boxes is not None:

        boxes = results[0].boxes

        object_count = len(boxes)

        for box in boxes:

            # Bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence
            confidence = float(box.conf[0])

            # Class ID
            class_id = int(box.cls[0])

            # Class name
            class_name = model.names[class_id]

            # Tracking ID
            if box.id is not None:
                track_id = int(box.id[0])
            else:
                track_id = 0

            # Dynamic colors
            color = (
                (track_id * 70) % 255,
                (track_id * 130) % 255,
                (track_id * 200) % 255
            )

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            # Label
            label = f"{class_name} | ID:{track_id}"

            # Label background
            cv2.rectangle(
                frame,
                (x1, y1 - 35),
                (x1 + 260, y1),
                color,
                -1
            )

            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 10, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # Confidence text
            conf_text = f"{int(confidence * 100)}%"

            cv2.putText(
                frame,
                conf_text,
                (x1, y2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

    # FPS calculation
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    # FPS display
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Object count display
    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    # Project title
    cv2.putText(
        frame,
        "YOLOv8 Ultra Object Detection System",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # Display output
    cv2.imshow(
        "YOLOv8 Ultra Tracking",
        frame
    )

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release
cap.release()

cv2.destroyAllWindows()