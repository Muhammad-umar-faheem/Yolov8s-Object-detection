import cv2
from ultralytics import YOLO
from utils import draw_boxes, resize_frame
from data_logger import DataLogger
from sort import Sort

# =========================
# IMAGE DETECTION
# =========================
def detect_image(path):
    model = YOLO("yolov8s.pt")
    img = cv2.imread(path)

    if img is None:
        print("❌ Could not load image")
        return

    img = resize_frame(img, width=500)

    results = model(img, conf=0.4)

    detected_objects = draw_boxes(img, results, save_ids=True)

    # Save detected objects for images
    logger = DataLogger("image")
    logger.save(detected_objects)

    cv2.imshow("Image Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# =========================
# VIDEO DETECTION 
# =========================
def detect_video(path):
    model = YOLO("yolov8s.pt")
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("❌ Could not open video")
        return

    tracker = Sort()

    # Stores only ONE entry per object ID 
    seen_ids = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, width=960)
        results = model(frame, conf=0.4)

        detections = []
        labels = []

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = r.names[cls]

                detections.append([x1, y1, x2, y2, conf])
                labels.append(label)

        if len(detections) > 0:
            tracks = tracker.update(detections)

            for i, trk in enumerate(tracks):
                x1, y1, x2, y2, track_id = map(int, trk)
                label = labels[i] if i < len(labels) else "object"

                # Keep track of IDs internally to avoid duplicates 
                if track_id not in seen_ids:
                    seen_ids[track_id] = label

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} ID:{track_id}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

        cv2.imshow("Video Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# =========================
# REAL-TIME CAMERA
# =========================
def detect_camera():
    model = YOLO("yolov8s.pt")
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, width=960)
        results = model(frame, conf=0.4)

        # DRAW ONLY — NO LOGGING
        draw_boxes(frame, results, save_ids=False)

        cv2.imshow("Real-Time Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
