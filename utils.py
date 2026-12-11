import cv2
import random
import numpy as np

# -------------------------------
# CLASS COLOR MANAGEMENT
# -------------------------------
CLASS_COLORS = {}

def get_class_color(label):
    if label not in CLASS_COLORS:
        CLASS_COLORS[label] = (
            random.randint(50, 255),
            random.randint(50, 255),
            random.randint(50, 255)
        )
    return CLASS_COLORS[label]

# -------------------------------
# DRAW BOXES ON FRAME
# -------------------------------
def draw_boxes(frame, results, save_ids=False):
    
    detected_objects = {}

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            label = r.names[cls]

            color = get_class_color(label)

            # Draw rectangle and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            if save_ids:
                detected_objects[label] = detected_objects.get(label, 0) + 1

    return detected_objects

# -------------------------------
# RESIZE FRAME
# -------------------------------
def resize_frame(frame, width=None, height=None):
    if width is None and height is None:
        return frame

    h, w = frame.shape[:2]

    if width is not None:
        scale = width / w
        new_w = width
        new_h = int(h * scale)
    elif height is not None:
        scale = height / h
        new_h = height
        new_w = int(w * scale)

    resized = cv2.resize(frame, (new_w, new_h))
    return resized
