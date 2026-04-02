import cv2
import numpy as np
import time
import os
import csv
import threading
import requests
import onnxruntime as ort
from datetime import datetime
from collections import deque

# ===============================
# TELEGRAM SETTINGS
# ===============================
TELEGRAM_ENABLED = True
TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"

# ===============================
# FILE/FOLDER SETUP
# ===============================
os.makedirs("screenshots", exist_ok=True)
os.makedirs("logs", exist_ok=True)

log_file = f"logs/jetson_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
csv_file = open(log_file, "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
    "Timestamp", "People", "Mask", "NoMask",
    "ZoneBreach", "Entry", "Exit", "CrowdLevel", "Loitering"
])

# ===============================
# TELEGRAM FUNCTION
# ===============================
last_telegram_time = 0
TELEGRAM_COOLDOWN = 20

def send_telegram_alert(message, image_path=None):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        requests.post(url, data={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message
        }, timeout=5)

        if image_path and os.path.exists(image_path):
            url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
            with open(image_path, "rb") as photo:
                requests.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": message},
                    files={"photo": photo},
                    timeout=10
                )
    except Exception as e:
        print("Telegram error:", e)

# ===============================
# LOAD MODELS
# ===============================
print("Loading YOLOv5 ONNX...")
yolo_session = ort.InferenceSession("yolov5s.onnx")
yolo_input_name = yolo_session.get_inputs()[0].name

print("Loading Mask Classifier ONNX...")
mask_session = ort.InferenceSession("mask_classifier.onnx")
mask_input_name = mask_session.get_inputs()[0].name

print("Models loaded successfully!")

# ===============================
# PREPROCESS FUNCTIONS
# ===============================
def preprocess_yolo(frame, size=416):
    img = cv2.resize(frame, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_mask(head):
    img = cv2.resize(head, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)

# ===============================
# DETECTION FUNCTIONS
# ===============================
def detect_people(frame, h, w):
    inp = preprocess_yolo(frame, 416)
    outputs = yolo_session.run(None, {yolo_input_name: inp})
    pred = outputs[0][0]

    detections = []

    for det in pred:
        obj_conf = float(det[4])
        if obj_conf < 0.30:
            continue

        class_scores = det[5:]
        class_id = int(np.argmax(class_scores))
        class_conf = float(class_scores[class_id])
        conf = obj_conf * class_conf

        if class_id != 0 or conf < 0.30:
            continue

        cx, cy, bw, bh = det[:4]

        x1 = int((cx - bw / 2) * w / 416)
        y1 = int((cy - bh / 2) * h / 416)
        x2 = int((cx + bw / 2) * w / 416)
        y2 = int((cy + bh / 2) * h / 416)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        if x2 > x1 and y2 > y1:
            detections.append([x1, y1, x2, y2, conf])

    return detections

def classify_mask(head_img):
    try:
        inp = preprocess_mask(head_img)
        out = mask_session.run(None, {mask_input_name: inp})
        class_id = int(np.argmax(out[0][0]))
        return class_id
    except:
        return -1

# ===============================
# CAMERA SETUP
# ===============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    cap = cv2.VideoCapture(
        "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=640, height=480, "
        "framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink",
        cv2.CAP_GSTREAMER
    )

if not cap.isOpened():
    print("ERROR: Could not open camera")
    csv_file.close()
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

ret, frame = cap.read()
if not ret:
    print("ERROR: Could not read frame")
    csv_file.close()
    exit()

h, w = frame.shape[:2]

# ===============================
# RESTRICTED ZONE
# ===============================
ZONE = np.array([
    [w // 2, h // 3],
    [w - 50, h // 3],
    [w - 50, h - 50],
    [w // 2, h - 50]
], np.int32)

LINE_Y = h // 2

# ===============================
# LIGHT TRACKING
# ===============================
tracks = {}
next_id = 0
first_seen = {}
prev_y_map = {}
LOITER_TIME = 15

def assign_id(cx, cy, threshold=80):
    global next_id
    best_id = None
    best_dist = threshold

    for pid, center in tracks.items():
        px, py = center
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_id = pid

    if best_id is None:
        best_id = next_id
        next_id += 1

    tracks[best_id] = (cx, cy)
    return best_id

# ===============================
# RUNTIME STATE
# ===============================
entry_count = 0
exit_count = 0
last_log_time = 0
last_screenshot_time = 0
SCREENSHOT_COOLDOWN = 5

PROCESS_EVERY = 2
frame_count = 0
cached_detections = []

fps_history = deque(maxlen=30)
for _ in range(30):
    fps_history.append(0)

print("=" * 50)
print("JETSON NANO OPTIMIZED SURVEILLANCE RUNNING")
print("Press Q to quit")
print("=" * 50)

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    frame_count += 1

    if frame_count % PROCESS_EVERY == 0:
        cached_detections = detect_people(frame, h, w)

    detections = cached_detections

    people_count = len(detections)
    mask_count = 0
    no_mask_count = 0
    zone_breach = False
    loitering = False
    intruders = 0

    # Crowd level
    if people_count == 0:
        crowd_level = "EMPTY"
        crowd_color = (180, 180, 180)
    elif people_count <= 2:
        crowd_level = "LOW"
        crowd_color = (0, 255, 0)
    elif people_count <= 4:
        crowd_level = "MEDIUM"
        crowd_color = (0, 165, 255)
    else:
        crowd_level = "HIGH"
        crowd_color = (0, 0, 255)

    current_ids = set()

    for det in detections:
        x1, y1, x2, y2, conf = det
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        pid = assign_id(cx, cy)
        current_ids.add(pid)

        if pid not in first_seen:
            first_seen[pid] = time.time()

        dwell = time.time() - first_seen[pid]
        if dwell > LOITER_TIME:
            loitering = True

        # Entry/Exit counting
        if pid in prev_y_map:
            prev_y = prev_y_map[pid]
            if prev_y < LINE_Y and cy >= LINE_Y:
                entry_count += 1
            elif prev_y > LINE_Y and cy <= LINE_Y:
                exit_count += 1
        prev_y_map[pid] = cy

        # Zone check
        in_zone = cv2.pointPolygonTest(ZONE, (float(cx), float(cy)), False) >= 0
        if in_zone:
            zone_breach = True
            intruders += 1

        # Mask classification
        head_y2 = min(y1 + (y2 - y1) // 3, h)
        label = "Unknown"
        color = (255, 255, 0)

        if head_y2 > y1 and x2 > x1:
            head = frame[y1:head_y2, x1:x2]
            if head.size > 0:
                cls = classify_mask(head)
                if cls == 0:
                    label = "With Mask"
                    color = (0, 255, 0)
                    mask_count += 1
                elif cls == 1:
                    label = "No Mask"
                    color = (0, 0, 255)
                    no_mask_count += 1

        if in_zone:
            color = (0, 0, 255)
            label = f"INTRUDER #{pid}"
        elif dwell > LOITER_TIME:
            color = (0, 165, 255)
            label = f"LOITER #{pid}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.circle(frame, (cx, cy), 4, color, -1)

    # Clean disappeared IDs
    to_delete = []
    for pid in list(tracks.keys()):
        if pid not in current_ids:
            to_delete.append(pid)

    for pid in to_delete:
        tracks.pop(pid, None)
        prev_y_map.pop(pid, None)
        # keep first_seen for dwell history if needed

    # Draw restricted zone
    overlay = frame.copy()
    fill_color = (0, 0, 150) if zone_breach else (0, 120, 120)
    cv2.fillPoly(overlay, [ZONE], fill_color)
    frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)

    zone_color = (0, 0, 255) if zone_breach else (0, 255, 255)
    cv2.polylines(frame, [ZONE], True, zone_color, 2)
    cv2.putText(frame, "RESTRICTED ZONE",
                (ZONE[0][0], ZONE[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone_color, 2)

    # Draw count line
    cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (255, 0, 255), 2)
    cv2.putText(frame, "COUNT LINE", (w // 2 - 50, LINE_Y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    # FPS
    fps = 1.0 / max((time.time() - start), 1e-6)
    fps_history.append(fps)

    # Dashboard
    cv2.rectangle(frame, (0, 0), (300, 200), (0, 0, 0), -1)
    cv2.putText(frame, "JETSON NANO SURVEILLANCE", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    cv2.putText(frame, f"People: {people_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(frame, f"Mask: {mask_count}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(frame, f"No Mask: {no_mask_count}", (150, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(frame, f"Entry: {entry_count}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.putText(frame, f"Exit: {exit_count}", (150, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
    cv2.putText(frame, f"Crowd: {crowd_level}", (10, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, crowd_color, 1)

    if zone_breach:
        cv2.putText(frame, f"ALERT! Intruders: {intruders}", (10, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    elif loitering:
        cv2.putText(frame, "LOITERING DETECTED", (10, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
    else:
        cv2.putText(frame, "Status: Normal", (10, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Auto screenshot + Telegram
    now = time.time()
    if zone_breach and (now - last_screenshot_time > SCREENSHOT_COOLDOWN):
        img_name = f"screenshots/breach_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(img_name, frame)
        last_screenshot_time = now

        if TELEGRAM_ENABLED and (now - last_telegram_time > TELEGRAM_COOLDOWN):
            msg = (
                f"🚨 ZONE BREACH DETECTED\n"
                f"People: {people_count}\n"
                f"Intruders: {intruders}\n"
                f"Mask: {mask_count}\n"
                f"No Mask: {no_mask_count}\n"
                f"Crowd: {crowd_level}"
            )
            threading.Thread(
                target=send_telegram_alert,
                args=(msg, img_name),
                daemon=True
            ).start()
            last_telegram_time = now

    # Logging every 1 second
    if now - last_log_time >= 1:
        csv_writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            people_count,
            mask_count,
            no_mask_count,
            zone_breach,
            entry_count,
            exit_count,
            crowd_level,
            loitering
        ])
        csv_file.flush()
        last_log_time = now

    cv2.imshow("Jetson Nano Optimized Surveillance", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
csv_file.close()

print("Run completed.")
print("Log saved at:", log_file)