import torch
import torch.nn as nn
import cv2
import numpy as np
import time
import csv
import os
import winsound
import threading
import requests
import json
import sqlite3
from datetime import datetime
from torchvision import models, transforms
from collections import deque
from http.server import HTTPServer, SimpleHTTPRequestHandler

def main():
    # ====================================
    #        TELEGRAM SETUP
    # ====================================
    # PASTE YOUR BOT TOKEN AND CHAT ID HERE
    TELEGRAM_ENABLED = True  # Set True after adding your token
    TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
    TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"
    last_telegram_time = 0
    TELEGRAM_COOLDOWN = 30  # seconds between alerts

    def send_telegram_alert(message, image_path=None):
        """Send alert message and photo to Telegram"""
        try:
            # Send text
            url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
            data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
            requests.post(url, data=data, timeout=5)

            # Send photo if available
            if image_path and os.path.exists(image_path):
                url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
                with open(image_path, 'rb') as photo:
                    files = {"photo": photo}
                    data = {"chat_id": TELEGRAM_CHAT_ID,
                            "caption": message}
                    requests.post(url, files=files, data=data, timeout=10)

            print(f"Telegram alert sent: {message}")
        except Exception as e:
            print(f"Telegram error: {e}")

    # ====================================
    #        DATABASE SETUP
    # ====================================
    db = sqlite3.connect("surveillance.db")
    cursor = db.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event_type TEXT,
            people_count INTEGER,
            mask_count INTEGER,
            no_mask_count INTEGER,
            zone_breach INTEGER,
            social_violations INTEGER,
            screenshot_path TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            total_people INTEGER,
            total_breaches INTEGER,
            total_no_mask INTEGER,
            total_violations INTEGER,
            avg_fps REAL
        )
    """)
    db.commit()

    # ====================================
    #        FOLDERS
    # ====================================
    os.makedirs("screenshots", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("recordings", exist_ok=True)
    os.makedirs("web", exist_ok=True)

    # ====================================
    #        CSV LOG
    # ====================================
    log_file = f"logs/log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_file = open(log_file, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        'Timestamp', 'People', 'Mask', 'NoMask',
        'Breach', 'Intruders', 'SD_Violations',
        'Crowd_Level', 'Loitering'
    ])

    # ====================================
    #        ALARM
    # ====================================
    last_alarm_time = 0
    ALARM_COOLDOWN = 3

    def play_alarm_zone():
        try:
            winsound.Beep(1000, 300)
            winsound.Beep(1500, 300)
            winsound.Beep(1000, 300)
        except:
            pass

    def play_alarm_loiter():
        try:
            winsound.Beep(800, 200)
            winsound.Beep(800, 200)
            winsound.Beep(800, 200)
        except:
            pass

    def play_alarm_social():
        try:
            winsound.Beep(600, 400)
            winsound.Beep(600, 400)
        except:
            pass

    # ====================================
    #        LOAD MODELS
    # ====================================
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")

    print("Loading YOLOv5...")
    detector = torch.hub.load('ultralytics/yolov5', 'yolov5s')
    detector.classes = [0]
    detector.conf = 0.3
    print("YOLOv5 loaded!")

    print("Loading Mask Classifier...")
    classifier = models.mobilenet_v2(pretrained=False)
    classifier.classifier[1] = nn.Linear(1280, 2)
    classifier.load_state_dict(torch.load('mask_classifier.pth'))
    classifier.eval()
    classifier = classifier.to(DEVICE)
    print("Mask Classifier loaded!")

    CLASS_NAMES = ['With Mask', 'No Mask']
    CLASS_COLORS = [(0, 255, 0), (0, 0, 255)]

    mask_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # ====================================
    #        CAMERA
    # ====================================
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam!")
        return

    ret, frame = cap.read()
    h, w = frame.shape[:2]

    # ====================================
    #    FEATURE 18: MULTIPLE ZONES
    # ====================================
    ZONES = [
        {
            "name": "ZONE A",
            "points": np.array([
                [w//2, h//3], [w-50, h//3],
                [w-50, h-50], [w//2, h-50]
            ], np.int32),
            "color_safe": (0, 255, 255),
            "color_alert": (0, 0, 255)
        },
        {
            "name": "ZONE B",
            "points": np.array([
                [10, h//2], [w//4, h//2],
                [w//4, h-50], [10, h-50]
            ], np.int32),
            "color_safe": (255, 255, 0),
            "color_alert": (0, 0, 255)
        }
    ]

    # ====================================
    #    FEATURE 15: ENTRY/EXIT COUNTER
    # ====================================
    LINE_Y = h // 2  # Horizontal counting line
    entry_count = 0
    exit_count = 0
    prev_centers = {}

    # ====================================
    #    FEATURE 16: CROWD DENSITY
    # ====================================
    CROWD_LOW = 2
    CROWD_MEDIUM = 4
    crowd_level = "EMPTY"

    # ====================================
    #        TRACKING
    # ====================================
    person_tracks = {}
    next_person_id = 0
    track_colors = {}
    MAX_TRACK_LENGTH = 50

    heatmap = np.zeros((h, w), dtype=np.float32)
    show_heatmap = False
    privacy_mode = False

    SOCIAL_DISTANCE_PIXELS = 150
    person_first_seen = {}
    person_dwell_time = {}
    LOITER_THRESHOLD = 15  # seconds

    recording = False
    video_writer = None
    record_start_time = 0

    def get_random_color():
        return (np.random.randint(50, 255),
                np.random.randint(50, 255),
                np.random.randint(50, 255))

    def find_closest_track(cx, cy, threshold=80):
        nonlocal next_person_id
        min_dist = float('inf')
        best_id = None

        for pid, positions in person_tracks.items():
            if len(positions) > 0:
                last_x, last_y = positions[-1]
                dist = np.sqrt((cx - last_x)**2 + (cy - last_y)**2)
                if dist < min_dist and dist < threshold:
                    min_dist = dist
                    best_id = pid

        if best_id is None:
            best_id = next_person_id
            next_person_id += 1
            person_tracks[best_id] = deque(maxlen=MAX_TRACK_LENGTH)
            track_colors[best_id] = get_random_color()

        return best_id

    def start_recording(frame):
        nonlocal recording, video_writer, record_start_time
        if not recording:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"recordings/event_{timestamp}.avi"
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (w, h))
            recording = True
            record_start_time = time.time()

    def stop_recording():
        nonlocal recording, video_writer
        if recording and video_writer:
            video_writer.release()
            recording = False

    # Graph data
    graph_len = 100
    people_hist = deque(maxlen=graph_len)
    mask_hist = deque(maxlen=graph_len)
    nomask_hist = deque(maxlen=graph_len)
    fps_hist = deque(maxlen=graph_len)
    violation_hist = deque(maxlen=graph_len)
    for _ in range(graph_len):
        people_hist.append(0)
        mask_hist.append(0)
        nomask_hist.append(0)
        fps_hist.append(0)
        violation_hist.append(0)

    def draw_graph(frame, data, x, y, gw, gh, color, label, max_val=10):
        cv2.rectangle(frame, (x, y), (x+gw, y+gh), (30,30,30), -1)
        cv2.rectangle(frame, (x, y), (x+gw, y+gh), (80,80,80), 1)
        current = data[-1] if len(data) > 0 else 0
        cv2.putText(frame, f"{label}:{int(current)}", (x+3, y+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        if len(data) > 1 and max_val > 0:
            pts = []
            for i, val in enumerate(data):
                px = x + int(i * gw / len(data))
                py = y + gh - int((val / max_val) * (gh - 15))
                py = max(y+15, min(y+gh-2, py))
                pts.append((px, py))
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i-1], pts[i], color, 1)

    last_log_time = 0
    last_screenshot_time = 0
    screenshot_count = 0
    total_events = 0

    print(f"\nFrame: {w}x{h}")
    print("=" * 60)
    print("  SMART SURVEILLANCE - FINAL OUTSTANDING EDITION")
    print("=" * 60)
    print("18 FEATURES ACTIVE:")
    print("  [1]  Person Detection        [10] CSV Logging")
    print("  [2]  Mask Classification      [11] Auto Screenshots")
    print("  [3]  Restricted Zones (x2)    [12] Sound Alarms")
    print("  [4]  Social Distance          [13] Live Graphs")
    print("  [5]  Heatmap                  [14] Telegram Alerts")
    print("  [6]  Person Tracking          [15] Entry/Exit Counter")
    print("  [7]  Dwell Time               [16] Crowd Density")
    print("  [8]  Auto Recording           [17] Loitering Alert")
    print("  [9]  Privacy Mode             [18] Database Storage")
    print("=" * 60)
    print("CONTROLS: H=Heatmap P=Privacy R=Record S=Screenshot")
    print("          C=Clear Q=Quit")
    print("=" * 60)

    # ====================================
    #         MAIN LOOP
    # ====================================
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start = time.time()

        results = detector(frame)
        detections = results.xyxy[0].cpu().numpy()

        person_count = len(detections)
        zone_alerts = {z["name"]: False for z in ZONES}
        total_intruders = 0
        mask_count = 0
        no_mask_count = 0
        current_centers = []
        social_violations = 0
        loitering_alert = False
        loitering_persons = []
        seen_ids = set()

        # ====================================
        #    FEATURE 16: CROWD DENSITY
        # ====================================
        if person_count == 0:
            crowd_level = "EMPTY"
            crowd_color = (200, 200, 200)
        elif person_count <= CROWD_LOW:
            crowd_level = "LOW"
            crowd_color = (0, 255, 0)
        elif person_count <= CROWD_MEDIUM:
            crowd_level = "MEDIUM"
            crowd_color = (0, 165, 255)
        else:
            crowd_level = "HIGH"
            crowd_color = (0, 0, 255)

        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            current_centers.append((cx, cy, x1, y1, x2, y2))

            # Tracking
            pid = find_closest_track(cx, cy)
            person_tracks[pid].append((cx, cy))
            seen_ids.add(pid)

            # Dwell time
            ct = time.time()
            if pid not in person_first_seen:
                person_first_seen[pid] = ct
            person_dwell_time[pid] = ct - person_first_seen[pid]

            # ====================================
            #    FEATURE 17: LOITERING
            # ====================================
            dwell = person_dwell_time.get(pid, 0)
            if dwell > LOITER_THRESHOLD:
                loitering_alert = True
                loitering_persons.append(pid)

            # Heatmap
            cv2.circle(heatmap, (cx, cy), 30, 1, -1)

            # ====================================
            #    FEATURE 15: ENTRY/EXIT
            # ====================================
            if pid in prev_centers:
                prev_y = prev_centers[pid][1]
                if prev_y < LINE_Y and cy >= LINE_Y:
                    entry_count += 1
                elif prev_y > LINE_Y and cy <= LINE_Y:
                    exit_count += 1

            # ====================================
            #    FEATURE 18: MULTI ZONE CHECK
            # ====================================
            in_any_zone = False
            for zone in ZONES:
                inside = cv2.pointPolygonTest(
                    zone["points"], (float(cx), float(cy)), False) >= 0
                if inside:
                    zone_alerts[zone["name"]] = True
                    in_any_zone = True
                    total_intruders += 1

            # Mask classification
            head_y1 = max(0, y1)
            head_y2 = min(y1 + (y2-y1)//3, h)
            mask_label = "Unknown"
            mask_color = (255, 255, 0)
            class_id = -1

            if (head_y2 - head_y1) > 10 and (x2 - x1) > 10:
                try:
                    head = frame[head_y1:head_y2, max(0,x1):min(x2,w)]
                    img = mask_transform(head).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        pred = classifier(img)
                        class_id = pred.argmax(1).item()
                    mask_label = CLASS_NAMES[class_id]
                    mask_color = CLASS_COLORS[class_id]
                    if class_id == 0:
                        mask_count += 1
                    else:
                        no_mask_count += 1
                except:
                    pass

            # Privacy mode
            if privacy_mode:
                face = frame[max(0,y1):head_y2, max(0,x1):min(x2,w)]
                if face.size > 0:
                    blurred = cv2.GaussianBlur(face, (51,51), 30)
                    frame[max(0,y1):head_y2, max(0,x1):min(x2,w)] = blurred

            # Draw person
            if in_any_zone:
                box_color = (0, 0, 255)
                label = f"#{pid} INTRUDER"
                thick = 3
            elif pid in loitering_persons:
                box_color = (0, 165, 255)
                label = f"#{pid} LOITERING {dwell:.0f}s"
                thick = 3
            else:
                box_color = mask_color
                label = f"#{pid} {mask_label}"
                thick = 2

            cv2.rectangle(frame, (x1,y1), (x2,y2), box_color, thick)
            cv2.putText(frame, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 2)

            # Dwell time display
            if dwell > 3:
                dwell_c = (0,0,255) if dwell > LOITER_THRESHOLD else (0,165,255)
                cv2.putText(frame, f"{dwell:.0f}s", (x1, y2+15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, dwell_c, 1)

            # Trail
            if pid in person_tracks and len(person_tracks[pid]) > 1:
                trail = list(person_tracks[pid])
                tc = track_colors.get(pid, (0,255,0))
                for i in range(1, len(trail)):
                    cv2.line(frame, trail[i-1], trail[i], tc, 1)

            cv2.circle(frame, (cx, cy), 4, box_color, -1)

        # Update prev_centers for entry/exit
        prev_centers.clear()
        for det in detections:
            x1,y1,x2,y2,conf,cls = det
            cx,cy = int((x1+x2)/2), int((y1+y2)/2)
            pid = find_closest_track(cx, cy)
            prev_centers[pid] = (cx, cy)

        # Clean old tracks
        old_ids = set(person_tracks.keys()) - seen_ids
        for oid in old_ids:
            if oid in person_tracks:
                person_tracks[oid].clear()
            if oid in person_first_seen:
                del person_first_seen[oid]
            if oid in person_dwell_time:
                del person_dwell_time[oid]

        # Social distance
        for i in range(len(current_centers)):
            for j in range(i+1, len(current_centers)):
                c1 = current_centers[i]
                c2 = current_centers[j]
                dist = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
                if dist < SOCIAL_DISTANCE_PIXELS:
                    social_violations += 1
                    cv2.line(frame, (c1[0],c1[1]), (c2[0],c2[1]), (0,0,255), 2)
                    mx, my = (c1[0]+c2[0])//2, (c1[1]+c2[1])//2
                    cv2.putText(frame, "TOO CLOSE!", (mx-40, my-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 2)

        # Heatmap overlay
        if show_heatmap:
            hn = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
            hc = cv2.applyColorMap(hn.astype(np.uint8), cv2.COLORMAP_JET)
            frame = cv2.addWeighted(frame, 0.6, hc, 0.4, 0)

        # ====================================
        #    FEATURE 15: DRAW COUNTING LINE
        # ====================================
        cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (255, 0, 255), 2)
        cv2.putText(frame, "COUNTING LINE", (w//2 - 60, LINE_Y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        # Draw all zones
        for zone in ZONES:
            alert = zone_alerts[zone["name"]]
            overlay = frame.copy()
            fill_color = (0,0,150) if alert else (0,100,100)
            cv2.fillPoly(overlay, [zone["points"]], fill_color)
            frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
            zc = zone["color_alert"] if alert else zone["color_safe"]
            cv2.polylines(frame, [zone["points"]], True, zc, 2)
            cv2.putText(frame, zone["name"],
                        (zone["points"][0][0]+5, zone["points"][0][1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, zc, 2)

        # FPS
        fps = 1 / (time.time() - start)
        people_hist.append(person_count)
        mask_hist.append(mask_count)
        nomask_hist.append(no_mask_count)
        fps_hist.append(fps)
        violation_hist.append(social_violations)

        # ====================================
        #        DASHBOARD
        # ====================================
        any_zone_alert = any(zone_alerts.values())

        cv2.rectangle(frame, (0, 0), (320, 310), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (320, 310), (50, 50, 50), 1)

        y_pos = 20
        cv2.putText(frame, "SMART SURVEILLANCE v2.0", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.line(frame, (10, y_pos+8), (310, y_pos+8), (100,100,100), 1)

        y_pos += 25
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
        cv2.putText(frame, f"Crowd: {crowd_level}", (150, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, crowd_color, 1)

        y_pos += 25
        cv2.putText(frame, f"People: {person_count}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

        y_pos += 25
        cv2.putText(frame, f"Mask: {mask_count}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        cv2.putText(frame, f"No Mask: {no_mask_count}", (160, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        y_pos += 25
        cv2.putText(frame, f"Enter: {entry_count}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        cv2.putText(frame, f"Exit: {exit_count}", (160, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)

        y_pos += 25
        cv2.putText(frame, f"Inside: {entry_count - exit_count}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

        y_pos += 25
        if social_violations > 0:
            cv2.putText(frame, f"SD Violations: {social_violations}", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        else:
            cv2.putText(frame, "Social Dist: OK", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        y_pos += 25
        if any_zone_alert:
            if int(time.time()*3) % 2 == 0:
                cv2.putText(frame, f"ZONE BREACH! ({total_intruders})", (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        else:
            cv2.putText(frame, "Zones: Safe", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        y_pos += 25
        if loitering_alert:
            cv2.putText(frame, f"LOITERING: {len(loitering_persons)} person(s)",
                        (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)
        else:
            cv2.putText(frame, "Loitering: None", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        y_pos += 22
        modes = []
        if privacy_mode: modes.append("PRIVACY")
        if show_heatmap: modes.append("HEATMAP")
        if recording: modes.append(f"REC {time.time()-record_start_time:.0f}s")
        if modes:
            cv2.putText(frame, " | ".join(modes), (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,0,255), 1)

        y_pos += 18
        cv2.putText(frame, f"Events: {total_events} | SS: {screenshot_count}",
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180,180,180), 1)

        # Graphs
        gx, gy, gw, gh = 0, h-230, 170, 40
        draw_graph(frame, list(people_hist), gx, gy, gw, gh,
                   (0,255,0), "People", 10)
        draw_graph(frame, list(mask_hist), gx, gy+44, gw, gh,
                   (0,200,0), "Mask", 10)
        draw_graph(frame, list(nomask_hist), gx, gy+88, gw, gh,
                   (0,0,255), "NoMask", 10)
        draw_graph(frame, list(violation_hist), gx, gy+132, gw, gh,
                   (0,165,255), "SDViol", 5)
        draw_graph(frame, list(fps_hist), gx, gy+176, gw, gh,
                   (255,255,0), "FPS", 100)

        # Controls help
        hx = w - 150
        cv2.rectangle(frame, (hx, 0), (w, 100), (0,0,0), -1)
        cv2.putText(frame, "H=Heat P=Priv", (hx+5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180,180,180), 1)
        cv2.putText(frame, "R=Rec  S=Snap", (hx+5, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180,180,180), 1)
        cv2.putText(frame, "C=Clear Q=Quit", (hx+5, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180,180,180), 1)

        if recording:
            cv2.circle(frame, (w-20, 85), 8, (0,0,255), -1)

        # ====================================
        #        AUTO ACTIONS
        # ====================================
        ct = time.time()

        # CSV Log
        if ct - last_log_time >= 1:
            ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            csv_writer.writerow([
                ts, person_count, mask_count, no_mask_count,
                any_zone_alert, total_intruders, social_violations,
                crowd_level, loitering_alert
            ])
            csv_file.flush()
            last_log_time = ct

        # Auto screenshot + telegram on zone breach
        if any_zone_alert and (ct - last_screenshot_time >= 5):
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            fn = f"screenshots/breach_{ts}.jpg"
            cv2.imwrite(fn, frame)
            screenshot_count += 1
            total_events += 1
            last_screenshot_time = ct

            # Save to database
            cursor.execute(
                "INSERT INTO events (timestamp, event_type, people_count, "
                "mask_count, no_mask_count, zone_breach, social_violations, "
                "screenshot_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, "ZONE_BREACH", person_count, mask_count,
                 no_mask_count, 1, social_violations, fn))
            db.commit()

            # Telegram alert
            if TELEGRAM_ENABLED and (ct - last_telegram_time >= TELEGRAM_COOLDOWN):
                msg = (f"🚨 ZONE BREACH!\n"
                       f"People: {person_count}\n"
                       f"Intruders: {total_intruders}\n"
                       f"Mask: {mask_count} | No Mask: {no_mask_count}\n"
                       f"Time: {datetime.now().strftime('%H:%M:%S')}")
                t = threading.Thread(target=send_telegram_alert, args=(msg, fn))
                t.daemon = True
                t.start()
                last_telegram_time = ct

        # Loitering telegram alert
        if loitering_alert and TELEGRAM_ENABLED and (ct - last_telegram_time >= TELEGRAM_COOLDOWN):
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            fn = f"screenshots/loiter_{ts}.jpg"
            cv2.imwrite(fn, frame)
            msg = f"⚠️ LOITERING DETECTED!\n{len(loitering_persons)} person(s) staying too long"
            t = threading.Thread(target=send_telegram_alert, args=(msg, fn))
            t.daemon = True
            t.start()
            last_telegram_time = ct

        # Auto record
        if (any_zone_alert or loitering_alert) and not recording:
            start_recording(frame)
        elif not any_zone_alert and not loitering_alert and recording:
            if ct - record_start_time > 5:
                stop_recording()

        if recording and video_writer:
            video_writer.write(frame)

        # Alarm
        if any_zone_alert and (ct - last_alarm_time >= ALARM_COOLDOWN):
            t = threading.Thread(target=play_alarm_zone)
            t.daemon = True
            t.start()
            last_alarm_time = ct
        elif loitering_alert and (ct - last_alarm_time >= ALARM_COOLDOWN):
            t = threading.Thread(target=play_alarm_loiter)
            t.daemon = True
            t.start()
            last_alarm_time = ct

        cv2.imshow("Smart Surveillance - Final Edition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('h'):
            show_heatmap = not show_heatmap
        elif key == ord('p'):
            privacy_mode = not privacy_mode
        elif key == ord('r'):
            if recording: stop_recording()
            else: start_recording(frame)
        elif key == ord('s'):
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            fn = f"screenshots/manual_{ts}.jpg"
            cv2.imwrite(fn, frame)
            screenshot_count += 1
        elif key == ord('c'):
            heatmap = np.zeros((h, w), dtype=np.float32)

    # Cleanup
    if recording: stop_recording()
    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()
    db.close()

    print("\n" + "=" * 60)
    print("SYSTEM STOPPED")
    print(f"  Events: {total_events}")
    print(f"  Screenshots: {screenshot_count}")
    print(f"  Entries: {entry_count} | Exits: {exit_count}")
    print(f"  Log: {log_file}")
    print(f"  Database: surveillance.db")
    print("=" * 60)


if __name__ == '__main__':
    main()