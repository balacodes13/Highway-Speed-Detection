import csv
import json
import math
import os

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
WINDOW = 1.0  # seconds used for each speed reading

with open("camera_configs/camera_01.json") as f:
    config = json.load(f)

calib = config["calibration"]
if not calib["configured"]:
    raise SystemExit("Run calibrate.py first")

H = cv2.getPerspectiveTransform(
    np.float32(calib["reference_points"]),
    np.float32(calib["real_world_points"]))
roi = np.array(config["road_roi"], dtype=np.int32)
limit = config["speed_limit"]

model = YOLO("yolo26n.pt")
cap = cv2.VideoCapture(config["video_source"])
if not cap.isOpened():
    raise SystemExit("Could not open video")
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise SystemExit("Could not read video FPS")

os.makedirs("violations", exist_ok=True)
history = {}    # id -> [(time, X, Y)] in metres
readings = {}   # id -> list of speeds
types = {}
captured = set()
frame_no = 0
writer = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_no += 1
    now = frame_no / fps
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (960, int(h * 960 / w)))

    result = model.track(frame, persist=True, tracker="my_tracker.yaml",
                         classes=list(CLASS_NAMES), device="cpu",
                         imgsz=960, conf=0.15, verbose=False)[0]
    violators = []

    for box in result.boxes:
        cls = int(box.cls.item())
        vid = None if box.id is None else int(box.id.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        foot = ((x1 + x2) // 2, y2)
        speed = None

        if vid is not None and cv2.pointPolygonTest(roi, foot, False) >= 0:
            X, Y = cv2.perspectiveTransform(np.float32([[foot]]), H)[0][0]
            track = history.setdefault(vid, [])
            track.append((now, float(X), float(Y)))
            # keep only the latest window of positions
            while len(track) > 2 and now - track[1][0] >= WINDOW:
                track.pop(0)
            t0, X0, Y0 = track[0]
            if now - t0 >= WINDOW * 0.95:
                speed = math.hypot(X - X0, Y - Y0) / (now - t0) * 3.6
                readings.setdefault(vid, []).append(speed)
                types[vid] = CLASS_NAMES[cls]

        over = speed is not None and speed > limit
        color = (0, 0, 255) if over else (0, 255, 0)
        label = CLASS_NAMES[cls]
        if vid is not None:
            label = f"ID {vid} {label}"
        if speed is not None:
            label += f" {speed:.0f} km/h"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 8, 20)), 0, 0.5, color, 2)

        # require several readings so one jittery box doesn't trigger it
        if over and vid not in captured and len(readings[vid]) >= 5 \
                and np.median(readings[vid]) > limit:
            violators.append(vid)

    cv2.polylines(frame, [roi], True, (255, 0, 0), 2)
    for vid in violators:
        cv2.imwrite(f"violations/vehicle_{vid}.jpg", frame)
        captured.add(vid)

    if writer is None:
        writer = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
    writer.write(frame)
    cv2.imshow("Highway Speed Estimation", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()

with open("speed_report.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["vehicle_id", "type", "speed_kmh", "overspeeding"])
    for vid, values in readings.items():
        median = float(np.median(values))
        out.writerow([vid, types[vid], round(median, 1), median > limit])

print(f"Saved speed_report.csv with {len(readings)} vehicles")