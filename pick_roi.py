import cv2
import json
import numpy as np

CONFIG = "camera_configs/camera_01.json"
with open(CONFIG) as f:
    config = json.load(f)

cap = cv2.VideoCapture(config["video_source"])
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Cannot read video. Check video_source in the config.")

h, w = frame.shape[:2]
frame = cv2.resize(frame, (960, int(h * 960 / w)))  # same as test_yolo.py
points = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
        if len(points) > 1:
            cv2.line(frame, tuple(points[-2]), (x, y), (255, 0, 0), 2)
        cv2.imshow("ROI", frame)

print("Click the corners of the road area in order around it, then press Q.")
cv2.imshow("ROI", frame)
cv2.setMouseCallback("ROI", click)
while cv2.waitKey(1) & 0xFF != ord("q"):
    pass
cv2.destroyAllWindows()

if len(points) < 3:
    raise SystemExit("Need at least 3 points")

config["road_roi"] = points
config["resolution"] = {"width": w, "height": h}
config["calibration"]["configured"] = False  # old points no longer apply
with open(CONFIG, "w") as f:
    json.dump(config, f, indent=4)
print("Saved road_roi:", points)