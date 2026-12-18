import cv2
import json

CONFIG = "camera_configs/camera_01.json"
with open(CONFIG) as f:
    config = json.load(f)

cap = cv2.VideoCapture(config["video_source"])
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Cannot read video")

h, w = frame.shape[:2]
frame = cv2.resize(frame, (960, int(h * 960 / w)))  # same as test_yolo.py
points = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(frame, str(len(points)), (x + 6, y), 0, 0.7, (0, 255, 0), 2)
        cv2.imshow("Calibrate", frame)

print("Click a rectangle on the road, using two lane lines:")
print("1. far-left  2. far-right  3. near-right  4. near-left")
print("Then press Q.")
cv2.imshow("Calibrate", frame)
cv2.setMouseCallback("Calibrate", click)
while cv2.waitKey(1) & 0xFF != ord("q"):
    pass
cv2.destroyAllWindows()

if len(points) != 4:
    raise SystemExit("Need exactly 4 points")

width = float(input("Width in metres (one lane is about 3.5): "))
length = float(input("Length along the road in metres: "))

config["calibration"].update({
    "configured": True,
    "reference_points": points,
    "real_world_points": [[0, 0], [width, 0], [width, length], [0, length]],
})
with open(CONFIG, "w") as f:
    json.dump(config, f, indent=4)
print("Calibration saved")