import cv2
import json

# Load camera configuration
with open("camera_configs/camera_01.json", "r") as file:
    config = json.load(file)

# Open the configured video
cap = cv2.VideoCapture(config["video_source"])

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Read one frame
success, frame = cap.read()

if not success:
    print("Error: Cannot read video frame")
    cap.release()
    exit()

# Resize exactly like our detection pipeline
height, width = frame.shape[:2]
new_height = int(height * 960 / width)
frame = cv2.resize(frame, (960, new_height))

points = []

# Capture mouse clicks
def select_point(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"Point {len(points)}: ({x}, {y})")

        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        cv2.imshow("Select Reference Points", frame)

cv2.imshow("Select Reference Points", frame)
cv2.setMouseCallback("Select Reference Points", select_point)

print("Click four points in this order:")
print("1. Start of first dash")
print("2. End of first dash")
print("3. Start of second dash")
print("4. End of second dash")
print("Press Q when finished.")

while True:
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nSelected Reference Points:")
print(points)