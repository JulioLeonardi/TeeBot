from ultralytics import YOLO
import cv2

WEIGHTS = r"data\yolov8_club\best.pt"  # <-- use the exact path you're passing
VIDEO   = r"data\swing_videos\Swing - Cam.mp4"

model = YOLO(WEIGHTS)
print("Loaded weights OK. names =", model.names)

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)  # try a mid-swing frame
ok, frame = cap.read()
cap.release()
assert ok, "Could not read frame"

res = model.predict(frame, conf=0.05, iou=0.5, imgsz=640, verbose=False)[0]

print("boxes:", 0 if res.boxes is None else len(res.boxes))
print("box cls:", None if res.boxes is None else res.boxes.cls[:10])
print("box conf:", None if res.boxes is None else res.boxes.conf[:10])
print("keypoints obj:", res.keypoints)

if res.keypoints is not None:
    # Most common:
    print("kpts.xy shape:", res.keypoints.xy.shape)   # (N, K, 2)
    print("kpts.xyn shape:", res.keypoints.xyn.shape) # normalized version
