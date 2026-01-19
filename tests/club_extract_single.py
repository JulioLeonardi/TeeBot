from pathlib import Path
from src.detect.club_yolo import extract_club_keypoints_from_video

video = "data/swing_videos/Swing - Cam.mp4"
weights = "data/yolov8_club/best.pt"

fps, w, h, club_kpts = extract_club_keypoints_from_video(
    video_path=video,
    yolo_weights_path=weights,
    conf=0.15,
    imgsz=960,
    device="cpu",
)

valid = sum(1 for x in club_kpts if x is not None)
print(f"FPS={fps}, size=({w},{h})")
print(f"club detections: {valid}/{len(club_kpts)} ({valid/len(club_kpts):.1%})")