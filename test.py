# from src.pipelines.extract import extract_swingseq
# import json

# out = extract_swingseq(
#     video_path="data/swing_videos/Swing - Cam.mp4",
#     out_seq_json="data/interim/cam_test_seq.json",
#     yolo_weights_path="data/yolov8_club/best.pt",
#     yolo_device="0",
#     include_pose=True,
#     include_club=True,
#     segment=False,
#     do_phase_label=True,
#     do_postprocess=True,
# )
# print("Wrote:", out)

# j = json.load(open("data/interim/cam_test_seq.json", "r"))
# valid = sum(1 for x in j["club_kpts_px"] if x is not None)
# print(f"club detections in json: {valid}/{len(j['club_kpts_px'])} ({valid/len(j['club_kpts_px']):.1%})")
# print("phase field is None?:", j["phase"] is None)

#data/swing_videos/Swing - Cam.mp4
#data/swing_videos/Compilation - Xander.mp4

# from src.pipelines.extract import extract_swingseq
# from src.detect.swing_segments import SegmentConfig

# outs = extract_swingseq(
#     video_path="data/swing_videos/Swing - Cam.mp4",
#     out_seq_json="data/interim/cam_seq.json",
#     yolo_weights_path="data/yolov8_club/best.pt",
#     yolo_device="cuda:0",
#     include_pose=True,
#     include_club=True,
#     segment=True,
#     segment_cfg=SegmentConfig(),
#     segment_fallback_full=True,
#     do_phase_label=True,
#     do_postprocess=True,
# )

# print("Outputs:")
# for p in outs:
#     print(" ", p)



import json
from pathlib import Path
import cv2

def split_video_by_frame_windows(video_path: str, windows, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for i, (s, e) in enumerate(windows, start=1):
        s = int(s); e = int(e)
        if e <= s:
            continue

        out_path = out_dir / f"swing_{i:02d}_frames_{s}_{e}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        f = s
        while f < e:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            f += 1

        writer.release()
        print("Wrote:", out_path)

    cap.release()

def main():
    video_path = "data/swing_videos/Swing - Cam.mp4"
    full_seq_json = "data/interim/cam_full_seq.json"  # <-- change if needed
    out_dir = "data/interim/swing_clips_cam"

    j = json.load(open(full_seq_json, "r", encoding="utf-8"))

    # Expect segmentation metadata stored in extra.segmentation (based on your code)
    extra = j.get("extra", {}) or {}
    seg = extra.get("segmentation", {}) or {}

    # We don't know exact key names in seg_meta; try common ones:
    windows = None
    for key in ["windows", "wins", "frame_windows", "swing_windows"]:
        if key in seg:
            windows = seg[key]
            break

    if windows is None:
        raise RuntimeError(
            f"Could not find windows in {full_seq_json}. "
            f"Available segmentation keys: {list(seg.keys())}"
        )

    print("Found windows:", windows)

    # normalize [{'start':..,'end':..}, ...] -> [(start,end), ...]
    if windows and isinstance(windows[0], dict):
        windows = [(w["start"], w["end"]) for w in windows]

    split_video_by_frame_windows(video_path, windows, out_dir)

if __name__ == "__main__":
    main()

#python -m scripts.train_from_videos --videos_dir data\swing_videos --yolo_weights data\yolov8_club\best.pt --min_dur 0.6 --max_dur 2.5