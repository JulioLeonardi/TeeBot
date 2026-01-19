from src.pipelines.extract import extract_swingseq
import json

out = extract_swingseq(
    video_path="data/swing_videos/Swing - Cam.mp4",
    out_seq_json="data/interim/cam_test_seq.json",
    yolo_weights_path="data/yolov8_club/best.pt",
    yolo_device="cpu",
    include_pose=True,
    include_club=True,
    segment=False,
    do_phase_label=True,
    do_postprocess=True,
)
print("Wrote:", out)

j = json.load(open("data/interim/cam_test_seq.json", "r"))
valid = sum(1 for x in j["club_kpts_px"] if x is not None)
print(f"club detections in json: {valid}/{len(j['club_kpts_px'])} ({valid/len(j['club_kpts_px']):.1%})")
print("phase field is None?:", j["phase"] is None)
