# TeeBot

## Setup

Python 3.12:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
```

`requirements-legacy.txt` adds Ultralytics (AGPL-3.0), needed only for the legacy YOLO models and training runs. The web app doesn't use it.

## Tests

```bash
python -m pytest tests --ignore=tests/keypoint_sanity.py
```

The ignored file is a manual script that needs local YOLO weights.

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).

That covers the code only. Trained model weights, training data and video clips are not in the repository and are not covered by it; they keep their own terms:

- Club keypoint data: [Golf Club Keypoints](https://universe.roboflow.com/annotateathon/golf-club-keypoints) on Roboflow Universe, CC BY 4.0.
- Pose model: [MediaPipe Pose Landmarker](https://github.com/google-ai-edge/mediapipe), Apache-2.0.
- Club box detector: torchvision Faster R-CNN (BSD-3-Clause code), fine-tuned from torchvision's COCO weights.
- Club keypointer: fine-tuned from [ConvNeXtV2-Atto](https://huggingface.co/timm/convnextv2_atto.fcmae_ft_in1k) weights, CC BY-NC 4.0 (non-commercial).

The two-stage club model follows CADDIE (Jung et al., CVPR 2026 Workshops); see [docs/REFERENCES.md](docs/REFERENCES.md).
