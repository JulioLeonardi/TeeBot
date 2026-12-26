"""
Train Stage 1 of the two-stage club model: the torchvision Faster R-CNN club box detector
(src/models/club_box.py), fine-tuned from COCO on the label boxes of a split made by
make_club_split.py. Mined negatives (empty labels) train it to stay quiet on club-free frames.

  python scripts/train_club_detector.py --split_dir data/annotated_frames/club_split_v2_neg \
      --out data/outputs/club_detector/smoke --epochs 1 --device cpu --limit 16

Augmentation: horizontal flip, a random crop that keeps every labelled box (zoom 1-1.7x),
brightness/contrast/saturation jitter and motion blur. The checkpoint with the best valid AP50 is
saved as best.pth; history.json records every epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_club_heatmap import motion_blur  # noqa: E402
from src.models.club_box import ARCH, build_model, to_tensor  # noqa: E402


def load_images(split_dir: Path, split: str) -> list:
    """One record per image: path and label boxes (x0, y0, x1, y1) in pixels (none for negatives)."""
    out = []
    for img in sorted((split_dir / split / "images").glob("*.jpg")):
        lab = split_dir / split / "labels" / (img.stem + ".txt")
        h, w = cv2.imread(str(img)).shape[:2]
        boxes = []
        for r in lab.read_text().splitlines() if lab.exists() else []:
            p = r.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        out.append({"img": str(img), "boxes": np.asarray(boxes, np.float32).reshape(-1, 4)})
    return out


class BoxDataset(Dataset):
    def __init__(self, recs: list, train: bool, seed: int = 0):
        self.recs, self.train, self.seed, self.epoch = recs, train, seed, 0

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        r = self.recs[i]
        img, boxes = cv2.imread(r["img"]), r["boxes"].copy()
        if self.train:
            rng = random.Random(hash((self.seed, self.epoch, i)))
            img, boxes = _augment(img, boxes, rng)
        target = {"boxes": torch.from_numpy(boxes).float().reshape(-1, 4),
                  "labels": torch.ones(len(boxes), dtype=torch.int64)}
        return to_tensor(img), target


def _augment(img: np.ndarray, boxes: np.ndarray, rng: random.Random):
    h, w = img.shape[:2]
    # Crop that keeps every box whole (zoom in up to 1.7x, same aspect ratio).
    s = rng.uniform(1 / 1.7, 1.0)
    cw, ch = int(w * s), int(h * s)
    lo_x, lo_y, hi_x, hi_y = 0, 0, w - cw, h - ch
    if len(boxes):
        lo_x, lo_y = max(0, int(boxes[:, 2].max()) - cw), max(0, int(boxes[:, 3].max()) - ch)
        hi_x, hi_y = min(w - cw, int(boxes[:, 0].min())), min(h - ch, int(boxes[:, 1].min()))
    if lo_x <= hi_x and lo_y <= hi_y:
        x0, y0 = rng.randint(lo_x, hi_x), rng.randint(lo_y, hi_y)
        img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        boxes = (boxes - [x0, y0, x0, y0]) / s
    if rng.random() < 0.5:
        img = img[:, ::-1]
        boxes = np.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], axis=1) if len(boxes) else boxes
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    img = np.clip(img * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = motion_blur(img, rng)
    return img, boxes.astype(np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a [N,4] and b [M,4] (x0, y0, x1, y1)."""
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def validate(model, ds: BoxDataset, device: str) -> dict:
    """AP50 over all valid boxes, and how often the top box of an image hits a label (IoU >= 0.5)."""
    model.eval()
    dets, n_gt, top_hits, n_img = [], 0, 0, 0
    with torch.inference_mode():
        for i in range(len(ds)):
            img, tgt = ds[i]
            out = model([img.to(device)])[0]
            gt, boxes, scores = tgt["boxes"].numpy(), out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()
            n_gt += len(gt)
            if len(gt):
                n_img += 1
                if len(boxes) and _iou(boxes[scores.argmax()][None], gt).max() >= 0.5:
                    top_hits += 1
            used = np.zeros(len(gt), bool)
            for j in np.argsort(-scores):
                ious = _iou(boxes[j][None], gt)[0] if len(gt) else np.zeros(0)
                k = int(ious.argmax()) if len(ious) else -1
                tp = k >= 0 and ious[k] >= 0.5 and not used[k]
                if tp:
                    used[k] = True
                dets.append((float(scores[j]), tp))
    dets.sort(key=lambda d: -d[0])
    tp = np.cumsum([d[1] for d in dets]) if dets else np.zeros(0)
    fp = np.cumsum([not d[1] for d in dets]) if dets else np.zeros(0)
    recall, precision = tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)
    ap = 0.0
    for t in np.linspace(0, 1, 101):                       # 101-point interpolated AP (COCO style)
        p = precision[recall >= t]
        ap += (p.max() if len(p) else 0.0) / 101
    return {"ap50": round(float(ap), 4), "top1_hit": round(top_hits / max(n_img, 1), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--min_size", type=int, default=576)      # 1920x1080 frames run at 1024x576
    ap.add_argument("--max_size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Use only this many images per split (smoke tests)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split_dir, out = Path(args.split_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_recs, valid_recs = load_images(split_dir, "train"), load_images(split_dir, "valid")
    if args.limit:
        train_recs, valid_recs = train_recs[:args.limit], valid_recs[:args.limit]
    train_ds, valid_ds = BoxDataset(train_recs, True, args.seed), BoxDataset(valid_recs, False)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        collate_fn=lambda b: tuple(zip(*b)), drop_last=len(train_ds) > args.batch,
                        persistent_workers=False)

    model = build_model(args.min_size, args.max_size, pretrained=True).to(args.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    steps = args.epochs * max(len(loader), 1)
    warm = args.warmup_epochs * max(len(loader), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=args.device.startswith("cuda"))

    history, best = [], -1.0
    for epoch in range(args.epochs):
        t0, losses = time.time(), []
        train_ds.epoch = epoch
        model.train()
        for imgs, tgts in loader:
            imgs = [i.to(args.device) for i in imgs]
            tgts = [{k: v.to(args.device) for k, v in t.items()} for t in tgts]
            with torch.autocast("cuda", enabled=args.device.startswith("cuda")):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        rec = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4), **validate(model, valid_ds, args.device),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["ap50"] > best:
            best = rec["ap50"]
            torch.save({"arch": ARCH, "min_size": args.min_size, "max_size": args.max_size, "epoch": epoch,
                        "valid": rec, "args": vars(args), "state_dict": model.state_dict()}, out / "best.pth")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "best_valid_ap50": best, "history": history}, indent=1))


if __name__ == "__main__":
    main()
