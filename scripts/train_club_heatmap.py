"""
Train Stage 2 of the two-stage club model (src/models/club_heatmap.py) on a split made by
make_club_split.py. Crops come from the LABELLED boxes, jittered in centre/size/rotation so the
model tolerates Stage 1 box error; every labelled keypoint is kept inside the crop.
Images without a club (mined negatives) are skipped: Stage 2 always gets a box.

  python scripts/train_club_heatmap.py --split_dir data/annotated_frames/club_split_v1 \
      --out data/outputs/club_heatmap/smoke --epochs 1 --device cpu

The checkpoint with the best valid PCK@0.1*shaft (GT boxes, no jitter) is saved as best.pt.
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

from src.models.club_heatmap import (  # noqa: E402
    CROP, K, PAD, ClubHeatmapNet, apply_affine, crop_affine, decode, heatmap_loss, invert_affine,
    make_targets, square_from_box, to_tensor, warp,
)


def load_objects(split_dir: Path, split: str) -> list:
    """One record per labelled club: image path, box (cx, cy, w, h) and keypoints in pixels."""
    out = []
    for lab in sorted((split_dir / split / "labels").glob("*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        if not rows:
            continue
        img = split_dir / split / "images" / (lab.stem + ".jpg")
        h, w = cv2.imread(str(img)).shape[:2]
        for p in rows:
            v = np.asarray(p[1:5], float) * [w, h, w, h]
            kp = np.asarray(p[5:5 + 3 * K], float).reshape(K, 3)
            out.append({"img": str(img), "box": tuple(v), "xy": kp[:, :2] * [w, h], "vis": kp[:, 2].astype(int)})
    return out


def motion_blur(img: np.ndarray, rng: random.Random) -> np.ndarray:
    n = rng.randint(3, 15)
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0 / n
    rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, rot, (n, n))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


class CropDataset(Dataset):
    def __init__(self, objs: list, train: bool, seed: int = 0):
        self.objs, self.train, self.seed = objs, train, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.objs)

    def _matrix(self, o: dict, rng: random.Random) -> np.ndarray:
        cx, cy, w, h = o["box"]
        base = square_from_box(cx, cy, w, h)
        if not self.train:
            return crop_affine(*base)
        lab = o["xy"][o["vis"] > 0]
        for _ in range(10):
            side = base[2] * rng.uniform(0.85, 1.25)
            jx, jy = (rng.uniform(-0.15, 0.15) * max(w, h) for _ in range(2))
            m = crop_affine(cx + jx, cy + jy, side, rot_deg=rng.uniform(-30, 30), flip=rng.random() < 0.5)
            p = apply_affine(m, lab)
            if ((p >= 4) & (p <= CROP - 4)).all():   # keep the grip (and every labelled point) in the crop
                return m
        return crop_affine(*base)

    def __getitem__(self, i: int):
        o = self.objs[i]
        rng = random.Random(hash((self.seed, self.epoch, i)))
        img = cv2.imread(o["img"])
        m = self._matrix(o, rng)
        crop = warp(img, m)
        if self.train:
            crop = cv2.convertScaleAbs(crop, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-25, 25))
            if rng.random() < 0.3:
                crop = motion_blur(crop, rng)
        heat, off, omask, kmask = make_targets(apply_affine(m, o["xy"]), o["vis"])
        return (to_tensor([crop])[0], torch.from_numpy(heat), torch.from_numpy(off), torch.from_numpy(omask),
                torch.from_numpy(kmask), torch.from_numpy(m), i)


@torch.no_grad()
def validate(net, ds: CropDataset, device: str, batch: int) -> dict:
    net.eval()
    errs, lens = [], []
    for x, _, _, _, _, m, idx in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        heat, off = net(x.to(device))
        xy, _ = decode(heat.float(), off.float())
        for j, i in enumerate(idx.tolist()):
            o = ds.objs[i]
            p = apply_affine(invert_affine(m[j].numpy()), xy[j])
            L = float(np.linalg.norm(o["xy"][0] - o["xy"][1]))
            for k in np.flatnonzero(o["vis"] > 0):
                errs.append(float(np.linalg.norm(p[k] - o["xy"][k])))
                lens.append(L)
    e, L = np.asarray(errs), np.asarray(lens)
    return {"pck_shaft_0.1": float(np.mean(e <= 0.1 * L)), "pck_shaft_0.05": float(np.mean(e <= 0.05 * L)),
            "median_err_px": float(np.median(e))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)                 # CADDIE §3.2.1
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone_lr_mult", type=float, default=0.05) # CADDIE §3.2.1
    ap.add_argument("--weight_decay", type=float, default=0.08)     # CADDIE §3.2.1
    ap.add_argument("--drop_path", type=float, default=0.4)         # CADDIE §3.2.1
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split_dir, out = Path(args.split_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_ds = CropDataset(load_objects(split_dir, "train"), train=True, seed=args.seed)
    valid_ds = CropDataset(load_objects(split_dir, "valid"), train=False)
    print(f"train objects {len(train_ds)}, valid objects {len(valid_ds)}", flush=True)

    net = ClubHeatmapNet(drop_path=args.drop_path).to(args.device)
    for name in ("stem_0", "stem_1"):
        for p in getattr(net.backbone, name).parameters():
            p.requires_grad = False
    bb = [p for p in net.backbone.parameters() if p.requires_grad]
    head = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * args.backbone_lr_mult}, {"params": head, "lr": args.lr}],
                            weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True)  # not persistent: workers must see the new epoch (augment seed)
    steps = args.epochs * len(loader)
    warm = args.warmup_epochs * len(loader)
    use_amp = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history, best, step = [], -1.0, 0
    for epoch in range(args.epochs):
        train_ds.epoch = epoch
        net.train()
        t0, tot = time.time(), 0.0
        for x, th, to, om, km, _, _ in loader:
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * f
            dev = [t.to(args.device, non_blocking=True) for t in (x, th, to, om, km)]
            with torch.autocast("cuda", enabled=use_amp):
                heat, off = net(dev[0])
            loss, _, _ = heatmap_loss(heat.float(), off.float(), *dev[1:])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            step += 1
        v = validate(net, valid_ds, args.device, args.batch * 4)
        rec = {"epoch": epoch + 1, "loss": tot / max(len(loader), 1), "s": round(time.time() - t0, 1), **v}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        ckpt = {"model": net.state_dict(), "k": K, "pad": PAD, "epoch": epoch + 1, "valid": v, "args": vars(args)}
        torch.save(ckpt, out / "last.pt")
        if v["pck_shaft_0.1"] > best:
            best = v["pck_shaft_0.1"]
            torch.save(ckpt, out / "best.pt")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "best_valid_pck_shaft_0.1": best,
                                                  "history": history}, indent=1))


if __name__ == "__main__":
    main()
