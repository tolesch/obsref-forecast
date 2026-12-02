"""Train a BINARY surgical-instrument segmenter on the manually-verified SAM 3 masks.

Motivation: counting how many instruments act at once is the deciding criterion when mining new
grasp clips (Open-H / CMR Versius), and nothing else works — the robot telemetry cannot see it
(un-linked arms are never recorded), SAM 3 with a text prompt misses instruments ~50 % of the
time on this material, and two hand-built CV detectors failed outright (a brightness mask assumes
shiny steel and fires on specular tissue; a saturation+elongation shaft detector scored 0.21 vs
0.27 on 7 confirmed-single vs 6 confirmed-multi episodes, i.e. no separation).

Training data: `work/clips/*/sam_labels/*.png`, ~23.7 k frames whose tool masks
were produced with the SAM 3 annotator and checked by hand. Label >= 3 is a tool instance
(10+ are occluders, also instruments for this purpose); 0 tissue, 1/2 anatomy.

⚠️ DOMAIN SHIFT is the main risk: StereoMIS/UCSD instruments are BRIGHT metallic, Versius shafts
are DARK. That is exactly what broke the brightness heuristic. Hence deliberately aggressive
photometric augmentation (brightness/contrast/gamma/saturation/hue, random grayscale, inversion-
free but wide) so the model keys on SHAPE, not on being bright. Validate on the held-out clip and
then on the 13 hand-labelled Open-H episodes before trusting it.

Run (env `sam`):
  python reconstruction/pipeline/train_tool_seg.py --epochs 8 --stride 3
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet50

from paths import CLIPS, WORK
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def pairs(stride, holdout):
    """(frame, mask) pairs from every clip that has sam_labels; holdout clips kept for val."""
    tr, va = [], []
    for d in sorted(glob.glob(f'{CLIPS}/*/')):
        clip = os.path.basename(d.rstrip('/'))
        ms = sorted(glob.glob(f'{d}sam_labels/*.png'))
        if not ms:
            continue
        for i, m in enumerate(ms):
            if i % stride:
                continue
            raw = os.path.basename(m)[:-4]
            f = f'{d}video_frames/{raw}l.png'
            if os.path.exists(f):
                (va if clip in holdout else tr).append((f, m))
    return tr, va


class ToolSet(Dataset):
    def __init__(self, items, hw=(384, 384), aug=True):
        self.items, self.hw, self.aug = items, hw, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fp, mp = self.items[i]
        im = cv2.imread(fp)
        mk = (cv2.imread(mp, 0) >= 3).astype(np.uint8) # any instrument instance
        H, W = self.hw
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
        mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        if self.aug:
            if random.random() < 0.5:
                im, mk = im[:, ::-1].copy(), mk[:, ::-1].copy()
            # --- photometric: the point of the exercise. Bright-steel training data must not
            #     teach "instrument == bright"; Versius shafts are dark.
            f = im.astype(np.float32)
            f *= random.uniform(0.35, 1.6) # brightness/exposure
            f = 128 + (f - 128) * random.uniform(0.5, 1.6) # contrast
            hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-12, 12)) % 180 # hue
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.4, 1.4), 0, 255) # saturation
            f = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
            g = random.uniform(0.6, 1.7) # gamma
            f = 255.0 * np.power(np.clip(f, 0, 255) / 255.0, g)
            if random.random() < 0.20: # grayscale
                f = cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY)
                f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR).astype(np.float32)
            if random.random() < 0.25: # blur / noise
                f = cv2.GaussianBlur(f, (5, 5), 0) if random.random() < 0.5 else \
                    np.clip(f + np.random.normal(0, 8, f.shape), 0, 255)
            im = np.clip(f, 0, 255).astype(np.uint8)
        x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.
        x = (x - MEAN) / STD
        return x, torch.from_numpy(mk).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--stride', type=int, default=3, help='frame subsample within each clip')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--holdout', nargs='*', default=['P2_6_grasp_a', 'UCSD_grasp_onset'])
    ap.add_argument('--out', default=str(WORK / 'tool_seg'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr, va = pairs(a.stride, set(a.holdout))
    print(f'[toolseg] train {len(tr)} frames | val {len(va)} (holdout {a.holdout})', flush=True)
    dl = DataLoader(ToolSet(tr), batch_size=a.batch, shuffle=True, num_workers=6, drop_last=True)
    dv = DataLoader(ToolSet(va, aug=False), batch_size=a.batch, num_workers=4)

    dev = 'cuda'
    net = deeplabv3_resnet50(weights=None, weights_backbone='DEFAULT', num_classes=2).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 5,
                                                total_steps=a.epochs * len(dl))
    scaler = torch.amp.GradScaler('cuda')
    lossf = nn.CrossEntropyLoss()
    best = -1.0
    for ep in range(1, a.epochs + 1):
        net.train()
        run = 0.0
        for k, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                loss = lossf(net(x)['out'], y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if k % 100 == 0:
                print(f'  ep{ep} {k}/{len(dl)} loss {run / (k + 1):.4f}', flush=True)
        # val IoU on the held-out clips
        net.eval()
        inter = union = 0
        with torch.no_grad():
            for x, y in dv:
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast('cuda'):
                    p = net(x)['out'].argmax(1)
                inter += ((p == 1) & (y == 1)).sum().item()
                union += (((p == 1) | (y == 1)).sum().item())
        iou = inter / max(union, 1)
        print(f'[toolseg] epoch {ep}: train loss {run / len(dl):.4f}  val tool-IoU {iou:.3f}', flush=True)
        if iou > best:
            best = iou
            torch.save({'model': net.state_dict(), 'iou': iou, 'epoch': ep}, f'{a.out}/tool_seg.pt')
            print(f'[toolseg]   saved (best IoU {best:.3f})', flush=True)
    print(f'[toolseg] done. best val tool-IoU {best:.3f} -> {a.out}/tool_seg.pt')


if __name__ == '__main__':
    main()
