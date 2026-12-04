"""Phase 2: custom CNN + manual training loop with experiment tracking.

Task
----
Full multi-object detection from scratch on ~150 images is unrealistic, so
the network solves a well-posed *dominant-object localisation + multi-label
presence* problem on the COCO labels produced in Phase 1:

* box head      -> the largest visible object, ``(cx, cy, w, h)`` in [0, 1]
* presence head -> which of the C classes appear in the (augmented) image

Usage::

    python train.py --ann data/annotations/coco.json \
        --images data/raw/images --run-dir runs/exp1 --tracker tensorboard
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler
from torch.utils.data import DataLoader

from dataset import (CocoDataset, collate_fn, denormalize_image, draw_boxes)

LOGGER = logging.getLogger("train")


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class ConvBNAct(nn.Sequential):
    """Conv -> BatchNorm -> ReLU (bias is redundant before BN)."""

    def __init__(self, in_c: int, out_c: int, kernel: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_c, out_c, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity / 1x1-projection skip connection."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_c, out_c, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c))
        if stride == 1 and in_c == out_c:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class DetectorCNN(nn.Module):
    """Hand-written CNN (no torchvision / pre-built backbone).

    5x5 stride-2 stem -> 4 stages of [stride-2 residual, residual block]
    (total stride 32) -> 1x1 channel reduction -> *flatten* (keeps spatial
    layout, which a box regressor needs; global pooling would discard it)
    -> MLP -> box head + presence head.
    """

    def __init__(self, num_classes: int, img_size: int = 256,
                 widths: Sequence[int] = (64, 128, 256, 256),
                 dropout: float = 0.3) -> None:
        super().__init__()
        if img_size % 32:
            raise ValueError("img_size must be divisible by 32")
        layers: List[nn.Module] = [ConvBNAct(3, 32, 5, stride=2)]
        in_c = 32
        for out_c in widths:
            layers += [ResidualBlock(in_c, out_c, stride=2),
                       ResidualBlock(out_c, out_c, stride=1)]
            in_c = out_c
        self.features = nn.Sequential(*layers)
        self.reduce = ConvBNAct(in_c, 32, 1)
        grid = img_size // 32
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * grid * grid, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout))
        self.box_head = nn.Linear(256, 4)
        self.cls_head = nn.Linear(256, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.trunk(self.reduce(self.features(x)))
        return torch.sigmoid(self.box_head(feats)), self.cls_head(feats)


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def iou_and_giou(pred: torch.Tensor, target: torch.Tensor,
                 eps: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor]:
    """Element-wise IoU and Generalised IoU for xyxy boxes, shape (B,)."""
    px1, py1, px2, py2 = pred.unbind(-1)
    gx1, gy1, gx2, gy2 = target.unbind(-1)
    inter_w = (torch.min(px2, gx2) - torch.max(px1, gx1)).clamp(min=0)
    inter_h = (torch.min(py2, gy2) - torch.max(py1, gy1)).clamp(min=0)
    inter = inter_w * inter_h
    area_p = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    area_g = (gx2 - gx1).clamp(min=0) * (gy2 - gy1).clamp(min=0)
    union = area_p + area_g - inter + eps
    iou = inter / union
    enclose = ((torch.max(px2, gx2) - torch.min(px1, gx1))
               * (torch.max(py2, gy2) - torch.min(py1, gy1)) + eps)
    return iou, iou - (enclose - union) / enclose


class DetectionLoss(nn.Module):
    """``w_l1 * SmoothL1 + w_giou * (1 - GIoU) + w_cls * BCE(presence)``."""

    def __init__(self, w_l1: float = 5.0, w_giou: float = 2.0,
                 w_cls: float = 1.0,
                 pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.w_l1, self.w_giou, self.w_cls = w_l1, w_giou, w_cls
        self.register_buffer("pos_weight", pos_weight)  # follows .to(device)

    def forward(self, pred_box: torch.Tensor, pred_logits: torch.Tensor,
                gt_box: torch.Tensor, gt_presence: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l1 = F.smooth_l1_loss(pred_box, gt_box, beta=0.1)
        _, giou = iou_and_giou(cxcywh_to_xyxy(pred_box),
                               cxcywh_to_xyxy(gt_box))
        giou_loss = (1.0 - giou).mean()
        cls = F.binary_cross_entropy_with_logits(
            pred_logits, gt_presence, pos_weight=self.pos_weight)
        total = self.w_l1 * l1 + self.w_giou * giou_loss + self.w_cls * cls
        parts = {"l1": l1.item(), "giou": giou_loss.item(), "cls": cls.item()}
        return total, parts


# --------------------------------------------------------------------------
# LR schedule + early stopping
# --------------------------------------------------------------------------


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int,
                    warmup_steps: int, min_lr_ratio: float = 0.01
                    ) -> _LRScheduler:
    """Linear warm-up followed by cosine decay, stepped once per batch."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience`` epochs.

    Keeps a CPU copy of the best weights so they can be restored at the end.
    """

    def __init__(self, patience: int = 12, min_delta: float = 1e-4) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.best_epoch = -1
        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.bad_epochs = 0

    def step(self, value: float, epoch: int, model: nn.Module) -> bool:
        """Record ``value``; return True if training should stop."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


# --------------------------------------------------------------------------
# Batch preparation / metrics
# --------------------------------------------------------------------------


def prepare_batch(images: torch.Tensor, targets: List[Dict[str, Any]],
                  img_size: int, num_classes: int, device: torch.device
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move to device and derive (dominant box, presence vector) targets."""
    gt_boxes, presence = [], []
    for target in targets:
        boxes = target["boxes"]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        x1, y1, x2, y2 = (boxes[areas.argmax()] / img_size).tolist()
        gt_boxes.append(torch.tensor([(x1 + x2) / 2, (y1 + y2) / 2,
                                      x2 - x1, y2 - y1]))
        vec = torch.zeros(num_classes)
        vec[target["labels"]] = 1.0
        presence.append(vec)
    return (images.to(device, non_blocking=True),
            torch.stack(gt_boxes).to(device),
            torch.stack(presence).to(device))


class MetricMeter:
    """Accumulates loss, IoU and micro-F1 over an epoch."""

    def __init__(self) -> None:
        self.n = 0
        self.sums = {"loss": 0.0, "l1": 0.0, "giou": 0.0, "cls": 0.0,
                     "iou": 0.0, "iou50": 0.0}
        self.tp = self.fp = self.fn = 0

    def update(self, loss: float, parts: Dict[str, float], iou: torch.Tensor,
               logits: torch.Tensor, presence: torch.Tensor) -> None:
        batch = iou.numel()
        self.n += batch
        self.sums["loss"] += loss * batch
        for key, value in parts.items():
            self.sums[key] += value * batch
        self.sums["iou"] += iou.sum().item()
        self.sums["iou50"] += (iou >= 0.5).float().sum().item()
        pred = (torch.sigmoid(logits) >= 0.5).float()
        self.tp += (pred * presence).sum().item()
        self.fp += (pred * (1 - presence)).sum().item()
        self.fn += ((1 - pred) * presence).sum().item()

    def compute(self, prefix: str) -> Dict[str, float]:
        n = max(1, self.n)
        f1 = 2 * self.tp / max(1.0, 2 * self.tp + self.fp + self.fn)
        out = {f"{prefix}_{k}": v / n for k, v in self.sums.items()}
        out[f"{prefix}_f1"] = f1
        return out


# --------------------------------------------------------------------------
# Experiment tracking
# --------------------------------------------------------------------------


class Tracker:
    """Thin wrapper over TensorBoard / Weights & Biases / nothing."""

    def __init__(self, kind: str, run_dir: Path, config: Dict[str, Any],
                 project: str = "augle-ai-intern") -> None:
        self.kind = kind
        self.writer = None
        self.wandb = None
        if kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(run_dir / "tb"))
        elif kind == "wandb":
            import wandb
            wandb.init(project=project, config=config, dir=str(run_dir))
            self.wandb = wandb

    def log_scalars(self, values: Dict[str, float], step: int) -> None:
        if self.writer:
            for key, value in values.items():
                self.writer.add_scalar(key, value, step)
        if self.wandb:
            self.wandb.log(values, step=step)

    def log_image(self, tag: str, image_bgr: np.ndarray, step: int) -> None:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.writer:
            self.writer.add_image(tag, rgb, step, dataformats="HWC")
        if self.wandb:
            self.wandb.log({tag: self.wandb.Image(rgb)}, step=step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        if self.wandb:
            self.wandb.finish()


def tile_images(images: Sequence[np.ndarray], columns: int = 4) -> np.ndarray:
    rows = []
    for start in range(0, len(images), columns):
        row = list(images[start:start + columns])
        while len(row) < columns:
            row.append(np.zeros_like(images[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def render_samples(images: torch.Tensor, targets: List[Dict[str, Any]],
                   names: Sequence[str], pred_boxes: Optional[torch.Tensor],
                   img_size: int, limit: int = 8) -> np.ndarray:
    """Grid of de-normalised samples; GT = green, prediction = red."""
    tiles = []
    for i in range(min(limit, len(targets))):
        frame = denormalize_image(images[i].detach().cpu().numpy())
        frame = draw_boxes(frame, targets[i]["boxes"].numpy(),
                           targets[i]["labels"].numpy(), names)
        if pred_boxes is not None:
            cx, cy, w, h = (pred_boxes[i].detach().cpu() * img_size).tolist()
            cv2.rectangle(frame, (int(cx - w / 2), int(cy - h / 2)),
                          (int(cx + w / 2), int(cy + h / 2)), (0, 0, 255), 2)
        tiles.append(frame)
    return tile_images(tiles)


# --------------------------------------------------------------------------
# Epoch loop
# --------------------------------------------------------------------------


def run_epoch(model: nn.Module, loader: DataLoader, loss_fn: DetectionLoss,
              device: torch.device, num_classes: int, img_size: int,
              prefix: str, optimizer: Optional[torch.optim.Optimizer] = None,
              scheduler: Optional[_LRScheduler] = None,
              scaler: Optional[torch.cuda.amp.GradScaler] = None,
              grad_clip: float = 1.0, use_amp: bool = False
              ) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """One pass over ``loader``; trains when an optimizer is supplied."""
    training = optimizer is not None
    model.train(training)
    meter = MetricMeter()
    snapshot: Dict[str, Any] = {}
    for batch_idx, (images, targets) in enumerate(loader):
        images, gt_box, gt_presence = prepare_batch(
            images, targets, img_size, num_classes, device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred_box, logits = model(images)
            pred_box, logits = pred_box.float(), logits.float()
            loss, parts = loss_fn(pred_box, logits, gt_box, gt_presence)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
        with torch.no_grad():
            iou, _ = iou_and_giou(cxcywh_to_xyxy(pred_box),
                                  cxcywh_to_xyxy(gt_box))
        meter.update(loss.item(), parts, iou, logits.detach(), gt_presence)
        if batch_idx == 0:
            snapshot = {"images": images.detach().cpu(), "targets": targets,
                        "pred_boxes": pred_box.detach().cpu()}
    return meter.compute(prefix), snapshot


def estimate_pos_weight(dataset: CocoDataset,
                        clip: Tuple[float, float] = (1.0, 10.0)
                        ) -> torch.Tensor:
    """neg/pos image ratio per class from the training split (clipped)."""
    present = torch.zeros(dataset.num_classes)
    for image_id in dataset.image_ids:
        for label in {i.label for i in dataset.index.records[image_id].instances}:
            present[label] += 1
    ratio = (float(len(dataset)) - present) / present.clamp(min=1.0)
    return ratio.clamp(*clip)


def split_image_ids(ids: Sequence[int], val_fraction: float,
                    seed: int) -> Tuple[List[int], List[int]]:
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ann", type=Path, default=Path("data/annotations/coco.json"))
    p.add_argument("--images", type=Path, default=Path("data/raw/images"))
    p.add_argument("--run-dir", type=Path, default=Path("runs/exp1"))
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tracker", choices=["tensorboard", "wandb", "none"],
                   default="tensorboard")
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = args.amp and device.type == "cuda"
    args.run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -----------------------------------------------------------
    probe = CocoDataset(args.ann, args.images, img_size=args.img_size)
    train_ids, val_ids = split_image_ids(probe.image_ids, args.val_fraction,
                                         args.seed)
    train_ds = CocoDataset(args.ann, args.images, train_ids, args.img_size,
                           augment=True, seed=args.seed)
    val_ds = CocoDataset(args.ann, args.images, val_ids, args.img_size,
                         augment=False, seed=args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = dict(batch_size=args.batch_size, collate_fn=collate_fn,
                         num_workers=args.num_workers,
                         pin_memory=device.type == "cuda",
                         worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator,
                              **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    num_classes = train_ds.num_classes
    LOGGER.info("train=%d val=%d classes=%s device=%s", len(train_ds),
                len(val_ds), train_ds.class_names, device)

    # ---- model / optimisation -------------------------------------------
    model = DetectorCNN(num_classes, args.img_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("DetectorCNN parameters: %.2fM", n_params / 1e6)
    loss_fn = DetectionLoss(
        pos_weight=estimate_pos_weight(train_ds)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    scheduler = build_scheduler(optimizer, args.epochs * steps_per_epoch,
                                args.warmup_epochs * steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    stopper = EarlyStopping(args.patience)

    config = {k: str(v) if isinstance(v, Path) else v
              for k, v in vars(args).items()}
    config.update(num_params=n_params, class_names=train_ds.class_names,
                  n_train=len(train_ds), n_val=len(val_ds))
    tracker = Tracker(args.tracker, args.run_dir, config)
    log_path = args.run_dir / "metrics_log.jsonl"
    log_path.write_text("")

    # ---- manual training loop -------------------------------------------
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        train_metrics, train_snap = run_epoch(
            model, train_loader, loss_fn, device, num_classes, args.img_size,
            "train", optimizer, scheduler, scaler, use_amp=use_amp)
        val_metrics, val_snap = run_epoch(
            model, val_loader, loss_fn, device, num_classes, args.img_size,
            "val", use_amp=use_amp)
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                  **train_metrics, **val_metrics}
        tracker.log_scalars(record, epoch)
        tracker.log_image("train/augmented_samples", render_samples(
            train_snap["images"], train_snap["targets"], train_ds.class_names,
            None, args.img_size), epoch)
        tracker.log_image("val/predictions", render_samples(
            val_snap["images"], val_snap["targets"], val_ds.class_names,
            val_snap["pred_boxes"], args.img_size), epoch)
        with open(log_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        LOGGER.info(
            "epoch %02d | train loss %.4f iou %.3f | val loss %.4f iou %.3f "
            "iou@.5 %.2f f1 %.3f | lr %.2e", epoch, record["train_loss"],
            record["train_iou"], record["val_loss"], record["val_iou"],
            record["val_iou50"], record["val_f1"], record["lr"])
        if stopper.step(record["val_loss"], epoch, model):
            LOGGER.info("early stopping at epoch %d (best epoch %d)",
                        epoch, stopper.best_epoch)
            break

    # ---- finish -----------------------------------------------------------
    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    torch.save({"model": model.state_dict(), "config": config,
                "best_epoch": stopper.best_epoch}, args.run_dir / "best.pt")
    final, _ = run_epoch(model, val_loader, loss_fn, device, num_classes,
                         args.img_size, "val")
    summary = {"best_epoch": stopper.best_epoch,
               "best_val_loss": stopper.best,
               "epochs_run": epoch,
               "stopped_early": epoch < args.epochs,
               "train_minutes": round((time.time() - start) / 60, 2),
               "final_val": final, "config": config}
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    tracker.close()
    LOGGER.info("done. best epoch %d, val IoU %.3f, summary -> %s",
                stopper.best_epoch, final["val_iou"],
                args.run_dir / "summary.json")


if __name__ == "__main__":
    main()
