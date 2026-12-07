"""PyTorch (Apple Silicon MPS / CPU) Range-Doppler classifier & dataset recorder."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import DEFAULT_RX_GEO, DEFAULT_TX_GEO

INPUT_HW = (64, 32)  # Standardized (Doppler, Range) size across any Wi-Fi preset
TEMPORAL_SPAN = 8  # 8-CPI temporal consistency window (inspired by NVIDIA NeuralMTI)


def build_temporal_stack(frames_norm: np.ndarray, *, span: int = TEMPORAL_SPAN) -> np.ndarray:
    """Build 3-channel ``(N, 3, H, W)`` temporal stack: ``[current, mean_span, std_span]``.

    Inspired by NVIDIA NeuralMTI's 8-CPI temporal statistics: real movers
    (walking, dog, robot vacuum) sustain coherent energy across multiple CPIs
    while transient RF glitches exhibit high frame-to-frame standard deviation.
    """
    arr = np.asarray(frames_norm, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (N, H, W), got {arr.shape}")
    n, h, w = arr.shape
    out = np.empty((n, 3, h, w), dtype=np.float32)
    for i in range(n):
        lo = max(0, i - span + 1)
        win = arr[lo : i + 1]
        out[i, 0] = arr[i]
        out[i, 1] = np.mean(win, axis=0)
        if win.shape[0] >= 2:
            out[i, 2] = np.clip(np.std(win, axis=0) * 3.0, 0.0, 1.0)
        else:
            out[i, 2] = 0.0
    return out


def current_room_geometry() -> dict[str, Any]:
    """Return calibrated metric Room 1 RX/TX geometry (metres) for dataset & checkpoint provenance."""
    rx = DEFAULT_RX_GEO
    txs = {
        geo.label: {
            "mac": geo.mac,
            "x_m": geo.x_m,
            "y_m": geo.y_m,
            "baseline_to_rx_m": round(float(np.hypot(geo.x_m - rx.x_m, geo.y_m - rx.y_m)), 2),
        }
        for geo in DEFAULT_TX_GEO.values()
    }
    return {
        "rx": {"label": rx.label, "mac": rx.mac, "x_m": rx.x_m, "y_m": rx.y_m},
        "tx": txs,
    }


def select_device(device: str = "auto") -> torch.device:
    """Pick Apple Silicon MPS when available, else CUDA or CPU."""
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def normalize_rd_frame(rd_db: np.ndarray) -> np.ndarray:
    """Normalize a 2D Range-Doppler map (dB) relative to its median noise floor.

    Returns float32 array of shape ``INPUT_HW`` in ``[0, 1]`` (covering 0..30 dB
    above the frame's own median floor, so absolute TX/RX gain cancels out).
    """
    arr = np.asarray(rd_db, dtype=np.float32)
    floor = float(np.median(arr))
    rel = np.clip((arr - floor) / 30.0, 0.0, 1.0)
    t = torch.from_numpy(rel)[None, None, :, :]
    resized = F.interpolate(t, size=INPUT_HW, mode="bilinear", align_corners=False)
    return resized[0, 0].numpy()


def fuse_rd_frames(
    rd_frames: list[np.ndarray],
    *,
    already_normalized: bool = False,
) -> np.ndarray:
    """Fuse multiple TX links' Range-Doppler maps into one ``INPUT_HW`` frame.

    Uses element-wise maximum across per-link median-normalized maps so a target
    moving through a blind spot of Link A still appears brightly from Link B,
    while keeping a fixed ``(64, 32)`` shape regardless of whether 1, 2, or N
    TX nodes are currently active.
    """
    if not rd_frames:
        return np.zeros(INPUT_HW, dtype=np.float32)
    norms = [
        np.asarray(f, dtype=np.float32) if already_normalized else normalize_rd_frame(f)
        for f in rd_frames
    ]
    if len(norms) == 1:
        return norms[0].copy()
    return np.max(np.stack(norms, axis=0), axis=0).astype(np.float32)


class RdActivityNet(nn.Module):
    """Compact ~62K-param 2D CNN for Range-Doppler mobility/zone classification."""

    def __init__(self, num_classes: int, in_channels: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 x 16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 x 8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def sanitize_label(label: str) -> str:
    """Normalize a user-provided activity tag into a safe folder/class name."""
    import re

    clean = re.sub(r"[^A-Z0-9]+", "_", str(label).upper().strip()).strip("_")[:48]
    if not clean:
        raise ValueError("label must contain at least one alphanumeric character")
    return clean


def save_labeled_clip(
    data_dir: str | Path,
    label: str,
    rd_frames: list[np.ndarray],
    metadata: dict[str, Any] | None = None,
    *,
    already_normalized: bool = False,
) -> Path:
    """Save a list of 2D Range-Doppler frames under ``data_dir/<label>/``."""
    clean_label = sanitize_label(label)
    if not rd_frames:
        raise ValueError("rd_frames is empty")

    out_dir = Path(data_dir) / clean_label
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"clip_{ts_tag}_{int((time.time() % 1) * 1000):03d}.npz"

    norm_stack = np.stack(
        [
            np.asarray(f, dtype=np.float32) if already_normalized else normalize_rd_frame(f)
            for f in rd_frames
        ],
        axis=0,
    ).astype(np.float32)
    meta_json = json.dumps(metadata or {})
    np.savez_compressed(path, rd_norm=norm_stack, label=clean_label, metadata=meta_json)
    return path


def list_recordings(data_dir: str | Path) -> dict[str, dict[str, int]]:
    """Return ``{label: {"clips": n_clips, "frames": n_frames}}`` for saved recordings."""
    root = Path(data_dir)
    if not root.exists():
        return {}
    summary: dict[str, dict[str, int]] = {}
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        clips = sorted(sub.glob("*.npz"))
        if not clips:
            continue
        n_frames = 0
        for c in clips:
            try:
                with np.load(c, allow_pickle=False) as d:
                    n_frames += int(d["rd_norm"].shape[0])
            except Exception:
                continue
        summary[sub.name] = {"clips": len(clips), "frames": n_frames}
    return summary


def list_recent_clips(data_dir: str | Path, limit: int = 8) -> list[dict[str, Any]]:
    """Return newest-first metadata for recently recorded clips."""
    root = Path(data_dir)
    if not root.exists():
        return []
    rows: list[dict[str, Any]] = []
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        for c in sub.glob("*.npz"):
            try:
                st = c.stat()
                with np.load(c, allow_pickle=False) as d:
                    n_frames = int(d["rd_norm"].shape[0])
                rows.append(
                    {
                        "label": sub.name,
                        "filename": c.name,
                        "frames": n_frames,
                        "size_kb": round(st.st_size / 1024.0, 1),
                        "mtime": st.st_mtime,
                    }
                )
            except Exception:
                continue
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows[:limit]


def retag_recording(
    data_dir: str | Path,
    old_label: str,
    filename: str,
    new_label: str,
) -> tuple[bool, str]:
    """Move a recorded ``.npz`` clip to ``new_label`` and update its internal label."""
    try:
        clean_old = sanitize_label(old_label)
        clean_new = sanitize_label(new_label)
    except ValueError as exc:
        return False, str(exc)

    safe_name = Path(filename).name
    if not safe_name.endswith(".npz") or safe_name != filename:
        return False, "Invalid clip filename"

    root = Path(data_dir)
    src = root / clean_old / safe_name
    if not src.exists():
        return False, f"Clip not found: {clean_old}/{safe_name}"
    if clean_old == clean_new:
        return True, f"{safe_name} is already tagged {clean_new}"

    dst_dir = root / clean_new
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / safe_name

    with np.load(src, allow_pickle=True) as d:
        payload = {k: d[k] for k in d.files}
    payload["label"] = np.array(clean_new)
    np.savez_compressed(dst, **payload)
    src.unlink()

    # Clean up empty old directory if no clips remain
    old_dir = root / clean_old
    try:
        if old_dir.exists() and not any(old_dir.iterdir()):
            old_dir.rmdir()
    except Exception:
        pass
    return True, f"Retagged {safe_name}: {clean_old} -> {clean_new}"


def delete_recording(
    data_dir: str | Path,
    label: str,
    filename: str,
) -> tuple[bool, str]:
    """Delete a recorded ``.npz`` clip safely."""
    try:
        clean_lbl = sanitize_label(label)
    except ValueError as exc:
        return False, str(exc)

    safe_name = Path(filename).name
    if not safe_name.endswith(".npz") or safe_name != filename:
        return False, "Invalid clip filename"

    root = Path(data_dir)
    target = root / clean_lbl / safe_name
    if not target.exists():
        return False, f"Clip not found: {clean_lbl}/{safe_name}"
    target.unlink()
    lbl_dir = root / clean_lbl
    try:
        if lbl_dir.exists() and not any(lbl_dir.iterdir()):
            lbl_dir.rmdir()
    except Exception:
        pass
    return True, f"Deleted {clean_lbl}/{safe_name}"


def train_classifier(
    data_dir: str | Path,
    out_checkpoint: str | Path,
    *,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train ``RdActivityNet`` on recorded ``.npz`` clips and save checkpoint."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Recordings directory not found: {root}")

    classes: list[str] = []
    x_tr_parts: list[np.ndarray] = []
    y_tr_parts: list[np.ndarray] = []
    x_va_parts: list[np.ndarray] = []
    y_va_parts: list[np.ndarray] = []

    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        clips = sorted(sub.glob("*.npz"))
        if not clips:
            continue
        cls_idx = len(classes)
        classes.append(sub.name)
        for c in clips:
            with np.load(c, allow_pickle=False) as d:
                frames = np.asarray(d["rd_norm"], dtype=np.float32)
            # Build 8-CPI temporal stack strictly within each clip (no cross-clip bleed)
            stacked = build_temporal_stack(frames, span=TEMPORAL_SPAN)  # (N, 3, H, W)
            n = stacked.shape[0]
            # Contiguous time-block split with temporal gap to prevent train/val leakage
            n_val = max(1, int(0.2 * n))
            gap = TEMPORAL_SPAN if n >= 4 * TEMPORAL_SPAN else 0
            split_tr = max(1, n - n_val - gap)
            x_tr_parts.append(stacked[:split_tr])
            y_tr_parts.append(np.full(split_tr, cls_idx, dtype=np.int64))
            x_va_parts.append(stacked[n - n_val :])
            y_va_parts.append(np.full(n_val, cls_idx, dtype=np.int64))

    if len(classes) < 2:
        raise ValueError(f"Need at least 2 labeled classes in {root}, found: {classes}")

    X_tr = np.concatenate(x_tr_parts, axis=0)
    Y_tr = np.concatenate(y_tr_parts, axis=0)
    X_va = np.concatenate(x_va_parts, axis=0)
    Y_va = np.concatenate(y_va_parts, axis=0)

    rng = np.random.default_rng(seed)
    tr_perm = rng.permutation(len(Y_tr))
    X_tr, Y_tr = X_tr[tr_perm], Y_tr[tr_perm]

    dev = select_device(device)
    torch.manual_seed(seed)
    model = RdActivityNet(num_classes=len(classes), in_channels=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Inverse-frequency class weights so long captures (e.g. 17m vacuum) don't drown out 30s clips
    counts = np.bincount(Y_tr, minlength=len(classes)).astype(np.float32)
    weights = len(Y_tr) / (len(classes) * np.maximum(counts, 1.0))
    weights = weights / np.mean(weights)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(dev))

    X_tr_t = torch.from_numpy(X_tr).to(dev)
    Y_tr_t = torch.from_numpy(Y_tr).to(dev)
    X_va_t = torch.from_numpy(X_va).to(dev)
    Y_va_t = torch.from_numpy(Y_va).to(dev)

    best_val_acc = 0.0
    best_bal_acc = 0.0
    best_state = None

    for _epoch in range(epochs):
        model.train()
        order = torch.randperm(X_tr_t.shape[0], device=dev)
        for i in range(0, X_tr_t.shape[0], batch_size):
            idx = order[i : i + batch_size]
            opt.zero_grad()
            logits = model(X_tr_t[idx])
            loss = loss_fn(logits, Y_tr_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va_t).argmax(dim=1)
            va_acc = float((va_preds == Y_va_t).float().mean().item())
            # Macro-averaged (class-balanced) validation accuracy
            per_cls = []
            for c_i in range(len(classes)):
                m = Y_va_t == c_i
                if m.any():
                    per_cls.append(float((va_preds[m] == Y_va_t[m]).float().mean().item()))
            bal_acc = float(np.mean(per_cls)) if per_cls else va_acc
        if bal_acc >= best_bal_acc:
            best_bal_acc = bal_acc
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_path = Path(out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    geom = current_room_geometry()
    total_samples = int(len(Y_tr) + len(Y_va))
    torch.save(
        {
            "classes": classes,
            "input_hw": INPUT_HW,
            "in_channels": 3,
            "temporal_span": TEMPORAL_SPAN,
            "geometry": geom,
            "state_dict": best_state or {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "val_acc": best_val_acc,
            "balanced_val_acc": best_bal_acc,
            "num_samples": total_samples,
        },
        out_path,
    )
    return {
        "checkpoint": str(out_path),
        "device": str(dev),
        "classes": classes,
        "in_channels": 3,
        "temporal_span": TEMPORAL_SPAN,
        "num_samples": total_samples,
        "val_accuracy": round(best_val_acc, 4),
        "balanced_val_accuracy": round(best_bal_acc, 4),
        "geometry_calibrated": True,
    }


class LiveRdClassifier:
    """Fast per-CPI inference wrapper for a trained ``RdActivityNet`` checkpoint."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.path = Path(checkpoint_path)
        self.device = select_device(device)
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
        self.classes: list[str] = list(ckpt["classes"])
        self.in_channels: int = int(ckpt.get("in_channels", 1))
        self.temporal_span: int = int(ckpt.get("temporal_span", TEMPORAL_SPAN))
        self._ring: deque[np.ndarray] = deque(maxlen=self.temporal_span)
        self.model = RdActivityNet(num_classes=len(self.classes), in_channels=self.in_channels)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        rd_db: np.ndarray,
        *,
        already_normalized: bool = False,
    ) -> tuple[str, float, dict[str, float]]:
        norm = np.asarray(rd_db, dtype=np.float32) if already_normalized else normalize_rd_frame(rd_db)
        if self.in_channels == 3:
            self._ring.append(norm)
            win = np.stack(list(self._ring), axis=0)
            t_mean = np.mean(win, axis=0)
            t_std = np.clip(np.std(win, axis=0) * 3.0, 0.0, 1.0) if win.shape[0] >= 2 else np.zeros_like(norm)
            feat = np.stack([norm, t_mean, t_std], axis=0).astype(np.float32)
            x = torch.from_numpy(feat)[None, :, :, :].to(self.device)
        else:
            x = torch.from_numpy(norm)[None, None, :, :].to(self.device)
        probs = F.softmax(self.model(x), dim=1)[0].cpu().numpy()
        best_idx = int(np.argmax(probs))
        return (
            self.classes[best_idx],
            float(probs[best_idx]),
            {c: round(float(probs[i]), 3) for i, c in enumerate(self.classes)},
        )
