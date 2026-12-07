"""Device-Free Wi-Fi Channel Charting + Tap-to-Anchor 2D Floorplan Localization.

Inspired by ETH Zürich / Aalto University's Channel Charting with sparse anchor
calibration (Asilomar 2026), adapted to device-free multi-TX Wi-Fi CSI:
  1. Each CPI produces a fixed-length multi-link CFR fingerprint across the
     calibrated Room 1 TX mesh (PI3-TX1, POCO-F1, SAMSUNG-S22).
  2. Self-supervised temporal triplet loss on an unlabeled walk learns a smooth
     2D spatial manifold of Room 1.
  3. Sparse floorplan tap anchors (4-5 spots x 5 s each) pin the learned chart
     directly to real (x, y) coordinates on the Room 1 LiDAR floorplan.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .ml import select_device

# Canonical 3-link order for fixed-size multi-link CFR fingerprint (3 x 64 = 192 dims)
CHART_LINK_MACS: tuple[str, ...] = (
    "b8:27:eb:53:97:ac",  # PI3-TX1 (South)
    "a4:50:46:1c:3f:29",  # POCO-F1 (East)
    "7e:03:f9:c7:74:f0",  # SAMSUNG-S22 (Far North)
)
SC_BINS = 64
FINGERPRINT_DIM = len(CHART_LINK_MACS) * SC_BINS

# Room 1 normalized floorplan bounds for output clamping
ROOM1_X_MIN, ROOM1_X_MAX = 0.04, 0.34
ROOM1_Y_MIN, ROOM1_Y_MAX = 0.22, 0.90


def normalize_cfr_vector(cfr_power_db: list[float] | np.ndarray | None) -> np.ndarray:
    """Resample and z-score normalize one link's CFR power (dB) to ``SC_BINS`` floats."""
    if cfr_power_db is None or len(cfr_power_db) < 4:
        return np.zeros(SC_BINS, dtype=np.float32)
    arr = np.asarray(cfr_power_db, dtype=np.float32)
    if arr.size != SC_BINS:
        xp = np.linspace(0.0, 1.0, arr.size)
        arr = np.interp(np.linspace(0.0, 1.0, SC_BINS), xp, arr).astype(np.float32)
    std = float(np.std(arr))
    if std < 1e-4:
        return np.zeros(SC_BINS, dtype=np.float32)
    return ((arr - float(np.mean(arr))) / std).astype(np.float32)


def build_csi_fingerprint(
    link_cfr_by_mac: dict[str, list[float] | np.ndarray],
    *,
    link_macs: tuple[str, ...] = CHART_LINK_MACS,
) -> np.ndarray:
    """Stack per-link CFR magnitudes across canonical TX links and L2-normalize globally.

    Following ETH Zürich ``feature_engineering.py``, global L2 normalization
    across all links preserves relative inter-link power ratios (a strong 2D
    proximity cue between South/East/North transmitters) while cancelling
    overall receiver gain drift.
    """
    parts: list[np.ndarray] = []
    for mac in link_macs:
        raw = link_cfr_by_mac.get(mac.lower())
        if raw is None or len(raw) < 4:
            parts.append(np.zeros(SC_BINS, dtype=np.float32))
            continue
        arr = np.asarray(raw, dtype=np.float32)
        if arr.size != SC_BINS:
            xp = np.linspace(0.0, 1.0, arr.size)
            arr = np.interp(np.linspace(0.0, 1.0, SC_BINS), xp, arr).astype(np.float32)
        # Convert dB power -> relative linear magnitude |H|
        mag = np.power(10.0, np.clip(arr, -80.0, 80.0) / 20.0).astype(np.float32)
        parts.append(mag)
    vec = np.concatenate(parts, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.zeros(len(link_macs) * SC_BINS, dtype=np.float32)
    return (vec / norm).astype(np.float32)


class ChannelChartNet(nn.Module):
    """Compact MLP mapping a 192-dim multi-link CSI fingerprint to 2D Room 1 (x, y)."""

    def __init__(self, in_dim: int = FINGERPRINT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.net(x)  # in [0, 1]^2
        rx = ROOM1_X_MIN + u[:, 0:1] * (ROOM1_X_MAX - ROOM1_X_MIN)
        ry = ROOM1_Y_MIN + u[:, 1:2] * (ROOM1_Y_MAX - ROOM1_Y_MIN)
        return torch.cat([rx, ry], dim=1)


def save_anchor_capture(
    chart_dir: str | Path,
    x: float,
    y: float,
    fingerprints: list[np.ndarray],
    *,
    name: str = "",
) -> Path:
    """Save a 5-second anchor calibration capture pinned to floorplan ``(x, y)``."""
    if not fingerprints:
        raise ValueError("No CSI fingerprints captured for anchor")
    out_dir = Path(chart_dir) / "anchors"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    label = name.strip() or f"A_{int(x * 100):02d}_{int(y * 100):02d}"
    path = out_dir / f"anchor_{ts_tag}_{time.time_ns() % 1_000_000_000:09d}_{label}.npz"
    arr = np.stack(fingerprints, axis=0).astype(np.float32)
    np.savez_compressed(
        path,
        fingerprints=arr,
        xy=np.asarray([float(x), float(y)], dtype=np.float32),
        name=label,
    )
    return path


def save_walk_capture(
    chart_dir: str | Path,
    fingerprints: list[np.ndarray],
    timestamps_s: list[float],
) -> Path:
    """Save an unlabeled walk sequence for self-supervised temporal triplet loss."""
    if len(fingerprints) < 5:
        raise ValueError("Walk capture has too few frames")
    out_dir = Path(chart_dir) / "walks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"walk_{ts_tag}.npz"
    np.savez_compressed(
        path,
        fingerprints=np.stack(fingerprints, axis=0).astype(np.float32),
        timestamps_s=np.asarray(timestamps_s, dtype=np.float64),
    )
    return path


def charting_summary(chart_dir: str | Path) -> dict[str, Any]:
    """List saved floorplan anchors and unlabeled walk frame counts."""
    root = Path(chart_dir)
    anchors: list[dict[str, Any]] = []
    anc_dir = root / "anchors"
    if anc_dir.exists():
        for f in sorted(anc_dir.glob("*.npz")):
            try:
                with np.load(f, allow_pickle=False) as d:
                    xy = d["xy"]
                    anchors.append(
                        {
                            "name": str(d["name"]),
                            "x": round(float(xy[0]), 4),
                            "y": round(float(xy[1]), 4),
                            "frames": int(d["fingerprints"].shape[0]),
                        }
                    )
            except Exception:
                continue

    walk_frames = 0
    walk_clips = 0
    w_dir = root / "walks"
    if w_dir.exists():
        for f in sorted(w_dir.glob("*.npz")):
            try:
                with np.load(f, allow_pickle=False) as d:
                    walk_frames += int(d["fingerprints"].shape[0])
                    walk_clips += 1
            except Exception:
                continue

    return {
        "anchors": anchors,
        "num_anchors": len(anchors),
        "walk_clips": walk_clips,
        "walk_frames": walk_frames,
    }


def _sample_triplets(
    ts: np.ndarray,
    rng: np.random.Generator,
    *,
    max_triplets: int = 1200,
    pos_dt_s: float = 1.5,
    neg_dt_s: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (anchor, positive, negative) temporal indices for self-supervised CC."""
    n = len(ts)
    if n < 10:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    a_list, p_list, n_list = [], [], []
    for _ in range(max_triplets * 2):
        if len(a_list) >= max_triplets:
            break
        ia = int(rng.integers(0, n))
        dt = np.abs(ts - ts[ia])
        pos_cands = np.where((dt > 0.05) & (dt <= pos_dt_s))[0]
        neg_cands = np.where(dt >= neg_dt_s)[0]
        if pos_cands.size == 0 or neg_cands.size == 0:
            continue
        a_list.append(ia)
        p_list.append(int(rng.choice(pos_cands)))
        n_list.append(int(rng.choice(neg_cands)))
    return (
        np.asarray(a_list, dtype=np.int64),
        np.asarray(p_list, dtype=np.int64),
        np.asarray(n_list, dtype=np.int64),
    )


def train_channel_chart(
    chart_dir: str | Path,
    out_checkpoint: str | Path,
    *,
    epochs: int = 80,
    lr: float = 2e-3,
    triplet_weight: float = 0.35,
    triplet_margin: float = 0.06,
    velocity_weight: float = 0.25,
    max_plausible_speed_mps: float = 2.5,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train ``ChannelChartNet`` using anchors + temporal triplet + velocity-limit loss.

    Borrows ETH Zürich's ``NN_model.py`` instantaneous speed limit loss (penalizing
    physically impossible 2D jumps above ``max_plausible_speed_mps``) and
    ``ReduceLROnPlateau`` scheduler for smooth 2D Room 1 localization.
    """
    root = Path(chart_dir)
    anc_dir = root / "anchors"
    if not anc_dir.exists():
        raise FileNotFoundError("No anchors recorded yet. Tap at least 3 spots on the floorplan first.")

    ax_list, ay_list = [], []
    for f in sorted(anc_dir.glob("*.npz")):
        with np.load(f, allow_pickle=False) as d:
            fp = np.asarray(d["fingerprints"], dtype=np.float32)
            xy = np.asarray(d["xy"], dtype=np.float32)
            ax_list.append(fp)
            ay_list.append(np.repeat(xy[None, :], fp.shape[0], axis=0))

    if len(ax_list) < 3:
        raise ValueError(f"Need at least 3 anchor locations to pin 2D coordinates, found {len(ax_list)}")

    X_anc = np.concatenate(ax_list, axis=0)
    Y_anc = np.concatenate(ay_list, axis=0)

    # Optional unlabeled walk data for self-supervised temporal triplet + velocity-limit loss
    walk_fp_list, walk_ts_list = [], []
    w_dir = root / "walks"
    t_cursor = 0.0
    if w_dir.exists():
        for f in sorted(w_dir.glob("*.npz")):
            with np.load(f, allow_pickle=False) as d:
                fp = np.asarray(d["fingerprints"], dtype=np.float32)
                ts = np.asarray(d["timestamps_s"], dtype=np.float64)
                if fp.shape[0] >= 10:
                    ts_rel = ts - ts[0] + t_cursor
                    walk_fp_list.append(fp)
                    walk_ts_list.append(ts_rel)
                    t_cursor = float(ts_rel[-1]) + 30.0  # separate independent walks

    rng = np.random.default_rng(seed)
    dev = select_device(device)
    torch.manual_seed(seed)

    model = ChannelChartNet(in_dim=X_anc.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    mse = nn.MSELoss()

    X_anc_t = torch.from_numpy(X_anc).to(dev)
    Y_anc_t = torch.from_numpy(Y_anc).to(dev)

    # Calibrated Room 1 floorplan scale (normalized -> metres: 0.58 Y-span = 8.11 m -> ~14 m/unit)
    scale_m = torch.tensor([14.0, 14.0], dtype=torch.float32, device=dev)

    X_walk_t = None
    T_walk_t = None
    triplets = None
    if walk_fp_list:
        X_walk = np.concatenate(walk_fp_list, axis=0)
        T_walk = np.concatenate(walk_ts_list, axis=0)
        ia, ip, ineg = _sample_triplets(T_walk, rng)
        if ia.size > 0:
            X_walk_t = torch.from_numpy(X_walk).to(dev)
            T_walk_t = torch.from_numpy(T_walk.astype(np.float32)).to(dev)
            triplets = (
                torch.from_numpy(ia).to(dev),
                torch.from_numpy(ip).to(dev),
                torch.from_numpy(ineg).to(dev),
            )

    for _epoch in range(epochs):
        model.train()
        opt.zero_grad()
        pred_anc = model(X_anc_t)
        loss = mse(pred_anc, Y_anc_t)

        if X_walk_t is not None and triplets is not None:
            ia_t, ip_t, ineg_t = triplets
            z_a = model(X_walk_t[ia_t])
            z_p = model(X_walk_t[ip_t])
            z_n = model(X_walk_t[ineg_t])
            d_pos = torch.norm(z_a - z_p, dim=1)
            d_neg = torch.norm(z_a - z_n, dim=1)
            t_loss = torch.relu(d_pos - d_neg + triplet_margin).mean()
            loss = loss + triplet_weight * t_loss

            # ETH Zürich velocity-limit loss: penalize impossible jumps (> max_plausible_speed_mps)
            if T_walk_t is not None and X_walk_t.shape[0] >= 2:
                z_all = model(X_walk_t)
                dt_consec = T_walk_t[1:] - T_walk_t[:-1]
                valid = (dt_consec > 0.02) & (dt_consec < 5.0)
                if valid.any():
                    step_m = torch.norm((z_all[1:] - z_all[:-1])[valid] * scale_m, dim=1)
                    speed_mps = step_m / dt_consec[valid]
                    v_loss = torch.relu(speed_mps - max_plausible_speed_mps).mean()
                    loss = loss + velocity_weight * v_loss

        loss.backward()
        opt.step()
        sched.step(float(loss.item()))

    model.eval()
    with torch.no_grad():
        err = torch.norm(model(X_anc_t) - Y_anc_t, dim=1).mean().item()

    out_path = Path(out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "in_dim": int(X_anc.shape[1]),
            "link_macs": list(CHART_LINK_MACS),
            "num_anchors": len(ax_list),
            "anchor_frames": int(X_anc.shape[0]),
            "walk_frames": int(X_walk_t.shape[0]) if X_walk_t is not None else 0,
            "mean_anchor_err": round(float(err), 4),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        out_path,
    )
    return {
        "checkpoint": str(out_path),
        "device": str(dev),
        "num_anchors": len(ax_list),
        "anchor_frames": int(X_anc.shape[0]),
        "walk_frames": int(X_walk_t.shape[0]) if X_walk_t is not None else 0,
        "mean_anchor_err": round(float(err), 4),
    }


class LiveChannelCharter:
    """Fast real-time 2D Room 1 position estimator from live multi-link CSI."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.path = Path(checkpoint_path)
        self.device = select_device(device)
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
        self.in_dim = int(ckpt.get("in_dim", FINGERPRINT_DIM))
        self.num_anchors = int(ckpt.get("num_anchors", 0))
        self.mean_anchor_err = float(ckpt.get("mean_anchor_err", 0.0))
        self.model = ChannelChartNet(in_dim=self.in_dim)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self._ema_xy: np.ndarray | None = None

    @torch.no_grad()
    def predict(self, fingerprint: np.ndarray, *, smooth_alpha: float = 0.35) -> tuple[float, float]:
        x = torch.from_numpy(np.asarray(fingerprint, dtype=np.float32))[None, :].to(self.device)
        xy = self.model(x)[0].cpu().numpy()
        if self._ema_xy is None:
            self._ema_xy = xy.copy()
        else:
            self._ema_xy = (1.0 - smooth_alpha) * self._ema_xy + smooth_alpha * xy
        return round(float(self._ema_xy[0]), 4), round(float(self._ema_xy[1]), 4)
