"""Lightweight micro-Doppler physics feature extractor & few-shot classifier.

Inspired by micro-Doppler spectral descriptors (spread, sideband energy ratio,
spectral entropy, cepstral gait/periodic prominence, peak-to-noise ratio) and
static background deviation, adapted for 2.4 GHz Wi-Fi CSI (~100 Hz slow-time).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "md_spread_mps",
    "sideband_db",
    "spectral_entropy",
    "cepstral_prominence",
    "peak_to_noise_db",
    "presence_db",
)


def extract_micro_doppler_features(
    rd_power_db: np.ndarray,
    range_rate_mps: np.ndarray,
    *,
    presence_db: float = 0.0,
    core_vel_mps: float = 0.60,
) -> dict[str, float]:
    """Extract 6 interpretable micro-Doppler physics features from a 2D RD map (dB).

    Parameters
    ----------
    rd_power_db:
        2D Range-Doppler power map in dB of shape ``(D, R)``.
    range_rate_mps:
        1D velocity axis (m/s) of length ``D``.
    presence_db:
        Static background deviation (dB) from the learned clutter map.
    core_vel_mps:
        Boundary (m/s) separating low-velocity core from sideband micro-Doppler.
    """
    rd_db = np.asarray(rd_power_db, dtype=np.float64)
    vel = np.asarray(range_rate_mps, dtype=np.float64)
    if rd_db.ndim != 2 or rd_db.shape[0] != vel.size:
        return {k: 0.0 for k in FEATURE_NAMES}

    # Collapse range via max-hold to obtain 1D Doppler power spectrum (linear)
    dop_db = np.max(rd_db, axis=1)
    # Shift by max for numerical stability before exp10
    dop_rel = dop_db - float(np.max(dop_db))
    P = np.power(10.0, dop_rel / 10.0)
    eps = 1e-12

    Pn = float(np.median(P))
    Ps = np.clip(P - Pn, 0.0, None)
    tot = float(np.sum(Ps)) + eps

    # 1. Energy-weighted Doppler spread (m/s) around peak velocity
    v_pk = float(vel[int(np.argmax(P))])
    dv = vel - v_pk
    md_spread_mps = float(np.sqrt(np.sum((dv ** 2) * Ps) / tot))

    # 2. Sideband-to-core energy ratio (dB): high for walking/running/limbs
    core_mask = np.abs(vel) <= core_vel_mps
    side_pow = float(np.sum(Ps[~core_mask])) + eps
    core_pow = float(np.sum(Ps[core_mask])) + eps
    sideband_db = float(10.0 * np.log10(side_pow / core_pow))

    # 3. Normalized spectral entropy in [0, 1]
    p_dist = P / (float(np.sum(P)) + eps)
    spectral_entropy = float(-np.sum(p_dist * np.log(p_dist + eps)) / max(np.log(len(P)), 1e-6))

    # 4. Cepstral prominence: periodic gait / swinging harmonic structure
    log_p = np.log(P + eps)
    cep = np.abs(np.fft.ifft(log_p))
    q0 = 2
    q1 = max(q0 + 1, len(P) // 2 - 1)
    cq = cep[q0:q1]
    cepstral_prominence = float(np.max(cq) / (float(np.median(cq)) + eps)) if cq.size else 1.0

    # 5. Peak-to-noise ratio (dB)
    peak_to_noise_db = float(10.0 * np.log10((float(np.max(P)) + eps) / (Pn + eps)))

    return {
        "md_spread_mps": round(md_spread_mps, 3),
        "sideband_db": round(sideband_db, 2),
        "spectral_entropy": round(spectral_entropy, 3),
        "cepstral_prominence": round(cepstral_prominence, 3),
        "peak_to_noise_db": round(peak_to_noise_db, 2),
        "presence_db": round(float(presence_db), 2),
    }


def feature_dict_to_vector(feat: dict[str, float]) -> np.ndarray:
    """Convert feature dict into a fixed-order float32 vector."""
    return np.asarray([float(feat.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float32)


class PhysicsActivityClassifier:
    """Zero-dependency few-shot classifier over the 6 micro-Doppler physics features.

    Uses z-score standardization + class-wise diagonal-covariance Gaussian
    log-likelihood (equivalent to a calibrated Mahalanobis / RBF classifier),
    which works reliably even with 1-2 short 15 s clips per class.
    """

    def __init__(self) -> None:
        self.classes: list[str] = []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.centroids: np.ndarray | None = None  # (C, F)
        self.class_vars: np.ndarray | None = None  # (C, F)

    def fit(self, X: np.ndarray, y: np.ndarray, classes: list[str]) -> dict[str, Any]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected X shape (N, {len(FEATURE_NAMES)}), got {X_arr.shape}")
        if len(classes) < 2:
            raise ValueError("Need at least 2 classes to fit PhysicsActivityClassifier")

        self.classes = list(classes)
        self.mean = np.mean(X_arr, axis=0)
        self.std = np.maximum(np.std(X_arr, axis=0), 1e-4)
        Xz = (X_arr - self.mean) / self.std

        centroids = []
        class_vars = []
        for c in range(len(self.classes)):
            Xc = Xz[y_arr == c]
            if Xc.shape[0] == 0:
                centroids.append(np.zeros(len(FEATURE_NAMES), dtype=np.float64))
                class_vars.append(np.ones(len(FEATURE_NAMES), dtype=np.float64))
            else:
                centroids.append(np.mean(Xc, axis=0))
                class_vars.append(np.maximum(np.var(Xc, axis=0), 0.25))

        self.centroids = np.stack(centroids, axis=0)
        self.class_vars = np.stack(class_vars, axis=0)

        # Training accuracy check
        preds = [self.predict_vector(row)[0] for row in X_arr]
        acc = float(np.mean([preds[i] == self.classes[int(y_arr[i])] for i in range(len(y_arr))]))
        return {"classes": self.classes, "num_samples": int(X_arr.shape[0]), "train_acc": round(acc, 4)}

    def predict_vector(self, x: np.ndarray) -> tuple[str, float]:
        if self.mean is None or self.std is None or self.centroids is None or self.class_vars is None:
            raise RuntimeError("PhysicsActivityClassifier is not fitted")
        xz = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        # Negative Mahalanobis distance / 2 -> softmax probabilities
        diff = xz[None, :] - self.centroids
        d2 = np.sum((diff ** 2) / self.class_vars, axis=1)
        logits = -0.5 * d2
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs)) + 1e-12
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])

    def predict(self, feat: dict[str, float]) -> tuple[str, float]:
        return self.predict_vector(feature_dict_to_vector(feat))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classes": self.classes,
            "feature_names": list(FEATURE_NAMES),
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
            "centroids": self.centroids.tolist() if self.centroids is not None else [],
            "class_vars": self.class_vars.tolist() if self.class_vars is not None else [],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PhysicsActivityClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls()
        obj.classes = list(data["classes"])
        obj.mean = np.asarray(data["mean"], dtype=np.float64)
        obj.std = np.asarray(data["std"], dtype=np.float64)
        obj.centroids = np.asarray(data["centroids"], dtype=np.float64)
        obj.class_vars = np.asarray(data["class_vars"], dtype=np.float64)
        return obj
