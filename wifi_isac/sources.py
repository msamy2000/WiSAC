"""CSI input sources: synthetic Wi-Fi OFDM, Espressif esp-csi, and PicoScenes."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from aerial_isac.sensing.const import SPEED_OF_LIGHT

from .config import WifiCsiConfig

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")


@dataclass
class CsiStream:
    """Uniformly formatted Wi-Fi CSI stream matching aerial_isac.sensing layout.

    Attributes
    ----------
    csi : np.ndarray
        Complex channel frequency response of shape ``(T, A, SC)`` (complex64).
    timestamps_s : np.ndarray
        Monotonic packet timestamps in seconds of shape ``(T,)`` (float64).
    metadata : dict
        Optional metadata (source type, MAC, preset, etc.).
    ground_truth : dict | None
        Optional synthetic ground truth (``path_length_m``, ``range_rate_mps``).
    """

    csi: np.ndarray
    timestamps_s: np.ndarray
    metadata: dict
    ground_truth: dict | None = None


@dataclass(frozen=True)
class SyntheticTarget:
    """A moving scatterer in bistatic path-length / range-rate coordinates."""

    initial_path_length_m: float = 12.0
    velocity_mps: float = 1.6
    oscillation_amp_mps: float = 0.0
    oscillation_freq_hz: float = 0.25
    echo_amplitude: float = 0.06

    def state_at(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(path_length_m(t), range_rate_mps(t))``."""
        if self.oscillation_amp_mps == 0.0:
            rr = np.full_like(t_s, self.velocity_mps, dtype=np.float64)
            pl = self.initial_path_length_m + self.velocity_mps * t_s
            return pl, rr
        w = 2.0 * np.pi * self.oscillation_freq_hz
        rr = self.velocity_mps + self.oscillation_amp_mps * np.cos(w * t_s)
        pl = (
            self.initial_path_length_m
            + self.velocity_mps * t_s
            + (self.oscillation_amp_mps / w) * np.sin(w * t_s)
        )
        return pl, rr


def generate_synthetic_wifi_csi(
    cfg: WifiCsiConfig,
    *,
    duration_s: float = 6.0,
    targets: list[SyntheticTarget] | None = None,
    snr_db: float = 25.0,
    phase_jump_std_rad: float = 1.0,
    cfo_hz: float = 12.0,
    seed: int = 42,
) -> CsiStream:
    """Generate realistic multi-antenna Wi-Fi OFDM CSI with clutter and RF drift.

    Includes:
    - Strong static LOS path + static room multipath clutter.
    - Moving target echo(es) with true delay-frequency slope and Doppler phase.
    - Inter-packet random oscillator phase jumps + linear CFO ramp (shared across
      RX antennas, mirroring a real 2x2 AX211 or 1x1 ESP32 receiver).
    - Complex AWGN set by ``snr_db`` relative to the LOS amplitude.
    """
    rng = np.random.default_rng(seed)
    n_packets = int(round(duration_s * cfg.packet_rate_hz))
    t_s = np.arange(n_packets, dtype=np.float64) / cfg.packet_rate_hz

    sc_idx = np.arange(cfg.n_subcarriers, dtype=np.float64) - (cfg.n_subcarriers // 2)
    f_bb = sc_idx * cfg.subcarrier_spacing_hz  # centered baseband frequencies (Hz)
    fc = cfg.carrier_freq_hz

    # Static LOS + 3 static room reflectors (fixed per-antenna phase offsets)
    static_paths_m = [3.5, 8.2, 14.7, 21.3]
    static_amps = [1.0, 0.35, 0.18, 0.10]
    ant_phases = rng.uniform(-np.pi, np.pi, size=(cfg.n_antennas, len(static_paths_m)))

    h_static = np.zeros((cfg.n_antennas, cfg.n_subcarriers), dtype=np.complex128)
    for k, (L_s, amp) in enumerate(zip(static_paths_m, static_amps, strict=True)):
        tau = L_s / SPEED_OF_LIGHT
        freq_resp = np.exp(-2j * np.pi * f_bb * tau)  # (SC,)
        for a in range(cfg.n_antennas):
            h_static[a] += amp * np.exp(1j * ant_phases[a, k]) * freq_resp

    # Broadcast static channel across slow time: (T, A, SC)
    csi = np.broadcast_to(h_static[None, :, :], (n_packets, cfg.n_antennas, cfg.n_subcarriers)).copy()

    if targets is None:
        targets = [
            SyntheticTarget(
                initial_path_length_m=11.0,
                velocity_mps=0.0,
                oscillation_amp_mps=1.8,
                oscillation_freq_hz=0.22,
                echo_amplitude=0.08,
            )
        ]

    gt_pl_list: list[np.ndarray] = []
    gt_rr_list: list[np.ndarray] = []

    for tgt in targets:
        pl_t, rr_t = tgt.state_at(t_s)
        gt_pl_list.append(pl_t)
        gt_rr_list.append(rr_t)
        tau_t = pl_t / SPEED_OF_LIGHT  # (T,)
        # Carrier phase + baseband delay slope
        carrier_phase = np.exp(-2j * np.pi * fc * tau_t)  # (T,)
        delay_phase = np.exp(-2j * np.pi * np.outer(tau_t, f_bb))  # (T, SC)
        tgt_ant_phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(cfg.n_antennas,)))
        for a in range(cfg.n_antennas):
            csi[:, a, :] += (
                tgt.echo_amplitude * tgt_ant_phase[a] * carrier_phase[:, None] * delay_phase
            )

    # Receiver AWGN relative to unit LOS amplitude
    noise_std = 10.0 ** (-snr_db / 20.0) / np.sqrt(2.0)
    noise = noise_std * (
        rng.standard_normal(csi.shape) + 1j * rng.standard_normal(csi.shape)
    )
    csi += noise

    # Common inter-packet phase jumps + residual CFO ramp (shared across antennas)
    phi_cfo = 2.0 * np.pi * cfo_hz * t_s
    phi_jump = rng.normal(0.0, phase_jump_std_rad, size=n_packets)
    rotator = np.exp(1j * (phi_cfo + phi_jump))
    csi *= rotator[:, None, None]

    gt = {
        "timestamps_s": t_s,
        "path_length_m": gt_pl_list[0] if gt_pl_list else np.zeros(n_packets),
        "range_rate_mps": gt_rr_list[0] if gt_rr_list else np.zeros(n_packets),
        "all_targets_path_length_m": gt_pl_list,
        "all_targets_range_rate_mps": gt_rr_list,
    }
    return CsiStream(
        csi=csi.astype(np.complex64),
        timestamps_s=t_s,
        metadata={"source": "synthetic", "preset": cfg.name},
        ground_truth=gt,
    )


def parse_esp_csi_line(
    line: str,
    *,
    expected_mac: str | None = None,
) -> tuple[float, str, np.ndarray] | None:
    """Parse one Espressif ``esp-csi`` ``CSI_DATA,...`` log line.

    Espressif encodes CSI subcarriers as interleaved ``[imag_0, real_0, imag_1, real_1, ...]``
    signed 8-bit integers inside square brackets at the end of the CSV row.

    Returns ``(timestamp_s, mac, csi_1d)`` with ``csi_1d`` of shape ``(SC,)``
    (complex64), or ``None`` if the line is not a valid matching ``CSI_DATA`` row.
    """
    if not line or "CSI_DATA" not in line:
        return None
    bracket_match = _BRACKET_RE.search(line)
    if bracket_match is None:
        return None

    prefix = line[: bracket_match.start()].rstrip(', "')
    fields = next(csv.reader([prefix]))
    if len(fields) < 4 or fields[0].strip() != "CSI_DATA":
        return None

    mac = fields[2].strip().lower()
    if expected_mac is not None and mac != expected_mac.strip().lower():
        return None

    # Timestamp is in microseconds:
    # - ESP32/S3 24-column format: local_timestamp at index 19 (or 18)
    # - ESP32-C6 15-column format: local_timestamp at index 9
    # Fall back to sequence number at index 1 if absent.
    ts_s = 0.0
    if len(fields) >= 20:
        cand_indices = (19, 18, 1)
    elif len(fields) >= 12:
        cand_indices = (9, 1)
    else:
        cand_indices = (1,)
    for idx in cand_indices:
        if idx < len(fields):
            try:
                val = float(fields[idx])
                ts_s = val * 1e-6 if idx >= 9 else val
                break
            except ValueError:
                continue

    raw_nums = bracket_match.group(1).replace(",", " ").split()
    if len(raw_nums) < 4 or len(raw_nums) % 2 != 0:
        return None
    vals = np.array([int(x) for x in raw_nums], dtype=np.float32)
    # esp-csi ordering: [imag, real, imag, real, ...]
    imag = vals[0::2]
    real = vals[1::2]
    csi = (real + 1j * imag).astype(np.complex64)
    return ts_s, mac, csi


def load_esp_csi_csv(
    path: str | Path,
    *,
    expected_mac: str | None = None,
    packet_rate_hz: float | None = None,
) -> CsiStream:
    """Load an Espressif ``esp-csi`` CSV/log capture into a ``CsiStream``."""
    timestamps: list[float] = []
    vectors: list[np.ndarray] = []
    target_len: int | None = None

    with Path(path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = parse_esp_csi_line(line, expected_mac=expected_mac)
            if parsed is None:
                continue
            ts_s, _mac, vec = parsed
            if target_len is None:
                target_len = vec.shape[0]
            if vec.shape[0] != target_len:
                continue
            timestamps.append(ts_s)
            vectors.append(vec)

    if not vectors:
        raise ValueError(f"No valid CSI_DATA rows found in {path}")

    csi = np.stack(vectors, axis=0)[:, None, :]  # (T, 1, SC)
    ts = np.asarray(timestamps, dtype=np.float64)
    if packet_rate_hz is not None and (ts.size < 2 or np.allclose(np.diff(ts), 0.0)):
        ts = np.arange(csi.shape[0], dtype=np.float64) / packet_rate_hz
    else:
        ts = ts - ts[0]
    return CsiStream(
        csi=csi.astype(np.complex64),
        timestamps_s=ts,
        metadata={"source": "esp_csi_csv", "path": str(path), "mac": expected_mac},
    )


def iter_esp_csi_serial(
    port: str,
    *,
    baudrate: int = 921600,
    expected_mac: str | None = None,
    timeout_s: float = 1.0,
) -> Iterator[tuple[float, str, np.ndarray]]:
    """Yield parsed ``(timestamp_s, mac, csi_1d)`` packets from an ESP32-S3 USB port."""
    import serial  # lazy import so offline use doesn't require serial hardware

    with serial.Serial(port, baudrate=baudrate, timeout=timeout_s) as ser:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            parsed = parse_esp_csi_line(line, expected_mac=expected_mac)
            if parsed is not None:
                yield parsed


def load_picoscenes_file(path: str | Path) -> CsiStream:
    """Load a PicoScenes capture exported as ``.npz`` (or ``.csi`` if picoscenes is installed).

    Expected ``.npz`` keys:
    - ``csi``: complex array of shape ``(T, A, SC)`` or ``(T, SC)``
    - ``timestamps_s`` (optional): float64 array of shape ``(T,)``
    """
    p = Path(path)
    if p.suffix.lower() == ".npz":
        data = np.load(p, allow_pickle=False)
        csi = np.asarray(data["csi"], dtype=np.complex64)
        if csi.ndim == 2:
            csi = csi[:, None, :]
        if csi.ndim != 3:
            raise ValueError(f"Expected csi shape (T, A, SC) or (T, SC), got {csi.shape}")
        if "timestamps_s" in data:
            ts = np.asarray(data["timestamps_s"], dtype=np.float64)
            ts = ts - ts[0]
        else:
            ts = np.arange(csi.shape[0], dtype=np.float64)
        return CsiStream(
            csi=csi,
            timestamps_s=ts,
            metadata={"source": "picoscenes_npz", "path": str(p)},
        )

    if p.suffix.lower() == ".csi":
        try:
            from picoscenes import Picoscenes  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading raw .csi files requires the PicoScenes Python Toolbox (`picoscenes`). "
                "Export to .npz on your Ubuntu AX211 host or install picoscenes."
            ) from exc

        frames = Picoscenes(str(p))
        mats: list[np.ndarray] = []
        ts_list: list[float] = []
        for frame in frames.raw:
            csi_dict = frame.get("CSI")
            if not csi_dict or "CSI" not in csi_dict:
                continue
            mat = np.asarray(csi_dict["CSI"], dtype=np.complex64)
            # PicoScenes CSI shape is typically (n_tones, n_sts, n_rx) or (n_rx, n_tones)
            if mat.ndim == 3:
                # Take first spatial stream -> (n_rx, n_tones)
                mat = mat[:, 0, :].T
            elif mat.ndim == 2 and mat.shape[0] > mat.shape[1]:
                mat = mat.T
            mats.append(mat)
            rx_basic = frame.get("RxSBasic", {})
            ts_list.append(float(rx_basic.get("timestamp", len(ts_list))) * 1e-6)
        if not mats:
            raise ValueError(f"No CSI frames found in {p}")
        csi = np.stack(mats, axis=0)
        ts = np.asarray(ts_list, dtype=np.float64)
        ts = ts - ts[0]
        return CsiStream(
            csi=csi,
            timestamps_s=ts,
            metadata={"source": "picoscenes_csi", "path": str(p)},
        )

    raise ValueError(f"Unsupported PicoScenes file suffix: {p.suffix} (use .npz or .csi)")
