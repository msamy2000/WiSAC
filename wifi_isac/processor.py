"""Wi-Fi CSI processing pipeline built directly on aerial_isac.sensing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from aerial_isac.sensing import corrections, peak, rangedoppler, tracking

from .config import WifiCsiConfig
from .features import extract_micro_doppler_features
from .sources import CsiStream


@dataclass
class CpiDetection:
    """Detected peaks and tracked state for one Coherent Processing Interval."""

    time_s: float
    rd_power_db: np.ndarray  # (D, R_keep)
    peak_path_length_m: float | None
    peak_range_rate_mps: float | None
    peak_snr_db: float | None
    tracked_range_rate_mps: float | None
    tracked_path_length_m: float | None
    num_cfar_peaks: int
    confirmed_lock: bool = False
    presence_score_db: float = 0.0
    static_presence: bool = False
    md_features: dict[str, float] | None = None
    cfr_power_db: np.ndarray | None = None  # (SC,) mean CFR power across CPI in dB
    cfr_avg_db: float = 0.0


@dataclass
class PipelineResult:
    """Outputs of running WifiIsacProcessor over a CsiStream."""

    config: WifiCsiConfig
    path_length_m: np.ndarray
    range_rate_mps: np.ndarray
    detections: list[CpiDetection]
    doppler_spectrogram_db: np.ndarray  # (N_cpi, D)


class WifiIsacProcessor:
    """Runs aerial_isac.sensing DSP, CFAR, and 1D Kalman tracking on Wi-Fi CSI."""

    def __init__(self, cfg: WifiCsiConfig) -> None:
        self.cfg = cfg
        self.range_keep, self.path_length_m, self.range_rate_mps = cfg.compute_axes()
        self._cfar_factor = peak.ca_cfar_threshold_factor(
            guard_cells=cfg.cfar_guard,
            training_cells=cfg.cfar_train,
            pfa=cfg.cfar_pfa,
            n_integrated=cfg.n_antennas,
        )
        self._kf_vel = tracking.KalmanPeak1D(
            process_noise=15.0,
            meas_noise=0.10,
            gate_sigma=5.0,
        )
        self._kf_range = tracking.KalmanPeak1D(
            process_noise=4.0,
            meas_noise=max(1.0, cfg.range_resolution_m * 0.5),
            gate_sigma=5.0,
        )
        self._last_time_s: float | None = None
        self._missed_cpis: int = 0
        self._max_coast_cpis: int = 5
        # 1. M-of-N track confirmation (3 hits in 5 CPIs to lock, 5 misses to drop)
        self._confirm_window: deque[int] = deque(maxlen=5)
        self._confirm_required: int = 3
        self._confirmed_lock: bool = False
        # 2. Learned empty-room static clutter baseline (for stationary presence)
        self._bg_profile: np.ndarray | None = None
        self._bg_frames: int = 0
        self._bg_alpha: float = 0.05
        self._presence_thresh_db: float = 6.0

    def process_cpi(
        self,
        window_csi: np.ndarray,
        time_s: float,
        *,
        timestamps_s: np.ndarray | None = None,
    ) -> CpiDetection:
        """Process one CPI window of shape ``(W, A, SC)`` complex64."""
        cfg = self.cfg
        if window_csi.ndim != 3:
            raise ValueError(f"Expected (W, A, SC), got {window_csi.shape}")

        csi_win = window_csi.astype(np.complex64, copy=True)

        # Capture raw per-subcarrier CFR power (dB) before L2 normalization for RF Lab inspection
        raw_sc_pow = np.mean(np.abs(csi_win) ** 2, axis=(0, 1)).astype(np.float64)
        cfr_power_db = (10.0 * np.log10(raw_sc_pow + 1e-12)).astype(np.float32)
        cfr_avg_db = float(10.0 * np.log10(float(np.mean(raw_sc_pow)) + 1e-12))

        # 0. Per-packet L2 power normalization to cancel ESP32-C6 AGC gain steps
        if cfg.normalize_packet_power:
            norms = np.linalg.norm(csi_win, axis=-1, keepdims=True)
            csi_win = csi_win / np.maximum(norms, 1e-6)

        # Build exact non-uniform slow-time indices (in nominal packet units) for
        # NUDFT Doppler evaluation when Wi-Fi packet arrival times have CSMA jitter.
        slow_time_idx: np.ndarray | None = None
        if cfg.use_nudft_timestamps and timestamps_s is not None and len(timestamps_s) == csi_win.shape[0]:
            ts_arr = np.asarray(timestamps_s, dtype=np.float64)
            dt_span = float(ts_arr[-1] - ts_arr[0])
            if np.all(np.isfinite(ts_arr)) and 0.05 < dt_span < 10.0 and np.all(np.diff(ts_arr) >= 0.0):
                slow_time_idx = (ts_arr - ts_arr[0]) * cfg.packet_rate_hz

        # 1. Inter-packet phase & CFO stitching (aerial_isac.sensing.corrections)
        comp = corrections.apply_phase_compensation(
            csi_win,
            mode=cfg.phase_comp_mode,
            fft_delay=cfg.fft_size_delay,
            range_keep=self.range_keep,
            zero_doppler_anchor=cfg.zero_doppler_anchor,
        )

        # 2. Per-antenna Range-Doppler + non-coherent power combining (aerial_isac.sensing.rangedoppler)
        n_ant = comp.shape[1]
        rd_power_full = np.zeros(
            (cfg.fft_size_doppler, cfg.fft_size_delay), dtype=np.float64
        )
        for a in range(n_ant):
            rd_mag = rangedoppler.compute_rd(
                comp[:, a, :],
                fft_size_delay=cfg.fft_size_delay,
                fft_size_doppler=cfg.fft_size_doppler,
                clutter=cfg.clutter_method,
                svd_num_clutter=cfg.svd_num_clutter,
                slow_time_window=cfg.slow_time_window,
                slow_time_idx=slow_time_idx,
            )
            rd_f64 = rd_mag.astype(np.float64)
            rd_power_full += rd_f64 * rd_f64

        rd_power = rd_power_full[:, self.range_keep]
        rd_power_db = 10.0 * np.log10(rd_power + 1e-12)

        # 3. 2D CA-CFAR on full cyclic map (so near-range bins keep valid training
        # windows), then crop to range_keep + local maximum NMS + sub-bin refinement.
        det_mask_full, noise_est_full = peak.ca_cfar(
            rd_power_full,
            guard_cells=cfg.cfar_guard,
            training_cells=cfg.cfar_train,
            threshold_factor=self._cfar_factor,
            wrap=(True, True),
        )
        det_mask = det_mask_full[:, self.range_keep]
        noise_est = noise_est_full[:, self.range_keep]

        # Exclude the zero-Doppler clutter notch
        notch_mask = np.abs(self.range_rate_mps) >= cfg.min_doppler_mps
        det_mask &= notch_mask[:, None]

        masked_spec = np.where(det_mask, rd_power, -np.inf)
        peaks_mask = det_mask & peak.local_maximum_mask(
            masked_spec,
            size=cfg.nms_size,
            wrap=(True, False),
        )
        peak_coords = np.argwhere(peaks_mask)

        peak_pl: float | None = None
        peak_rr: float | None = None
        peak_snr_db: float | None = None

        if peak_coords.shape[0] > 0:
            # Pick strongest peak in the CPI
            peak_vals = rd_power[peak_coords[:, 0], peak_coords[:, 1]]
            best_idx = int(np.argmax(peak_vals))
            best_coord = peak_coords[best_idx : best_idx + 1]

            refined, _ = peak.parabolic_refine(
                rd_power,
                best_coord,
            )
            d_ref = float(refined[0, 0])
            r_ref = float(refined[0, 1])

            d_grid = np.arange(self.range_rate_mps.size, dtype=np.float64)
            r_grid = np.arange(self.path_length_m.size, dtype=np.float64)
            peak_rr = float(np.interp(d_ref, d_grid, self.range_rate_mps))
            peak_pl = float(np.interp(r_ref, r_grid, self.path_length_m))

            n_est = float(noise_est[best_coord[0, 0], best_coord[0, 1]])
            peak_snr_db = float(10.0 * np.log10((peak_vals[best_idx] + 1e-12) / (n_est + 1e-12)))

        # 4. Causal 1D Kalman tracking + M-of-N confirmation (3/5 hits to lock)
        dt = (
            cfg.cpi_stride / cfg.packet_rate_hz
            if self._last_time_s is None
            else max(1e-3, time_s - self._last_time_s)
        )
        self._last_time_s = time_s

        has_hit = 1 if peak_rr is not None else 0
        self._confirm_window.append(has_hit)

        if peak_rr is None:
            self._missed_cpis += 1
            if self._missed_cpis > self._max_coast_cpis:
                self._kf_vel = tracking.KalmanPeak1D(
                    process_noise=15.0, meas_noise=0.10, gate_sigma=5.0
                )
                self._kf_range = tracking.KalmanPeak1D(
                    process_noise=4.0,
                    meas_noise=max(1.0, cfg.range_resolution_m * 0.5),
                    gate_sigma=5.0,
                )
                tracked_rr = None
                tracked_pl = None
                self._confirmed_lock = False
            else:
                tracked_rr = self._kf_vel.step(None, dt=dt)
                tracked_pl = self._kf_range.step(None, dt=dt)
        else:
            self._missed_cpis = 0
            tracked_rr = self._kf_vel.step(peak_rr, dt=dt)
            tracked_pl = self._kf_range.step(peak_pl, dt=dt)
            if sum(self._confirm_window) >= self._confirm_required:
                self._confirmed_lock = True

        # 5. Learned empty-room background profile for stationary presence detection
        amp_profile = np.mean(np.abs(csi_win), axis=(0, 1)).astype(np.float64)
        amp_norm = float(np.linalg.norm(amp_profile)) + 1e-9
        amp_profile = amp_profile / amp_norm

        presence_score_db = 0.0
        static_presence = False
        if self._bg_profile is None or self._bg_profile.shape != amp_profile.shape:
            self._bg_profile = amp_profile.copy()
            self._bg_frames = 1
        else:
            diff_ratio = float(np.linalg.norm(amp_profile - self._bg_profile))
            # Convert normalized amplitude deviation to dB relative to ~0.05 quiet floor
            presence_score_db = float(20.0 * np.log10((diff_ratio + 1e-6) / 0.05))
            presence_score_db = max(0.0, presence_score_db)
            if self._bg_frames >= 8 and presence_score_db >= self._presence_thresh_db:
                static_presence = True
            # Slowly adapt empty-room baseline only when quiet & no presence shift
            if not has_hit and not self._confirmed_lock and not static_presence:
                self._bg_profile = (1.0 - self._bg_alpha) * self._bg_profile + self._bg_alpha * amp_profile
                self._bg_frames += 1
            elif self._bg_frames < 8 and not has_hit:
                self._bg_profile = (1.0 - 0.25) * self._bg_profile + 0.25 * amp_profile
                self._bg_frames += 1

        # 6. Lightweight micro-Doppler physics features
        md_features = extract_micro_doppler_features(
            rd_power_db,
            self.range_rate_mps,
            presence_db=presence_score_db,
        )

        return CpiDetection(
            time_s=time_s,
            rd_power_db=rd_power_db.astype(np.float32),
            peak_path_length_m=peak_pl,
            peak_range_rate_mps=peak_rr,
            peak_snr_db=peak_snr_db,
            tracked_range_rate_mps=tracked_rr,
            tracked_path_length_m=tracked_pl,
            num_cfar_peaks=int(peak_coords.shape[0]),
            confirmed_lock=self._confirmed_lock,
            presence_score_db=round(presence_score_db, 2),
            static_presence=static_presence,
            md_features=md_features,
            cfr_power_db=cfr_power_db,
            cfr_avg_db=round(cfr_avg_db, 2),
        )

    def process_stream(self, stream: CsiStream) -> PipelineResult:
        """Slide CPI windows over a full ``CsiStream``."""
        csi = stream.csi
        ts = stream.timestamps_s
        W = self.cfg.cpi_packets
        S = self.cfg.cpi_stride
        if csi.shape[0] < W:
            raise ValueError(
                f"Stream has {csi.shape[0]} packets, fewer than cpi_packets={W}"
            )

        detections: list[CpiDetection] = []
        doppler_slices: list[np.ndarray] = []

        for start in range(0, csi.shape[0] - W + 1, S):
            end = start + W
            mid_t = 0.5 * (float(ts[start]) + float(ts[end - 1]))
            det = self.process_cpi(csi[start:end], time_s=mid_t, timestamps_s=ts[start:end])
            detections.append(det)
            # Collapse range by max power to build Doppler-vs-time spectrogram
            doppler_slices.append(np.max(det.rd_power_db, axis=1))

        return PipelineResult(
            config=self.cfg,
            path_length_m=self.path_length_m,
            range_rate_mps=self.range_rate_mps,
            detections=detections,
            doppler_spectrogram_db=np.stack(doppler_slices, axis=0),
        )
