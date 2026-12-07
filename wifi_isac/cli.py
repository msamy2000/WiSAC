"""Command-line interface for the Wi-Fi CSI -> aerial_isac.sensing pipeline."""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import PRESETS, get_preset  # noqa: E402
from .dashboard import run_dashboard  # noqa: E402
from .processor import PipelineResult, WifiIsacProcessor  # noqa: E402
from .sources import (  # noqa: E402
    CsiStream,
    generate_synthetic_wifi_csi,
    iter_esp_csi_serial,
    load_esp_csi_csv,
    load_picoscenes_file,
)


def _save_plots(result: PipelineResult, out_dir: Path, ground_truth: dict | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    times = np.array([d.time_s for d in result.detections], dtype=np.float64)
    raw_rr = np.array(
        [np.nan if d.peak_range_rate_mps is None else d.peak_range_rate_mps for d in result.detections],
        dtype=np.float64,
    )
    trk_rr = np.array(
        [np.nan if d.tracked_range_rate_mps is None else d.tracked_range_rate_mps for d in result.detections],
        dtype=np.float64,
    )

    # Pick a high-SNR CPI for the Range-Doppler snapshot
    snrs = [(-1e9 if d.peak_snr_db is None else d.peak_snr_db) for d in result.detections]
    best_cpi = int(np.argmax(snrs))
    rd_db = result.detections[best_cpi].rd_power_db
    vmax = float(np.max(rd_db))
    vmin = vmax - 35.0

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    # Panel 1: Range-Doppler snapshot
    ax = axes[0]
    im0 = ax.imshow(
        rd_db,
        aspect="auto",
        origin="lower",
        extent=[
            result.path_length_m[0],
            result.path_length_m[-1],
            result.range_rate_mps[0],
            result.range_rate_mps[-1],
        ],
        vmin=vmin,
        vmax=vmax,
        cmap="inferno",
    )
    d_best = result.detections[best_cpi]
    if d_best.peak_path_length_m is not None and d_best.peak_range_rate_mps is not None:
        ax.plot(
            d_best.peak_path_length_m,
            d_best.peak_range_rate_mps,
            "co",
            markersize=8,
            fillstyle="none",
            markeredgewidth=2,
            label="CFAR peak",
        )
        ax.legend(loc="upper right")
    ax.set_title(f"Range-Doppler ({result.config.name}, t={d_best.time_s:.2f}s)")
    ax.set_xlabel("Bistatic path length (m)")
    ax.set_ylabel("Range rate (m/s)")
    fig.colorbar(im0, ax=ax, label="Power (dB)")

    # Panel 2: Doppler-vs-time spectrogram
    ax = axes[1]
    spec = result.doppler_spectrogram_db.T  # (D, N_cpi)
    smax = float(np.max(spec))
    im1 = ax.imshow(
        spec,
        aspect="auto",
        origin="lower",
        extent=[times[0], times[-1], result.range_rate_mps[0], result.range_rate_mps[-1]],
        vmin=smax - 30.0,
        vmax=smax,
        cmap="viridis",
    )
    ax.plot(times, trk_rr, "w-", linewidth=1.6, label="Kalman track")
    ax.set_title("Doppler Spectrogram (max over range)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range rate (m/s)")
    ax.legend(loc="upper right")
    fig.colorbar(im1, ax=ax, label="Power (dB)")

    # Panel 3: Range-rate tracking vs ground truth
    ax = axes[2]
    if ground_truth is not None:
        ax.plot(
            ground_truth["timestamps_s"],
            ground_truth["range_rate_mps"],
            "k--",
            linewidth=1.5,
            label="Ground truth",
        )
    ax.scatter(times, raw_rr, s=18, c="tab:orange", alpha=0.8, label="CFAR peak")
    ax.plot(times, trk_rr, "tab:blue", linewidth=2.0, label="KalmanPeak1D")
    ax.set_title("Bistatic Range-Rate Tracking")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range rate (m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig_path = out_dir / f"wifi_isac_{result.config.name}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def _summarize(result: PipelineResult, stream: CsiStream) -> dict:
    times = np.array([d.time_s for d in result.detections], dtype=np.float64)
    raw_rr = np.array(
        [np.nan if d.peak_range_rate_mps is None else d.peak_range_rate_mps for d in result.detections],
        dtype=np.float64,
    )
    trk_rr = np.array(
        [np.nan if d.tracked_range_rate_mps is None else d.tracked_range_rate_mps for d in result.detections],
        dtype=np.float64,
    )
    det_rate = float(np.mean(np.isfinite(raw_rr)))
    summary: dict = {
        "preset": result.config.name,
        "bandwidth_mhz": result.config.bandwidth_hz / 1e6,
        "n_antennas": result.config.n_antennas,
        "range_resolution_m": round(result.config.range_resolution_m, 3),
        "num_cpis": len(result.detections),
        "detection_rate": round(det_rate, 4),
    }

    if stream.ground_truth is not None:
        gt_rr = np.interp(
            times,
            stream.ground_truth["timestamps_s"],
            stream.ground_truth["range_rate_mps"],
        )
        # Evaluate outside the zero-Doppler blind zone
        moving = np.abs(gt_rr) >= result.config.min_doppler_mps
        valid_raw = moving & np.isfinite(raw_rr)
        valid_trk = moving & np.isfinite(trk_rr)
        if np.any(valid_raw):
            summary["raw_range_rate_rmse_mps"] = round(
                float(np.sqrt(np.mean((raw_rr[valid_raw] - gt_rr[valid_raw]) ** 2))), 4
            )
        if np.any(valid_trk):
            summary["kalman_range_rate_rmse_mps"] = round(
                float(np.sqrt(np.mean((trk_rr[valid_trk] - gt_rr[valid_trk]) ** 2))), 4
            )
    return summary


def cmd_simulate(args: argparse.Namespace) -> None:
    cfg = get_preset(args.preset)
    stream = generate_synthetic_wifi_csi(
        cfg,
        duration_s=args.duration,
        snr_db=args.snr_db,
        seed=args.seed,
    )
    proc = WifiIsacProcessor(cfg)
    result = proc.process_stream(stream)
    out_dir = Path(args.out_dir)
    fig_path = _save_plots(result, out_dir, stream.ground_truth)
    summary = _summarize(result, stream)
    summary["figure"] = str(fig_path)
    (out_dir / f"summary_{cfg.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def cmd_replay_esp(args: argparse.Namespace) -> None:
    cfg = get_preset(args.preset)
    stream = load_esp_csi_csv(
        args.csv,
        expected_mac=args.mac,
        packet_rate_hz=cfg.packet_rate_hz,
    )
    proc = WifiIsacProcessor(cfg)
    result = proc.process_stream(stream)
    out_dir = Path(args.out_dir)
    fig_path = _save_plots(result, out_dir)
    summary = _summarize(result, stream)
    summary["figure"] = str(fig_path)
    print(json.dumps(summary, indent=2))


def cmd_replay_picoscenes(args: argparse.Namespace) -> None:
    cfg = get_preset(args.preset)
    stream = load_picoscenes_file(args.file)
    proc = WifiIsacProcessor(cfg)
    result = proc.process_stream(stream)
    out_dir = Path(args.out_dir)
    fig_path = _save_plots(result, out_dir)
    summary = _summarize(result, stream)
    summary["figure"] = str(fig_path)
    print(json.dumps(summary, indent=2))


def cmd_live_esp(args: argparse.Namespace) -> None:
    cfg = get_preset(args.preset)
    proc = WifiIsacProcessor(cfg)
    buf: list[np.ndarray] = []
    ts_buf: list[float] = []
    print(f"Listening on {args.port} ({cfg.name}, CPI={cfg.cpi_packets}, stride={cfg.cpi_stride})...")
    for ts_s, _mac, vec in iter_esp_csi_serial(
        args.port,
        baudrate=args.baud,
        expected_mac=args.mac,
    ):
        buf.append(vec)
        ts_buf.append(ts_s)
        if len(buf) >= cfg.cpi_packets:
            window = np.stack(buf[-cfg.cpi_packets :], axis=0)[:, None, :]
            det = proc.process_cpi(window, time_s=ts_buf[-1])
            print(
                f"t={det.time_s:8.2f}s | peaks={det.num_cfar_peaks:2d} | "
                f"v_raw={det.peak_range_rate_mps} | v_trk={det.tracked_range_rate_mps} | "
                f"snr={det.peak_snr_db}"
            )
            buf = buf[cfg.cpi_stride :]
            ts_buf = ts_buf[cfg.cpi_stride :]


def cmd_tx_beacon(args: argparse.Namespace) -> None:
    """Emit steady-rate UDP packets (run on Pi 3B or Lenovo as a Wi-Fi illuminator)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    payload = b"ISAC_WIFI_PROBE" * 4
    period = 1.0 / args.rate_hz
    t_end = time.monotonic() + args.duration if args.duration > 0 else float("inf")
    count = 0
    print(f"Sending UDP probes to {args.host}:{args.port} at {args.rate_hz} Hz...")
    try:
        next_t = time.monotonic()
        while time.monotonic() < t_end:
            sock.sendto(payload, (args.host, args.port))
            count += 1
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        print(f"Sent {count} probes.")


def cmd_dashboard(args: argparse.Namespace) -> None:
    cfg = get_preset(args.preset)
    run_dashboard(
        cfg,
        mode=args.mode,
        host=args.host,
        port_http=args.http_port,
        serial_port=args.port,
        baud=args.baud,
        mac=args.mac,
    )


def cmd_train_ml(args: argparse.Namespace) -> None:
    from .ml import train_classifier

    metrics = train_classifier(
        args.data_dir,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    print(json.dumps(metrics, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wifi_isac", description="Wi-Fi CSI ISAC pipeline on aerial_isac.sensing")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="Run synthetic Wi-Fi CSI scenario")
    s.add_argument("--preset", choices=sorted(PRESETS), default="ax211_160mhz")
    s.add_argument("--duration", type=float, default=6.0)
    s.add_argument("--snr-db", type=float, default=25.0)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out-dir", default="out/wifi_sim")
    s.set_defaults(func=cmd_simulate)

    r_esp = sub.add_parser("replay-esp", help="Replay recorded esp-csi CSV log")
    r_esp.add_argument("--csv", required=True)
    r_esp.add_argument("--preset", choices=sorted(PRESETS), default="esp32_40mhz")
    r_esp.add_argument("--mac", default=None)
    r_esp.add_argument("--out-dir", default="out/esp_replay")
    r_esp.set_defaults(func=cmd_replay_esp)

    r_ps = sub.add_parser("replay-picoscenes", help="Replay PicoScenes .npz or .csi capture")
    r_ps.add_argument("--file", required=True)
    r_ps.add_argument("--preset", choices=sorted(PRESETS), default="ax211_160mhz")
    r_ps.add_argument("--out-dir", default="out/picoscenes_replay")
    r_ps.set_defaults(func=cmd_replay_picoscenes)

    live = sub.add_parser("live-esp", help="Stream live CSI from ESP32-S3 over USB serial")
    live.add_argument("--port", required=True, help="Serial device, e.g. /dev/cu.usbmodem1101")
    live.add_argument("--baud", type=int, default=921600)
    live.add_argument("--preset", choices=sorted(PRESETS), default="esp32_40mhz")
    live.add_argument("--mac", default=None)
    live.set_defaults(func=cmd_live_esp)

    tx = sub.add_parser("tx-beacon", help="Emit steady-rate UDP packets (for Pi 3B / Lenovo TX)")
    tx.add_argument("--host", required=True, help="Target IP (e.g. router or receiver IP)")
    tx.add_argument("--port", type=int, default=5500)
    tx.add_argument("--rate-hz", type=float, default=200.0)
    tx.add_argument("--duration", type=float, default=30.0)
    tx.set_defaults(func=cmd_tx_beacon)

    dash = sub.add_parser("dashboard", help="Run live local web dashboard (simulate or live-esp)")
    dash.add_argument("--mode", choices=["simulate", "live-esp"], default="simulate")
    dash.add_argument("--preset", choices=sorted(PRESETS), default="esp32_40mhz")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--http-port", type=int, default=8080)
    dash.add_argument("--port", default=None, help="ESP32-S3 serial port (for live-esp mode)")
    dash.add_argument("--baud", type=int, default=921600)
    dash.add_argument("--mac", default=None)
    dash.set_defaults(func=cmd_dashboard)

    tr = sub.add_parser("train-ml", help="Train PyTorch (MPS/CPU) RF classifier on recorded clips")
    tr.add_argument("--data-dir", default="data/recordings")
    tr.add_argument("--out", default="models/room_classifier.pt")
    tr.add_argument("--epochs", type=int, default=25)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    tr.set_defaults(func=cmd_train_ml)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
