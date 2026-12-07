"""Unit and end-to-end tests for wifi_isac on aerial_isac.sensing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wifi_isac import (
    SyntheticTarget,
    WifiIsacProcessor,
    generate_synthetic_wifi_csi,
    get_preset,
    load_esp_csi_csv,
    load_picoscenes_file,
    parse_esp_csi_line,
)


def test_parse_esp_csi_line_decodes_imag_real_pairs() -> None:
    line = (
        'CSI_DATA,1,aa:bb:cc:dd:ee:ff,-42,11,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1500000,'
        '0,0,0,8,"[10,20,-5,15,0,-8,3,4]"'
    )
    parsed = parse_esp_csi_line(line, expected_mac="AA:BB:CC:DD:EE:FF")
    assert parsed is not None
    ts_s, mac, vec = parsed
    assert mac == "aa:bb:cc:dd:ee:ff"
    assert np.isclose(ts_s, 1.5)
    assert vec.shape == (4,)
    assert np.allclose(vec, np.array([20 + 10j, 15 - 5j, -8 + 0j, 4 + 3j], dtype=np.complex64))

    # Wrong MAC is filtered out
    assert parse_esp_csi_line(line, expected_mac="11:22:33:44:55:66") is None


def test_load_esp_csi_csv_and_picoscenes_npz(tmp_path: Path) -> None:
    # ESP-CSI CSV round-trip
    csv_path = tmp_path / "sample_esp.csv"
    rows = []
    for k in range(8):
        pairs = ",".join(str((k + i) % 17 - 8) for i in range(16))
        rows.append(
            f'CSI_DATA,{k},aa:bb:cc:dd:ee:ff,-40,6,1,0,0,0,0,0,0,0,0,0,0,0,0,0,{k * 10000},'
            f'0,0,0,16,"[{pairs}]"'
        )
    csv_path.write_text("\n".join(rows) + "\n")
    stream = load_esp_csi_csv(csv_path, expected_mac="aa:bb:cc:dd:ee:ff")
    assert stream.csi.shape == (8, 1, 8)
    assert np.allclose(stream.timestamps_s, np.arange(8) * 0.01)

    # PicoScenes NPZ round-trip
    npz_path = tmp_path / "sample_ax211.npz"
    raw = (np.ones((10, 2, 32), dtype=np.complex64) * (1.0 - 0.5j))
    ts = np.arange(10, dtype=np.float64) * 0.005 + 100.0
    np.savez(npz_path, csi=raw, timestamps_s=ts)
    ps_stream = load_picoscenes_file(npz_path)
    assert ps_stream.csi.shape == (10, 2, 32)
    assert np.allclose(ps_stream.timestamps_s, np.arange(10) * 0.005)


@pytest.mark.parametrize("preset_name", ["ax211_160mhz", "esp32c6_wifi6_20mhz", "esp32_40mhz"])
def test_synthetic_end_to_end_velocity_tracking(preset_name: str) -> None:
    cfg = get_preset(preset_name)
    target = SyntheticTarget(
        initial_path_length_m=10.0,
        velocity_mps=1.5,
        oscillation_amp_mps=0.0,
        echo_amplitude=0.08,
    )
    stream = generate_synthetic_wifi_csi(
        cfg,
        duration_s=3.2,
        targets=[target],
        snr_db=25.0,
        phase_jump_std_rad=1.0,
        cfo_hz=15.0,
        seed=7,
    )
    proc = WifiIsacProcessor(cfg)
    result = proc.process_stream(stream)

    assert len(result.detections) >= 10
    raw_rr = np.array(
        [d.peak_range_rate_mps for d in result.detections if d.peak_range_rate_mps is not None],
        dtype=np.float64,
    )
    trk_rr = np.array(
        [d.tracked_range_rate_mps for d in result.detections if d.tracked_range_rate_mps is not None],
        dtype=np.float64,
    )
    # High detection rate despite strong static clutter and random phase jumps
    assert raw_rr.size / len(result.detections) >= 0.85
    # Recovered velocity matches 1.5 m/s closely
    rmse = float(np.sqrt(np.mean((trk_rr - 1.5) ** 2)))
    assert rmse < 0.25, f"{preset_name}: tracked velocity RMSE too high: {rmse:.3f} m/s"


def test_dashboard_server_simulate_api() -> None:
    import json
    import threading
    import time
    import urllib.request

    from wifi_isac.dashboard import create_server

    cfg = get_preset("esp32_40mhz")
    server, _state, stop_event, _worker = create_server(cfg, mode="simulate", port_http=0)
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    port = server.server_address[1]
    try:
        # Wait for at least 2 simulated CPIs to land
        deadline = time.monotonic() + 4.0
        payload = {}
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
                payload = json.loads(r.read().decode("utf-8"))
            if payload.get("cpi_count", 0) >= 2:
                break
            time.sleep(0.1)

        assert payload["mode"] == "simulate"
        assert payload["preset"] == "esp32_40mhz"
        assert payload["cpi_count"] >= 2
        assert len(payload["rd_db"]) > 0
        assert len(payload["spectrogram_db"]) > 0
        assert payload["latest"]["trk_rr"] is not None

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            html = r.read().decode("utf-8")
        assert "WiSAC — Command Center" in html
        assert "/assets/wisac_mark.png" in html
        assert "Credits, Original Authors &amp; Open-Source Licenses" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/readme", timeout=2) as r:
            readme_html = r.read().decode("utf-8")
        assert "COMMAND CENTER SCREEN GUIDE" in readme_html
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()


def test_live_esp32c6_agc_and_nudft_jitter_accuracy() -> None:
    """Verify per-packet AGC normalization + NUDFT recovers true velocity under
    random per-packet AGC gain steps and non-uniform (~80 Hz) Wi-Fi timestamps."""
    from aerial_isac.sensing.const import SPEED_OF_LIGHT

    cfg = get_preset("esp32c6_live_20mhz")
    rng = np.random.default_rng(123)
    W = cfg.cpi_packets
    # Non-uniform arrival times averaging ~80 Hz (20% slower than nominal 100 Hz) + jitter
    dt = rng.uniform(0.008, 0.017, size=W - 1)
    t_s = np.concatenate(([0.0], np.cumsum(dt)))

    sc_idx = np.arange(cfg.n_subcarriers, dtype=np.float64) - (cfg.n_subcarriers // 2)
    f_bb = sc_idx * cfg.subcarrier_spacing_hz
    fc = cfg.carrier_freq_hz

    # Strong static LOS + moving target at true 1.8 m/s
    true_vel = 1.8
    tau_los = 4.0 / SPEED_OF_LIGHT
    tau_tgt = (12.0 + true_vel * t_s) / SPEED_OF_LIGHT
    h = np.exp(-2j * np.pi * f_bb * tau_los)[None, :] + 0.08 * (
        np.exp(-2j * np.pi * fc * tau_tgt)[:, None] * np.exp(-2j * np.pi * np.outer(tau_tgt, f_bb))
    )
    # Apply heavy random per-packet AGC gain steps (+/- 5 dB) + random phase jumps
    agc_gain = 10.0 ** (rng.uniform(-5.0, 5.0, size=W) / 20.0)
    phase_jump = np.exp(1j * rng.normal(0.0, 1.0, size=W))
    csi_win = (h * (agc_gain * phase_jump)[:, None])[:, None, :].astype(np.complex64)

    proc = WifiIsacProcessor(cfg)
    det = proc.process_cpi(csi_win, time_s=float(t_s[-1]), timestamps_s=t_s)
    assert det.peak_range_rate_mps is not None
    assert abs(det.peak_range_rate_mps - true_vel) < 0.15, (
        f"NUDFT + AGC normalization error too large: got {det.peak_range_rate_mps:.3f}, expected {true_vel}"
    )


def test_ml_record_train_and_infer_roundtrip(tmp_path: Path) -> None:
    from wifi_isac.ml import LiveRdClassifier, list_recordings, save_labeled_clip, train_classifier

    rng = np.random.default_rng(99)
    data_dir = tmp_path / "recordings"
    # Synthetic EMPTY frames (flat noise floor around -40 dB) vs MOVING frames (bright Doppler streak)
    empty_frames = [rng.normal(-40.0, 1.5, size=(64, 20)).astype(np.float32) for _ in range(16)]
    moving_frames = []
    for _ in range(16):
        f = rng.normal(-40.0, 1.5, size=(64, 20)).astype(np.float32)
        f[14:22, 4:14] += 22.0
        moving_frames.append(f)

    save_labeled_clip(data_dir, "EMPTY", empty_frames)
    save_labeled_clip(data_dir, "MOVING", moving_frames)

    rec = list_recordings(data_dir)
    assert rec["EMPTY"]["frames"] == 16
    assert rec["MOVING"]["frames"] == 16

    ckpt = tmp_path / "room_classifier.pt"
    metrics = train_classifier(data_dir, ckpt, epochs=20, batch_size=8, device="auto", seed=42)
    assert ckpt.exists()
    assert metrics["in_channels"] == 3
    assert metrics["val_accuracy"] >= 0.85
    assert metrics["balanced_val_accuracy"] >= 0.85

    clf = LiveRdClassifier(ckpt, device="auto")
    for f in empty_frames[:4]:
        pred_empty, conf_e, _ = clf.predict(f)
    clf._ring.clear()
    for f in moving_frames[:4]:
        pred_move, conf_m, _ = clf.predict(f)
    assert pred_empty == "EMPTY" and conf_e > 0.6
    assert pred_move == "MOVING" and conf_m > 0.6


def test_mofn_confirmation_and_static_presence() -> None:
    cfg = get_preset("esp32c6_live_20mhz")
    proc = WifiIsacProcessor(cfg)
    stream = generate_synthetic_wifi_csi(cfg, duration_s=3.5, snr_db=25.0, seed=11)
    res = proc.process_stream(stream)
    # First CPI alone must NOT confirm lock (requires 3/5 M-of-N hits)
    assert res.detections[0].confirmed_lock is False
    # After sustained motion, M-of-N lock must engage and features must populate
    assert any(d.confirmed_lock for d in res.detections)
    assert res.detections[-1].md_features is not None
    assert "md_spread_mps" in res.detections[-1].md_features

    # Learned static presence baseline: learn empty room for 10 CPIs, then perturb subcarrier profile
    proc2 = WifiIsacProcessor(cfg)
    rng = np.random.default_rng(7)
    base_amp = np.ones((cfg.cpi_packets, 1, cfg.n_subcarriers), dtype=np.complex64)
    for i in range(10):
        noisy = base_amp + 0.005 * rng.normal(size=base_amp.shape).astype(np.complex64)
        d = proc2.process_cpi(noisy, time_s=i * 0.2)
        assert d.static_presence is False
    # Person sits still -> persistent static subcarrier amplitude shift
    shifted = base_amp.copy()
    shifted[:, :, : cfg.n_subcarriers // 2] *= 1.6
    d_occ = proc2.process_cpi(shifted, time_s=2.5)
    assert d_occ.static_presence is True
    assert d_occ.presence_score_db >= 6.0


def test_micro_doppler_features_and_fewshot_classifier(tmp_path: Path) -> None:
    from wifi_isac.features import (
        PhysicsActivityClassifier,
        extract_micro_doppler_features,
        feature_dict_to_vector,
    )

    vel = np.linspace(-3.0, 3.0, 64)
    rng = np.random.default_rng(5)
    X_list, y_list = [], []
    for _ in range(12):
        rd_q = rng.normal(-40.0, 1.0, size=(64, 20))
        f_q = extract_micro_doppler_features(rd_q, vel, presence_db=0.5)
        X_list.append(feature_dict_to_vector(f_q))
        y_list.append(0)

        rd_w = rng.normal(-40.0, 1.0, size=(64, 20))
        rd_w[44:52, 3:10] += 24.0  # strong ~1.5 m/s walking sideband
        f_w = extract_micro_doppler_features(rd_w, vel, presence_db=8.0)
        X_list.append(feature_dict_to_vector(f_w))
        y_list.append(1)

    clf = PhysicsActivityClassifier()
    info = clf.fit(np.stack(X_list), np.asarray(y_list), ["EMPTY", "WALKING"])
    assert info["train_acc"] >= 0.95
    saved = clf.save(tmp_path / "phys_clf.json")
    loaded = PhysicsActivityClassifier.load(saved)
    lbl, conf = loaded.predict(f_w)
    assert lbl == "WALKING" and conf > 0.8


def test_multistatic_2d_velocity_and_fusion() -> None:
    from wifi_isac.fusion import MultistaticFuser, solve_2d_velocity

    # Exact 2D multistatic velocity recovery from 3 spatially separated TX nodes
    rx_xy = (0.06, 0.62)
    target_xy = (0.25, 0.60)
    tx_pts = [(0.105, 0.86), (0.24, 0.34), (0.43, 0.72)]
    true_v = np.array([1.2, -0.8])
    u_rx = (np.array(target_xy) - np.array(rx_xy))
    u_rx /= np.linalg.norm(u_rx)
    meas = []
    for tx in tx_pts:
        u_tx = np.array(target_xy) - np.array(tx)
        u_tx /= np.linalg.norm(u_tx)
        rate = float((u_tx + u_rx) @ true_v)
        meas.append((tx, rate))
    est = solve_2d_velocity(target_xy, rx_xy, meas)
    assert est is not None
    assert abs(est[0] - true_v[0]) < 1e-2 and abs(est[1] - true_v[1]) < 1e-2

    fuser = MultistaticFuser(min_rate_hz=25.0)
    # Low-rate links -> STANDBY
    stby = fuser.fuse([{"mac": "b8:27:eb:53:97:ac", "pkt_rate_hz": 12.0, "activity_score": 45.0}])
    assert stby["fused_level"] == "STANDBY" and stby["active_links"] == 0
    # Multi-link active walking -> fused hot_xy + 2D velocity
    live = fuser.fuse([
        {"mac": "b8:27:eb:53:97:ac", "pkt_rate_hz": 95.0, "activity_score": 52.0, "confirmed_lock": True, "trk_rr": meas[0][1]},
        {"mac": "a4:50:46:1c:3f:29", "pkt_rate_hz": 98.0, "activity_score": 48.0, "confirmed_lock": True, "trk_rr": meas[1][1]},
        {"mac": "7e:03:f9:c7:74:f0", "pkt_rate_hz": 92.0, "activity_score": 45.0, "confirmed_lock": True, "trk_rr": meas[2][1]},
    ])
    assert live["fused_level"] == "WALKING"
    assert live["agreeing_links"] == 3
    assert live["hot_xy"] is not None
    assert live["speed_mps"] is not None and live["speed_mps"] > 0.5


def test_fusion_layer_rd_frame_combining(tmp_path: Path) -> None:
    from wifi_isac.ml import fuse_rd_frames, save_labeled_clip

    rng = np.random.default_rng(12)
    link_a_quiet = rng.normal(-40.0, 1.0, size=(64, 20)).astype(np.float32)
    link_b_moving = rng.normal(-40.0, 1.0, size=(64, 20)).astype(np.float32)
    link_b_moving[45:52, 4:10] += 25.0  # target visible only to Link B

    fused = fuse_rd_frames([link_a_quiet, link_b_moving])
    assert fused.shape == (64, 32)
    # Bright target from Link B must survive fusion at full strength (>0.7 normalized)
    assert float(np.max(fused[44:53, :])) > 0.7

    out = save_labeled_clip(
        tmp_path,
        "WALKING",
        [fused, fused],
        metadata={"source": "fusion_layer", "links": ["PI3-TX1", "SAMSUNG-S22"]},
        already_normalized=True,
    )
    assert out.exists()


def test_channel_charting_anchors_triplet_and_inference(tmp_path: Path) -> None:
    from wifi_isac.charting import (
        LiveChannelCharter,
        build_csi_fingerprint,
        charting_summary,
        save_anchor_capture,
        save_walk_capture,
        train_channel_chart,
    )

    rng = np.random.default_rng(7)
    anchors = [
        ("SOFA", 0.14, 0.58),
        ("NORTH", 0.18, 0.30),
        ("EAST", 0.28, 0.60),
        ("SOUTH", 0.12, 0.82),
    ]
    base_k = np.linspace(0, 2 * np.pi, 64)
    chart_dir = tmp_path / "charting"

    def synth_fp(x: float, y: float) -> np.ndarray:
        cfr = {
            "b8:27:eb:53:97:ac": 10.0 * np.sin(base_k * (1.0 + 4.0 * x)) + rng.normal(0, 0.3, 64),
            "a4:50:46:1c:3f:29": 10.0 * np.cos(base_k * (1.0 + 3.0 * y)) + rng.normal(0, 0.3, 64),
            "7e:03:f9:c7:74:f0": 10.0 * np.sin(base_k * (1.0 + 2.0 * (x + y))) + rng.normal(0, 0.3, 64),
        }
        return build_csi_fingerprint(cfr)

    for name, ax, ay in anchors:
        fps = [synth_fp(ax, ay) for _ in range(15)]
        save_anchor_capture(chart_dir, ax, ay, fps, name=name)

    # Synthetic walk between anchors for temporal triplet loss
    walk_fps, walk_ts = [], []
    for i in range(60):
        u = i / 59.0
        wx = 0.12 + 0.16 * u
        wy = 0.80 - 0.50 * u
        walk_fps.append(synth_fp(wx, wy))
        walk_ts.append(i * 0.4)
    save_walk_capture(chart_dir, walk_fps, walk_ts)

    summ = charting_summary(chart_dir)
    assert summ["num_anchors"] == 4
    assert summ["walk_frames"] == 60

    ckpt = tmp_path / "channel_chart.pt"
    metrics = train_channel_chart(chart_dir, ckpt, epochs=60, device="auto", seed=42)
    assert ckpt.exists()
    assert metrics["mean_anchor_err"] < 0.04

    charter = LiveChannelCharter(ckpt, device="auto")
    px, py = charter.predict(synth_fp(0.28, 0.60), smooth_alpha=1.0)
    assert abs(px - 0.28) < 0.05 and abs(py - 0.60) < 0.05




