<p align="center">
  <img src="assets/wisac_logo.png" alt="WiSAC Logo" width="240" />
</p>

# WiSAC — Local Wi-Fi ISAC Command Center (Apple Silicon + ESP32-C6)

> **Adaptation Notice:** **WiSAC** adapts the radar signal-processing pipeline of the open-source **[NVIDIA Aerial™ ISAC SDK](https://github.com/NVIDIA/aerial-isac-sdk)** (originally built for **5G NR uplink SRS on NVIDIA GPUs and 5G O-RU hardware**) to run locally on **Apple Silicon (macOS)** using **2.4 GHz Wi-Fi Channel State Information (CSI)** captured by a \$5 **Espressif ESP32-C6** over USB-C and a commodity multi-TX mesh (Raspberry Pi + Android phones).  
> *This is an independent community adaptation licensed under Apache-2.0 and is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation or Espressif Systems.*

<p align="center">
  <img src="assets/wisac_infographic.png" alt="From ISAC to WiSAC Infographic" width="680" />
</p>

---

## Highlights & Measured Results (Real Live 2.4 GHz RF)
- **Zero NVIDIA GPU / Zero 5G O-RU Required:** Real-time radar DSP runs in ~2–5 ms per CPI on Apple Silicon CPU/NumPy; PyTorch ML & 2D Channel Charting train on **Apple Silicon MPS**.
- **5-Class Fusion-Layer AI (`98.01%` val accuracy):** Trained on `18,826` live fused multi-link frames distinguishing **`EMPTY`**, **`SITTING_IDLE_SOFA`**, **`WALKING`**, **`DOG`**, and **`ROBOT_VACUUM_EMPTY_ROOM`** with inverse-frequency class balancing.
- **Robust Live RF Pipeline:** Per-packet L2 AGC normalization, exact-timestamp NUDFT, 3/5 M-of-N track confirmation, `< 25 Hz` low-rate standby gate, learned static background clutter map (detects stationary presence), and calibrated multistatic 2D velocity fusion.
- **Device-Free 2D Channel Charting:** ETH Zürich-inspired global L2 `|H|` multi-link fingerprint + temporal triplet loss + velocity-limit physics loss + tap-to-anchor floorplan calibration.
- **Android TX Beacon v2.1 (`android_tx_app/`):** Persistent background Foreground Service (runs with screen locked), automatic DHCP gateway detection, and zero-config UDP `:5501` auto-discovery.
- **Dual-Theme Command Center (`Ops Dark` / `RF Lab Light`):** Spatial floorplan with Room 1 Restricted Zone Geofence alarm, Bistatic Radar Scope, Range-Doppler, Micro-Doppler Waterfall, Kalman Velocity, publication-grade Multi-Link CFR Lab charts, and Interactive Live Signal-Path Trace.

---

## Upstream Work vs. Our Contribution

To keep attribution transparent and compliant with the **Apache License 2.0**, the table below separates unmodified upstream components from our original work:

| Layer | Upstream Original Work | Our Adaptation & Contribution (`WiSAC`) |
|---|---|---|
| **Core Radar DSP** | **[NVIDIA/aerial-isac-sdk](https://github.com/NVIDIA/aerial-isac-sdk)** (`aerial_isac.sensing`, Apache-2.0): phase compensation (`band_xcorr_common`), Gram/SVD clutter removal, 2D Range-Doppler FFT (`compute_rd`), 2D CA-CFAR, NMS, parabolic refinement, and `KalmanPeak1D`. | Reused **unmodified** as an external Python dependency running on **Apple Silicon CPU / NumPy** (replacing the 5G CUDA/Triton dApp runtime). |
| **RF Front-End** | **[Espressif ESP-IDF & esp-csi](https://github.com/espressif/esp-csi)** (Apache-2.0): Wi-Fi CSI driver APIs and ESP32-C6 toolchain. | Built custom zero-config promiscuous firmware ([`esp32c6_csi_rx/`](esp32c6_csi_rx/)) that auto-scans the strongest 2.4 GHz AP channel at boot and streams 64-subcarrier `CSI_DATA` over native USB-C (`USB-Serial/JTAG`). |
| **Wi-Fi CSI Bridge & Simulator** | *(5G NR SRS E3 trace reader in upstream SDK)* | Built [`wifi_isac/`](wifi_isac/): `esp-csi` serial/CSV parser, PicoScenes `.npz`/`.csi` loader, multi-preset config (`esp32c6_live_20mhz`, `esp32c6_wifi6_20mhz`, `esp32_40mhz`, `ax211_160mhz`), and physics-based synthetic Wi-Fi CSI generator with RF phase jumps & CFO drift. |
| **Multi-TX Illuminator Mesh** | *(Commercial 5G UEs + OAI L2 scheduler in upstream testbed)* | Built [`wifi_isac/tx_beacon_standalone.py`](wifi_isac/tx_beacon_standalone.py), [`android_tx_app/`](android_tx_app/) (v2.1 background Foreground Service with UDP `:5501` auto-discovery), and [`wifi_isac/fleet.py`](wifi_isac/fleet.py) to orchestrate Raspberry Pi + Android phones with zero manual IP entry. |
| **Multistatic Fusion, ML & Channel Charting** | *(Single-link / 5G dApp inference in upstream; inspired by [RamyRedaM/ORAN-ISAC](https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU) & [ETH Zürich Channel Charting](https://github.com/IIP-Group/wifi-pos-cc-app))* | Built [`wifi_isac/fusion.py`](wifi_isac/fusion.py), [`wifi_isac/features.py`](wifi_isac/features.py), [`wifi_isac/ml.py`](wifi_isac/ml.py), and [`wifi_isac/charting.py`](wifi_isac/charting.py) for calibrated 2D velocity fusion, 5-class Fusion-Layer MPS classification, and tap-to-anchor device-free 2D localization. |
| **Command Center Web UI** | *(Flask + Plotly visualizer in upstream CUDA dApps)* | Built [`wifi_isac/dashboard.py`](wifi_isac/dashboard.py): dual-theme (`Ops Dark` / `RF Lab Light`) HTML5 Canvas workstation (Spatial Floorplan + Geofence + Anchor Pinning, Radar Scope, Range-Doppler, Waterfall, Kalman Telemetry, Multi-Link CFR Lab charts, Live Signal-Path Trace, Fleet Control, Credits) with Tailscale HTTPS support. |

---

## Quick Start (macOS Apple Silicon)

### 1. Install Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -e "git+https://github.com/NVIDIA/aerial-isac-sdk.git#egg=aerial-isac-sdk[measured]" pyserial pytest
```

### 2. Try Simulation Mode (No Hardware Required)
```bash
.venv/bin/python -m wifi_isac.cli dashboard --mode simulate --preset esp32c6_wifi6_20mhz --http-port 8080
```
Open **http://127.0.0.1:8080/** in your browser.

### 3. Run Live with ESP32-C6 over USB-C
1. Flash [`esp32c6_csi_rx/`](esp32c6_csi_rx/) onto your ESP32-C6 DevKitC N16 (see [`wifi_isac/ESP32_C6_SETUP.md`](wifi_isac/ESP32_C6_SETUP.md)).
2. Launch the live Command Center:
   ```bash
   .venv/bin/python -m wifi_isac.cli dashboard \
     --mode live-esp \
     --port /dev/cu.usbmodem101 \
     --preset esp32c6_live_20mhz \
     --http-port 8080
   ```
3. Use the **00 // Mesh Fleet Control** bar inside the web UI to start/stop your TX nodes (`PI3-TX1`, `LENOVO-TX2`) with one click.

---

## Documentation
- **[Architecture](docs/ARCHITECTURE.md)** — Hardware mesh, Mermaid signal flow, DSP math, and comparison with 5G ISAC.
- **[Operational Manual](docs/DOCUMENTATION.md)** — CLI reference, presets, HTTP API (`/api/state`, `/api/fleet`), Tailscale setup, and troubleshooting.
- **[Command Center Screen Guide (HTML)](docs/COMMAND_CENTER_README.html)** — Detailed explanation of every section, label, metric, and button on screen (also served live at `/readme`).
- **[Credits & Licenses](docs/CREDITS_AND_LICENSES.md)** — Full attribution to NVIDIA, Espressif, research papers, and Python dependencies.

---

## License & Attribution

This project is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)), in full compliance with the upstream **NVIDIA Aerial™ ISAC SDK** (Apache-2.0) and **Espressif ESP-IDF / `esp-csi`** (Apache-2.0).
