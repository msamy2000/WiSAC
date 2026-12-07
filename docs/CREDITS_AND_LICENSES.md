# Credits, Original Authors & Open-Source Licenses

> **Adaptation Statement:** **WiSAC (`wifi_isac` + `esp32c6_csi_rx`)** is an independent community adaptation that adopts the radar signal-processing library of the **[NVIDIA Aerial™ ISAC SDK](https://github.com/NVIDIA/aerial-isac-sdk)** (originally built for **5G NR uplink SRS on NVIDIA GPUs and 5G O-RU hardware**) and adapts it to run on **Apple Silicon (macOS)** with **2.4 GHz Wi-Fi Channel State Information (CSI)** captured via an **Espressif ESP32-C6**. It is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation or Espressif Systems.

## What Is Our Contribution vs. Upstream
- **Upstream (Unmodified):** `aerial_isac.sensing` DSP primitives (NVIDIA, Apache-2.0) and ESP-IDF / Wi-Fi CSI driver APIs (Espressif, Apache-2.0).
- **Our Original Contribution:**
  1. **Apple Silicon + Wi-Fi Adaptation:** Replaced the 5G NR / CUDA / Triton dApp stack with a pure Python/NumPy macOS runtime and Wi-Fi OFDM physical-layer presets.
  2. **ESP32-C6 Promiscuous CSI Firmware (`esp32c6_csi_rx/`):** Auto-channel AP scanning and USB-Serial/JTAG `CSI_DATA` streaming.
  3. **Wi-Fi CSI Ingestion & Synthetic Simulator (`wifi_isac/`):** `esp-csi` serial/CSV & PicoScenes parsers, per-MAC demuxing, and synthetic Wi-Fi CSI generator.
  4. **Zero-Config Multi-TX Mesh & Android Foreground Beacon (`fleet.py`, `tx_beacon_standalone.py`, `android_tx_app/`):** Remote Start/Stop orchestration for Raspberry Pi 3B and Android phones (`BeaconService` v2.2 background Foreground Service with DHCP gateway auto-detection, UDP `:5501` zero-config auto-discovery, and `60 Hz` default TX rate).
  5. **Multistatic 2D Fusion, Fusion-Layer MPS AI & Device-Free Channel Charting (`fusion.py`, `features.py`, `ml.py`, `charting.py`):** Per-packet AGC normalization, NUDFT timestamp compensation, 3/5 M-of-N confirmation, learned static presence background map, 6-class 8-CPI temporal Fusion-Layer Apple Silicon MPS activity classification (inspired by NVIDIA NeuralMTI), and tap-to-anchor 2D Channel Charting.
  6. **Command Center Web UI (`dashboard.py`) & Docs:** Apple/CIA-grade dual-theme (`Ops Dark` / `RF Lab Light`) HTML5 Canvas workstation (Spatial Floorplan + Geofence Alarm, Radar Scope, Range-Doppler, Waterfall, Kalman Telemetry, Multi-Link CFR Lab charts, Live Signal-Path Trace, Fleet Control, Credits) with Tailscale HTTPS access.

---

## 1. NVIDIA Aerial™ ISAC SDK (`aerial_isac.sensing`)

- **Original Author / Owner:** NVIDIA Corporation & Affiliates
- **Repository:** https://github.com/NVIDIA/aerial-isac-sdk
- **Documentation:** https://nvidia.github.io/aerial-isac-sdk/
- **License:** **Apache License 2.0** (`SPDX-License-Identifier: Apache-2.0`)
- **Copyright:** `Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
- **How it is used here:** `wifi_isac` imports the pure-array Python DSP primitives from `aerial_isac.sensing` (`corrections.apply_phase_compensation`, `rangedoppler.compute_rd`, `peak.ca_cfar`, `peak.local_maximum_mask`, `peak.parabolic_refine`, `tracking.KalmanPeak1D`, and `const.SPEED_OF_LIGHT`) running on CPU/NumPy on Apple Silicon. No NVIDIA GPU, CUDA runtime, or Triton dApp container is used in this local Wi-Fi setup.
- **Full license & third-party notices:** See [aerial-isac-sdk/LICENSE](file:///Users/mohamedsamy/Antigravity/nISAC/aerial-isac-sdk/LICENSE) and [aerial-isac-sdk/ATTRIBUTION.rst](file:///Users/mohamedsamy/Antigravity/nISAC/aerial-isac-sdk/ATTRIBUTION.rst).

### Reference Dataset & Research Paper
- **Dataset:** NVIDIA Aerial ISAC SRS I/Q (`nvidia/aerial-isac-srs-iq`, v1.1.0)
  - **URL:** https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq
  - **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Paper Citation:**
  > D. Villa, M. Belgiovine, N. Hedberg, M. Polese, C. Dick, and T. Melodia, *"Programmable GPU-Accelerated dApps for Real-Time Edge Inference and ISAC on NVIDIA Aerial Testbed,"* arXiv:2512.06493 [cs.NI], 2026.

---

## 2. Espressif ESP-IDF & `esp-csi`

- **Original Author / Owner:** Espressif Systems (Shanghai) Co., Ltd.
- **Repositories:**
  - ESP-IDF (v5.3.2): https://github.com/espressif/esp-idf
  - ESP-CSI: https://github.com/espressif/esp-csi
- **License:** **Apache License 2.0** (with `esp-csi` examples licensed under Apache-2.0 / CC0 Public Domain as noted in source headers).
- **How it is used here:** Provides the ESP32-C6 RISC-V toolchain, Wi-Fi 6 / 802.11n promiscuous CSI API (`esp_wifi_set_csi_config`, `esp_wifi_set_csi_rx_cb`), and USB-Serial/JTAG console driver powering `esp32c6_csi_rx`.

---

## 3. Open-Source & Academic Research Inspirations

### ORAN-ISAC-Sensing-Via-NVIDIA-GPU
- **Author / Repository:** [RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU](https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU)
- **License:** **Apache License 2.0**
- **How it inspired WiSAC:** Informed WiSAC's M-of-N track confirmation (`confirm=(3,5)`), learned empty-room static clutter map (`wifi_isac/processor.py`), 6-feature micro-Doppler spectral descriptors (`wifi_isac/features.py`), and least-squares multistatic 2D velocity solver (`wifi_isac/fusion.py`).

### ETH Zürich & Aalto University — Wi-Fi Channel Charting
- **Authors:** Frederik Zumegen, Fatih O. Özdemir, Olav Tirkkonen, and Christoph Studer (IIP Group, ETH Zürich & Aalto University)
- **Repository:** [IIP-Group/wifi-pos-cc-app](https://github.com/IIP-Group/wifi-pos-cc-app) · Dataset: [caez.ee.ethz.ch](https://caez.ee.ethz.ch)
- **Paper Citation:**
  > F. Zumegen, F. O. Özdemir, O. Tirkkonen, and C. Studer, *"Wi-Fi-Based Positioning: A Channel Charting App,"* Asilomar Conference on Signals, Systems, and Computers, 2026 (arXiv:2612.03925).
- **How it inspired WiSAC:** Informed `wifi_isac/charting.py` — adapting their global L2-normalized multi-link `|H|` CSI fingerprint, temporal triplet loss, velocity-limit physics loss, and sparse anchor calibration to **device-free** 2D Room 1 localization via tap-to-anchor floorplan pins on Apple Silicon MPS.

---

## 4. Core Python Scientific & Utility Dependencies

| Package | License | Role in WiSAC |
|---|---|---|
| **NumPy** | BSD 3-Clause | Complex array math, FFTs, and matrix operations |
| **SciPy** | BSD 3-Clause | Box filters (`uniform_filter`, `maximum_filter`) for 2D CA-CFAR & NMS |
| **PyTorch** | BSD 3-Clause | Optional GPU (Apple Silicon MPS) / tensor parity via `aerial_isac.sensing` |
| **Matplotlib** | PSF / Matplotlib License | Offline Range-Doppler & Doppler spectrogram figure generation |
| **pyserial** | BSD 3-Clause | High-speed USB-C serial ingestion from ESP32-C6 (`/dev/cu.usbmodem*`) |
| **array-api-compat** | MIT License | Array-API dispatch inside `aerial_isac.sensing` |
| **pytest** | MIT License | Automated unit and dashboard integration testing |

---

## 5. Apache License 2.0 Notice Summary

Licensed under the Apache License, Version 2.0 (the "License"); you may not use the Apache-2.0 components except in compliance with the License. You may obtain a copy of the License at:

> http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
