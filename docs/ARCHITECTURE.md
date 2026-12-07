# WiSAC — Local Wi-Fi ISAC System Architecture

![Local Wi-Fi ISAC Architecture](wifi_isac_architecture.jpg)

## 1. Overview

**WiSAC** is a local, camera-free **Integrated Sensing and Communication (ISAC)** platform running on an **Apple Silicon MacBook** with an **ESP32-C6 DevKitC N16** Wi-Fi CSI receiver and a multi-node 2.4 GHz transmitter mesh (**Raspberry Pi 3B**, **Ubuntu Lenovo**, and **Wi-Fi Router**).

It adapts the radar signal-processing primitives of the open-source **`aerial_isac.sensing`** Python library (from [NVIDIA/aerial-isac-sdk](https://github.com/NVIDIA/aerial-isac-sdk), Apache-2.0) to commodity 2.4 GHz OFDM Wi-Fi Channel State Information (CSI) captured via Espressif's **`ESP-IDF`** / **`esp-csi`** stack (Apache-2.0)—requiring **no NVIDIA GPU**, **no 5G O-RU**, and **no cameras**.

---

## 2. Physical Mesh & Device Roles

| Device | Interface | Role | Software Running |
|---|---|---|---|
| **MacBook (Apple Silicon)** | USB-C (`/dev/cu.usbmodem101`) + LAN + Tailscale | **Command Center & Compute Host** — ingests raw CSI, runs DSP/CFAR/Kalman tracking, hosts the web HUD, and orchestrates remote TX nodes over passwordless SSH | `wifi_isac` + `aerial_isac.sensing` (NumPy/SciPy, PyTorch MPS optional) |
| **ESP32-C6 DevKitC N16** | Native USB-Serial/JTAG (`ESP32C6` port, 921.6 kbps) | **RF CSI Receiver** — auto-scans 2.4 GHz at boot, locks onto the strongest local AP channel in promiscuous mode, and streams `CSI_DATA,...` (64 subcarriers) over USB-C | Custom `esp32c6_csi_rx` firmware built on ESP-IDF v5.3.2 |
| **Raspberry Pi 3B (`samy@pi`)** | 2.4 GHz Wi-Fi (`b8:27:eb:53:97:ac`) + Ethernet (`192.168.10.91`) | **TX Illuminator 1 (`PI3-TX1`) & Wake Relay** — emits steady 100 Hz UDP probes to illuminate targets and sends Wake-on-LAN Magic Packets to wake the Lenovo | `~/wifi_isac_tx/tx_beacon.py`, `~/wake-laptop.sh` |
| **Lenovo Laptop (`samy@lenovo`, Ubuntu)** | 2.4 GHz Wi-Fi (`28:39:26:dc:31:81`) + Ethernet (`00:2b:67:58:d0:a9`) | **TX Illuminator 2 (`LENOVO-TX2`)** — emits steady 100 Hz UDP probes from a second physical corner to provide spatial diversity | `~/wifi_isac_tx/tx_beacon.py` |
| **Home Wi-Fi Router (AP)** | 2.4 GHz AP (`192.168.100.1`) | **TX Illuminator 3 (`ROUTER-AP`)** — provides the 2.4 GHz Wi-Fi channel, gateway, and passive beacon/traffic illumination | Stock AP firmware |

---

## 3. End-to-End Signal & Control Flow

```mermaid
flowchart LR
    subgraph TX["2.4 GHz TX Illuminator Mesh"]
        PI["Raspberry Pi 3B<br/>PI3-TX1 (100 Hz UDP)"]
        LEN["Lenovo Ubuntu<br/>LENOVO-TX2 (100 Hz UDP)"]
        AP["Wi-Fi Router AP<br/>192.168.100.1"]
    end

    subgraph ENV["Sensing Space"]
        TGT["Moving Target<br/>(Bistatic RF Reflections)"]
    end

    subgraph RX["USB-C RF Front-End"]
        C6["ESP32-C6 DevKitC N16<br/>Promiscuous CSI (64 SC)"]
    end

    subgraph MAC["MacBook Command Center (127.0.0.1:8080)"]
        DEMUX["Per-MAC Demux<br/>MultiLinkRegistry"]
        DSP["aerial_isac.sensing<br/>Phase -> Gram -> 2D FFT -> CFAR -> Kalman"]
        UI["Tactical Web HUD<br/>Radar / RD / Waterfall / Track"]
        FLEET["FleetController<br/>Passwordless SSH"]
    end

    subgraph REMOTE["Remote Access"]
        TS["Tailscale Serve<br/>HTTPS :8443 (Tailnet Only)"]
    end

    PI & LEN & AP -->|"RF + Target Echo"| TGT --> C6
    C6 -->|"USB-C Serial<br/>CSI_DATA CSV"| DEMUX --> DSP --> UI
    UI <-->|"POST /api/fleet"| FLEET
    FLEET -.->|"SSH Start/Stop/Wake"| PI & LEN
    UI <--> TS
```

---

## 4. Signal Processing Chain (Per Link, Per CPI)

Each active transmitter MAC address is demultiplexed into its own sliding Coherent Processing Interval (CPI) buffer of shape `(W, 1, SC)` (`W = 64` packets, `stride = 16`, `SC = 64` subcarriers):

1. **Inter-Packet Phase & CFO Stitching** (`aerial_isac.sensing.corrections.apply_phase_compensation`, mode `band_xcorr_common`, `zero_doppler_anchor=True`):
   - Removes random per-packet oscillator phase jumps and linear Carrier Frequency Offset (CFO) drift so static paths align cleanly at $0\text{ m/s}$ Doppler.
2. **Static Clutter Suppression & 2D Range-Doppler Transform** (`aerial_isac.sensing.rangedoppler.compute_rd`):
   - **Gram-matrix rank-1 clutter removal** (`clutter="gram"`, `svd_num_clutter=1`) cancels strong static LOS and wall/furniture reflections before windowing.
   - **Hann slow-time taper** suppresses Doppler sidelobes.
   - **Delay IFFT (`N=256`) + Doppler FFT (`N=128`)** produces the 2D Range-Doppler magnitude spectrum, squared into power.
3. **Peak Detection & Sub-Bin Refinement** (`aerial_isac.sensing.peak`):
   - **2D CA-CFAR** (`ca_cfar`, `Pfa=1e-6`, cyclic over Doppler & delay) estimates the local noise floor around every cell.
   - **Zero-Doppler Notch** masks `|range_rate| < 0.25 m/s` to reject residual static clutter.
   - **Non-Maximum Suppression** (`local_maximum_mask`) + **Parabolic Refinement** (`parabolic_refine`) extracts sub-bin bistatic path length (m) and range rate (m/s).
4. **Causal Velocity & Range Tracking** (`aerial_isac.sensing.tracking.KalmanPeak1D`):
   - Applies a gated 1D near-constant-velocity Kalman filter to smooth noisy CFAR peaks and reject transient outliers.

---

## 5. Physics & Resolution vs. 5G Aerial Testbed

| Parameter | Local Wi-Fi Setup (ESP32-C6) | NVIDIA 5G Testbed (`aerial-isac-srs-iq`) |
|---|---|---|
| Carrier Frequency | 2.437 GHz (2.4 GHz ISM) | 3.625 GHz (5G NR Band n48) |
| Bandwidth | 20 MHz (64 tones) / 40 MHz HT40 | 100 MHz (272 PRBs, 1632 comb-2 tones) |
| Bistatic Path-Length Resolution ($c/B$) | ~15.0 m (20 MHz) / ~7.5 m (40 MHz) | ~3.0 m |
| Slow-Time Sampling Rate | ~100 Hz (per TX node) | 400 Hz (2.5 ms SRS period) |
| Unambiguous Range Rate ($\pm \frac{1}{2} f_s \lambda$) | $\pm 6.15\text{ m/s}$ | $\pm 16.5\text{ m/s}$ |
| Receive Antennas | 1 (1×1 SISO, no AoA) | 4 (2×2 panel or 1×4 linear array) |
| Compute Host | Apple Silicon MacBook (CPU / MPS) | NVIDIA GH200 (CUDA + Triton dApps) |

---

## 6. Repository Layout

```text
WiSAC/
├── aerial-isac-sdk/           # Upstream NVIDIA Aerial ISAC SDK (Apache-2.0, unmodified)
├── esp32c6_csi_rx/            # ESP-IDF v5.3.2 promiscuous Wi-Fi CSI firmware for ESP32-C6
│   ├── CMakeLists.txt
│   ├── sdkconfig.defaults     # Enables USB-Serial/JTAG console & Wi-Fi CSI
│   └── main/app_main.c        # Auto-channel AP scan + promiscuous CSI_DATA streamer
├── wifi_isac/                 # Local Wi-Fi ISAC Python package & Command Center
│   ├── config.py              # Hardware presets (ESP32-C6, ESP32-S3, AX211) & axis math
│   ├── sources.py             # esp-csi serial/CSV, PicoScenes .npz/.csi, & synthetic CSI
│   ├── processor.py           # Wrapper calling aerial_isac.sensing DSP/CFAR/Kalman
│   ├── fleet.py               # Passwordless SSH FleetController (Start/Stop/Wake/Status)
│   ├── dashboard.py           # Tactical Web Command Center (HUD + Screen Guide + Credits)
│   ├── cli.py                 # CLI: simulate, replay-esp, replay-picoscenes, live-esp, dashboard, tx-beacon
│   ├── tx_beacon_standalone.py# Zero-dependency UDP probe script deployed to Pi 3B & Lenovo
│   └── tests/test_wifi_isac.py# Unit & integration tests
└── docs/
    ├── ARCHITECTURE.md        # This document
    ├── DOCUMENTATION.md       # Operational & developer manual
    ├── CREDITS_AND_LICENSES.md# Full attribution & license notices
    ├── COMMAND_CENTER_README.html # Standalone visual guide to every UI section & label
    └── wifi_isac_architecture.jpg # Graphical architecture diagram
```
