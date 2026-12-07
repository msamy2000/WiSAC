# WiSAC — Operational Documentation & Manual

## 1. Prerequisites & Environment

- **MacBook (Apple Silicon, macOS, Python 3.12):**
  - Virtual environment at `/Users/mohamedsamy/Antigravity/nISAC/.venv` with `aerial-isac-sdk[measured]`, `torch` (MPS), `pyserial`, and `pytest`.
  - Passwordless SSH key (`~/.ssh/id_ed25519`) authorized on `samy@pi` (`192.168.100.90`).
- **ESP32-C6 DevKitC N16 (Passive CSI Receiver):**
  - Connected via a **USB-C data cable** to the bottom **`ESP32C6`** port (`/dev/cu.usbmodem1101` or `/dev/cu.usbmodem101`; check `ls /dev/cu.usbmodem*`).
  - Flashed with `esp32c6_csi_rx` using ESP-IDF v5.3.2 (`~/esp/esp-idf`).
- **Calibrated 3-Node TX Mesh (LiDAR-measured Room 1 coordinates):**
  - **`PI3-TX1`** (Raspberry Pi 3B, `samy@192.168.100.90`, MAC `b8:27:eb:53:97:ac`): South `(0.00, 0.00) m`, `3.79 m` to RX, runs `~/wifi_isac_tx/tx_beacon.py`.
  - **`POCO-F1`** (Android TX Beacon v2.2, `http://192.168.100.20:8081`, MAC `a4:50:46:1c:3f:29`): East `(3.20, 3.65) m`, `4.22 m` to RX.
  - **`SAMSUNG-S22`** (Android TX Beacon v2.2, `http://192.168.100.23:8081`, MAC `7e:03:f9:c7:74:f0`): Far North `(0.00, 8.11) m`, `4.58 m` to RX.
  - **`ESP32-C6 RX`** (MacBook desk): `(-1.02, 3.65) m`.
  - Android TX Beacon v2.2 (`android_tx_app/`) runs a persistent `START_STICKY` foreground service (`PARTIAL_WAKE_LOCK` + `WIFI_MODE_FULL_HIGH_PERF`), broadcasts a UDP `:5501` auto-discovery heartbeat (zero-config IP tracking), and defaults to `60 Hz`.

---

## 2. Launching the Command Center

### Live Mode (ESP32-C6 Hardware)
```bash
cd /Users/mohamedsamy/Antigravity/nISAC
.venv/bin/python -m wifi_isac.cli dashboard \
  --mode live-esp \
  --port /dev/cu.usbmodem1101 \
  --preset esp32c6_live_20mhz \
  --http-port 8080
```
- **Local URL:** `http://127.0.0.1:8080/`
- **Standalone Screen Guide:** `http://127.0.0.1:8080/readme`
- **Tailscale Remote URL (Tailnet-only HTTPS):**
  ```bash
  tailscale serve --bg --https=8443 http://127.0.0.1:8080
  ```
  Open `https://mohameds-macbook-air.taildd5251.ts.net:8443/` from your phone or tablet.  
  To disable remote access: `tailscale serve --https=8443 off`.

### Simulation Mode (No Hardware Needed)
```bash
.venv/bin/python -m wifi_isac.cli dashboard \
  --mode simulate \
  --preset esp32c6_wifi6_20mhz \
  --http-port 8080
```

---

## 3. CLI Subcommands Reference (`python -m wifi_isac.cli`)

| Command | Purpose | Example |
|---|---|---|
| `dashboard` | Launch the live WiSAC Command Center web UI | `... dashboard --mode live-esp --port /dev/cu.usbmodem1101 --preset esp32c6_live_20mhz` |
| `train-ml` | Train the Fusion-Layer 8-CPI temporal MPS room classifier | `... train-ml --data-dir data/recordings --out models/room_classifier.pt --epochs 25` |
| `simulate` | Run offline synthetic Wi-Fi CSI benchmark & save PNG/JSON | `... simulate --preset esp32c6_wifi6_20mhz --out-dir out/wifi_sim` |
| `replay-esp` | Replay a recorded `esp-csi` CSV log file | `... replay-esp --csv capture.csv --preset esp32c6_live_20mhz` |
| `replay-picoscenes` | Replay a PicoScenes `.npz` or `.csi` capture | `... replay-picoscenes --file capture.npz --preset ax211_160mhz` |
| `live-esp` | Headless terminal streaming from ESP32-C6 serial port | `... live-esp --port /dev/cu.usbmodem1101 --preset esp32c6_live_20mhz` |
| `tx-beacon` | Emit steady-rate UDP probe packets from the local host | `... tx-beacon --host 192.168.100.1 --rate-hz 60 --duration 60` |

---

## 4. Available Presets (`wifi_isac/config.py`)

| Preset | Carrier | Bandwidth | Subcarriers | Packet Rate | CPI / Stride | Typical Use |
|---|---|---|---|---|---|---|
| `esp32c6_live_20mhz` | 2.437 GHz | 20 MHz | 64 | 60–100 Hz | 64 / 16 | Live ESP32-C6 promiscuous sniffer |
| `esp32c6_wifi6_20mhz` | 2.437 GHz | 20 MHz | 242 | 100 Hz | 64 / 16 | Wi-Fi 6 HE-LTF simulation / capture |
| `esp32c6_40mhz` | 2.437 GHz | 40 MHz | 114 | 100 Hz | 64 / 16 | Legacy 802.11n HT40 |
| `esp32_40mhz` | 2.437 GHz | 40 MHz | 114 | 100 Hz | 64 / 16 | ESP32-S3 HT40 |
| `esp32_20mhz` | 2.437 GHz | 20 MHz | 52 | 100 Hz | 64 / 16 | ESP32-S3 HT20 |
| `ax211_160mhz` | 5.25 GHz | 160 MHz | 468 (2×2) | 200 Hz | 128 / 32 | Intel AX210/AX211 + PicoScenes |
| `ax211_80mhz` | 5.21 GHz | 80 MHz | 234 (2×2) | 200 Hz | 128 / 32 | Intel AX210/AX211 80 MHz |

---

## 5. HTTP Control & Telemetry API

All endpoints are served by `wifi_isac/dashboard.py` (default `127.0.0.1:8080`):

- **`GET /`** — Serves the WiSAC Command Center UI (Live HUD with `Ops Dark` / `RF Lab Light` toggle, `ISAC → WiSAC` Briefing & Live Signal-Path Trace, Field Guide, and Credits & Licenses tabs).
- **`GET /readme`** — Serves the standalone HTML Screen Guide (`docs/COMMAND_CENTER_README.html`).
- **`GET /download/wisac-tx-beacon.apk`** — Downloads the signed Android TX Beacon v2.2 APK for sideloading onto Android phones.
- **`GET /api/state[?mac=<mac>]`** — Returns JSON telemetry for the selected (or highest-rate) TX link, plus multistatic fusion (`fusion`), per-link CFR (`cfr_power_db`, `cfr_avg_db`), M-of-N confirmation (`confirmed_lock`), static presence (`presence_score_db`, `static_presence`), live ML room classification (`ml`), and 2D Channel Charting estimate (`charting`).
- **`GET /api/fleet`** — Polls `PI3-TX1` over passwordless SSH and `POCO-F1` / `SAMSUNG-S22` over HTTP `:8081` (auto-discovered via UDP `:5501`) and returns online/TX/rate status.
- **`POST /api/fleet`** — Executes a remote TX mesh control action:
  ```json
  {"node": "pi" | "poco" | "s22" | "all", "action": "start" | "stop" | "status", "rate_hz": 60}
  ```
- **`GET /api/ml`** — Returns loaded Fusion-Layer MPS model status, classes, and current room activity inference.
- **`POST /api/record`** — Starts or stops labeled multi-link Range-Doppler dataset recording (`data/recordings/`):
  ```json
  {"action": "start" | "stop", "label": "EMPTY" | "WALKING" | "FOUR_ADULTS" | "...", "duration_s": 60}
  ```
- **`GET /api/charting`** — Returns 2D Channel Charting model status, pinned anchor count, walk-frame count, and latest `(x, y)` estimate.
- **`POST /api/charting/anchor`** — Captures a 3-second labeled CSI fingerprint at a tapped Room 1 `(x_m, y_m)` coordinate.
- **`POST /api/charting/walk`** — Starts/stops a 60-second unlabeled free-walk CSI capture for self-supervised triplet + velocity-limit training.
- **`POST /api/charting/train`** — Trains `ChannelChartNet` on Apple Silicon MPS from saved anchors + walk trajectories (`models/channel_chart.pt`).

---

## 6. Reflashing the ESP32-C6 Firmware

If you ever edit `esp32c6_csi_rx/main/app_main.c` (for example, to pin a fixed Wi-Fi channel):
1. Stop the live dashboard so `/dev/cu.usbmodem*` is free.
2. Build and flash:
   ```bash
   source ~/esp/esp-idf/export.sh
   cd /Users/mohamedsamy/Antigravity/nISAC/esp32c6_csi_rx
   idf.py -p /dev/cu.usbmodem1101 build flash
   ```
3. Restart the dashboard.

---

## 7. Running Tests

```bash
cd /Users/mohamedsamy/Antigravity/nISAC
PYTHONPATH=. .venv/bin/pytest -q wifi_isac/tests/test_wifi_isac.py
```

---

## 8. Troubleshooting

- **No `/dev/cu.usbmodem*` detected or port changed:** macOS can re-enumerate the USB-C port between `/dev/cu.usbmodem101` and `/dev/cu.usbmodem1101` after unplugging/replugging. Run `ls /dev/cu.usbmodem*` and pass the active path to `--port`. Ensure the cable is plugged into the bottom **`ESP32C6`** port (not `CH343`) and is a USB-C **data** cable.
- **Link shows `STANDBY` (`score = 0.0`):** Any link delivering `< 25 Hz` (such as background AP beacons or a stopped TX node) is intentionally gated to `STANDBY` to prevent Doppler aliasing false alarms. Click **▶ Start All TX** in Fleet Control to run the 3-node mesh at `60 Hz`.
- **Android TX node (`POCO-F1` / `SAMSUNG-S22`) stops in background:** Ensure Android TX Beacon **v2.2** is installed (`/download/wisac-tx-beacon.apk`), keep Battery Optimization set to **Unrestricted** for the app, and confirm the phone is on the same `192.168.100.x` Wi-Fi subnet so UDP `:5501` auto-discovery reaches the MacBook.
- **Tailscale URL says unavailable:** Confirm `tailscale serve status` lists `https://...:8443 -> http://127.0.0.1:8080` and that the dashboard process is running.
