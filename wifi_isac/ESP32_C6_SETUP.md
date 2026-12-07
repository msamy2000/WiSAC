# ESP32-C6 DevKitC N16 Plug-and-Play Setup (`esp-csi` + MacBook + Pi 3B / Lenovo Mesh)

Follow these steps as soon as your **ESP32-C6 DevKitC N16** arrives to connect it to your MacBook and start live Wi-Fi 6 ISAC sensing.

---

## 1. Plug Into Your MacBook (Dual USB-C)

Your **ESP32-C6 DevKitC N16** has **two USB-C ports**:
- **`USB` (native USB-Serial/JTAG):** Appears as `/dev/cu.usbmodem*` on macOS — recommended for high-speed CSI streaming (no external UART bridge bottleneck).
- **`UART` / `COM`:** Appears as `/dev/cu.usbserial-*` or `/dev/cu.wchusbserial*` (works too at 921,600 baud).

Plug a **USB-C data cable** into the **`USB`** port and check its device name:
```bash
ls /dev/cu.usbmodem* /dev/cu.usbserial* 2>/dev/null
```

---

## 2. Flash `esp-csi` onto the ESP32-C6 (one-time)

1. Install Espressif's **ESP-IDF v5.x** (if not already installed on your Mac):
   ```bash
   brew install cmake ninja dfu-util ccache
   git clone -b v5.3.1 --recursive https://github.com/espressif/esp-idf.git ~/esp/esp-idf
   cd ~/esp/esp-idf && ./install.sh esp32c6
   source ~/esp/esp-idf/export.sh
   ```
2. Clone `esp-csi`, configure for **ESP32-C6**, and flash:
   ```bash
   git clone --recursive https://github.com/espressif/esp-csi.git ~/esp/esp-csi
   cd ~/esp/esp-csi/examples/get-started/csi_recv_router
   idf.py set-target esp32c6
   idf.py menuconfig
   ```
   In `menuconfig`:
   - **Example Connection Configuration:** Enter your 2.4 GHz Wi-Fi SSID & Password.
   - **Component config → ESP System Settings → Channel for console output:** Select `USB Serial/JTAG Controller` (if using the `USB` port) or `Default: UART0` at `921600` baud (if using `UART`).
   - **Wi-Fi CSI:** Enable `CSI` (`CONFIG_ESP_WIFI_CSI_ENABLED=y`).

3. Flash and verify `CSI_DATA,...` lines:
   ```bash
   idf.py -p /dev/cu.usbmodem1101 flash monitor
   ```
   Press `Ctrl+]` to exit `monitor` once you see `CSI_DATA,...` streaming.

---

## 3. Start the TX Illuminators (Pi 3B & Lenovo)

- **Raspberry Pi 3B (Corner A — already deployed):**
  ```bash
  ssh samy@pi "python3 ~/wifi_isac_tx/tx_beacon.py --host <ROUTER_OR_ESP32_IP> --rate-hz 100 --tag PI3"
  ```
- **Lenovo Ubuntu (Corner B — copy once awake, then run):**
  ```bash
  ssh samy@lenovo "mkdir -p ~/wifi_isac_tx" && scp wifi_isac/tx_beacon_standalone.py samy@lenovo:~/wifi_isac_tx/tx_beacon.py
  ssh samy@lenovo "python3 ~/wifi_isac_tx/tx_beacon.py --host <ROUTER_OR_ESP32_IP> --rate-hz 100 --tag LENOVO"
  ```

---

## 4. Launch the Live Dashboard on Your MacBook

### Test now (simulation mode, no hardware needed):
```bash
cd /Users/mohamedsamy/Antigravity/nISAC
.venv/bin/python -m wifi_isac.cli dashboard --mode simulate --preset esp32c6_wifi6_20mhz --http-port 8080
```

### Live mode (when ESP32-C6 is plugged in):
```bash
cd /Users/mohamedsamy/Antigravity/nISAC
.venv/bin/python -m wifi_isac.cli dashboard \
  --mode live-esp \
  --port /dev/cu.usbmodem1101 \
  --preset esp32c6_wifi6_20mhz \
  --http-port 8080
```
Open **http://127.0.0.1:8080/** in your browser!
*(Switch to `--preset esp32c6_40mhz` if your router is operating in 40 MHz 802.11n HT40 mode, and optionally add `--mac <tx_mac>` to isolate a single TX node.)*
