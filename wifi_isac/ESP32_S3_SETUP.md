# ESP32-S3 Plug-and-Play Setup (`esp-csi` + MacBook + Pi 3B / Lenovo Mesh)

Follow these steps once your **ESP32-S3** USB-C board arrives to connect it directly to your MacBook and start live Wi-Fi ISAC sensing.

---

## 1. Flash `esp-csi` onto the ESP32-S3 (one-time)

1. Plug the ESP32-S3 into your MacBook via USB-C and find its serial port:
   ```bash
   ls /dev/cu.usbmodem*
   ```
2. Install Espressif's `esp-idf` (v5.x) if not already installed, then clone `esp-csi`:
   ```bash
   git clone --recursive https://github.com/espressif/esp-csi.git
   cd esp-csi/examples/get-started/csi_recv_router
   idf.py set-target esp32s3
   idf.py menuconfig   # Set Wi-Fi SSID/Password (2.4 GHz), 921600 baud USB-Serial/JTAG, HT40 if supported
   idf.py -p /dev/cu.usbmodem1101 flash
   ```
   *(Tip: `csi_recv_router` connects to your 2.4 GHz router and logs `CSI_DATA,...` for incoming packets over USB-C at 921,600 baud.)*

---

## 2. Start the TX Illuminators (Already Deployed on Pi 3B & Lenovo)

Both your Raspberry Pi 3B (`samy@pi`) and Ubuntu Lenovo (`samy@lenovo`) already have `~/wifi_isac_tx/tx_beacon.py` installed.

- **On Raspberry Pi 3B (Corner A):**
  ```bash
  ssh samy@pi "python3 ~/wifi_isac_tx/tx_beacon.py --host <ROUTER_OR_ESP32_IP> --rate-hz 100 --tag PI3"
  ```
- **On Lenovo Ubuntu (Corner B):**
  ```bash
  ssh samy@lenovo "python3 ~/wifi_isac_tx/tx_beacon.py --host <ROUTER_OR_ESP32_IP> --rate-hz 100 --tag LENOVO"
  ```

---

## 3. Launch the Live Dashboard on Your MacBook

### Test right now (no hardware needed — synthetic mode):
```bash
cd /Users/mohamedsamy/Antigravity/nISAC
.venv/bin/python -m wifi_isac.cli dashboard --mode simulate --preset esp32_40mhz --http-port 8080
```
Then open **http://127.0.0.1:8080/** in your browser.

### Live mode (once ESP32-S3 is plugged in):
```bash
cd /Users/mohamedsamy/Antigravity/nISAC
.venv/bin/python -m wifi_isac.cli dashboard \
  --mode live-esp \
  --port /dev/cu.usbmodem1101 \
  --preset esp32_40mhz \
  --http-port 8080
```
*(Optional: pass `--mac aa:bb:cc:dd:ee:ff` to lock onto a single TX node such as the Pi 3B or Lenovo.)*
