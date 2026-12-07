# WiSAC — Pre-Release & Community Showcase Checklist

## LinkedIn Follow-Up Reminder
- **Contact:** Mauro Belgiovine — https://www.linkedin.com/in/mauro-belgiovine  
  *(NVIDIA Aerial ISAC SDK 1.1 release post & co-author of `arXiv:2512.06493`)*
- **When to reply:** Once the GitHub repo is published, sanitized, and live ML / demo recordings are verified.

---

## Pre-GitHub Publication Checklist
- [ ] **Sanitize personal network details** — move hardcoded LAN IPs, SSH targets, MACs, and Tailscale hostname (`192.168.100.1`, `samy@pi`, `samy@lenovo`, `mohameds-macbook-air.taildd5251.ts.net`) out of `wifi_isac/fleet.py`, `wifi_isac/dashboard.py`, and `docs/DOCUMENTATION.md` into an untracked `fleet.local.json` (with a clean `fleet.example.json` template).
- [ ] **Remove personal floorplan** — replace `wifi_isac/assets/house_map.png` in the public repo with a generic example floorplan (keep your personal Xiaomi S40 map untracked locally).
- [ ] **Record & train a demo ML model** — capture 15–30 s clips (`EMPTY`, `WALKING`, `RUNNING`) on `PI3-TX1`, run `python -m wifi_isac.cli train-ml`, and record validation accuracy.
- [ ] **Capture a short demo GIF / screenshot** — show the live Command Center detecting a walk/run on `PI3-TX1` next to the `ESP32-C6` hardware.
- [ ] **Verify Apache-2.0 compliance** — confirm `README.md`, `LICENSE`, `NOTICE`, and `docs/CREDITS_AND_LICENSES.md` are intact and `aerial-isac-sdk/` is not vendored (`.gitignore` already excludes it).
- [ ] **Publish to GitHub & reply to Mauro Belgiovine's post** with the repo link and a concise summary of adapting Aerial ISAC SDK 1.1 from 5G/CUDA to Apple Silicon + ESP32-C6 Wi-Fi CSI.
