#!/usr/bin/env python3
"""Zero-dependency steady-rate Wi-Fi UDP illuminator for Raspberry Pi 3B / Lenovo TX nodes."""

from __future__ import annotations

import argparse
import socket
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Steady-rate UDP probe transmitter for Wi-Fi ISAC")
    parser.add_argument("--host", required=True, help="Target IP (router gateway or receiver IP)")
    parser.add_argument("--port", type=int, default=5500, help="UDP destination port (default: 5500)")
    parser.add_argument("--rate-hz", type=float, default=100.0, help="Packet rate in Hz (default: 100)")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to run (0 = until Ctrl+C)")
    parser.add_argument("--tag", default="TX", help="Short label embedded in payload")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    payload = f"ISAC_PROBE_{args.tag}_".encode("ascii") * 4
    period = 1.0 / args.rate_hz
    t_end = time.monotonic() + args.duration if args.duration > 0 else float("inf")
    count = 0
    print(f"[{args.tag}] Sending UDP probes -> {args.host}:{args.port} at {args.rate_hz:.1f} Hz...")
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
        print(f"[{args.tag}] Done. Sent {count} probes.")


if __name__ == "__main__":
    main()
