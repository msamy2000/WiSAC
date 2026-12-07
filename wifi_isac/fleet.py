"""Passwordless SSH fleet controller for the local Wi-Fi ISAC TX mesh."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

DISCOVERY_UDP_PORT = 5501


def _lookup_arp_mac(ip: str) -> str | None:
    """Resolve current LAN MAC address for ``ip`` via macOS/Linux ``arp -n``."""
    try:
        proc = subprocess.run(
            ["arp", "-n", ip],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        m = re.search(r"([0-9a-fA-F]{1,2}(?::[0-9a-fA-F]{1,2}){5})", proc.stdout or "")
        if m:
            parts = [p.zfill(2).lower() for p in m.group(1).split(":")]
            return ":".join(parts)
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class FleetNode:
    """One remote TX illuminator node managed by the MacBook Command Center."""

    node_id: str
    label: str
    ssh_target: str
    mac: str
    tag: str
    can_wake: bool = False
    wake_via_ssh: str | None = None
    wake_cmd: str | None = None
    http_url: str | None = None  # If set, controls an Android TX Beacon over HTTP instead of SSH


DEFAULT_FLEET: dict[str, FleetNode] = {
    "pi": FleetNode(
        node_id="pi",
        label="PI3-TX1",
        ssh_target="samy@pi",
        mac="b8:27:eb:53:97:ac",
        tag="PI3",
        can_wake=False,
    ),
    "poco": FleetNode(
        node_id="poco",
        label="POCO-F1",
        ssh_target="http://192.168.100.20:8081",
        mac="a4:50:46:1c:3f:29",
        tag="POCO",
        http_url="http://192.168.100.20:8081",
    ),
    "s22": FleetNode(
        node_id="s22",
        label="SAMSUNG-S22",
        ssh_target="http://192.168.100.23:8081",
        mac="7e:03:f9:c7:74:f0",
        tag="S22",
        http_url="http://192.168.100.23:8081",
    ),
}


def _ssh_run(target: str, cmd: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Run a non-interactive SSH command using passwordless key auth."""
    try:
        proc = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                "-o",
                "StrictHostKeyChecking=accept-new",
                target,
                cmd,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, "SSH timed out"
    except Exception as exc:
        return False, str(exc)


class FleetController:
    """Orchestrates Start/Stop/Wake/Status + UDP :5501 auto-discovery for Android TX nodes."""

    def __init__(
        self,
        nodes: dict[str, FleetNode] | None = None,
        target_host: str = "192.168.100.1",
        *,
        enable_discovery: bool = True,
        on_discover: Callable[[str, str], None] | None = None,
    ) -> None:
        self.nodes = dict(nodes) if nodes is not None else dict(DEFAULT_FLEET)
        self.target_host = target_host
        self._lock = threading.Lock()
        self._on_discover = on_discover
        if enable_discovery:
            t = threading.Thread(target=self._discovery_loop, daemon=True, name="WiSAC-Discovery")
            t.start()

    def _register_discovered_android(self, ip: str, port: int, model: str) -> None:
        m_up = model.upper()
        if "POCO" in m_up or "BERYLLIUM" in m_up:
            nid, label, tag = "poco", "POCO-F1", "POCO"
        elif "S901" in m_up or "S906" in m_up or "S908" in m_up or "S22" in m_up or "SM-S" in m_up:
            nid, label, tag = "s22", "SAMSUNG-S22", "S22"
        else:
            clean = re.sub(r"[^A-Z0-9]+", "-", m_up).strip("-") or f"ANDROID-{ip.split('.')[-1]}"
            nid = f"android_{ip.split('.')[-1]}"
            label = clean[:18]
            tag = clean[:8]

        url = f"http://{ip}:{port}"
        mac = _lookup_arp_mac(ip)
        with self._lock:
            existing = self.nodes.get(nid)
            final_mac = mac or (existing.mac if existing else "unknown")
            if existing is None or existing.http_url != url or (mac and existing.mac != mac):
                self.nodes[nid] = FleetNode(
                    node_id=nid,
                    label=label,
                    ssh_target=url,
                    mac=final_mac,
                    tag=tag,
                    http_url=url,
                )
        if self._on_discover and mac:
            try:
                self._on_discover(mac, label)
            except Exception:
                pass

    def _discovery_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", DISCOVERY_UDP_PORT))
            while True:
                data, addr = sock.recvfrom(1024)
                try:
                    payload = json.loads(data.decode("utf-8", errors="ignore"))
                    if payload.get("wisac_tx"):
                        self._register_discovered_android(
                            ip=str(addr[0]),
                            port=int(payload.get("port", 8081)),
                            model=str(payload.get("model", "Android")),
                        )
                except Exception:
                    continue
        except Exception:
            return
        finally:
            sock.close()

    def node_status(self, node_id: str) -> dict[str, Any]:
        node = self.nodes[node_id]
        if node.http_url:
            try:
                with urllib.request.urlopen(f"{node.http_url}/status", timeout=2.5) as r:
                    d = json.loads(r.read().decode("utf-8"))
                running = bool(d.get("running", False))
                rate = d.get("rate_hz", 100)
                sent = d.get("sent", 0)
                return {
                    "id": node.node_id,
                    "label": node.label,
                    "ssh_target": node.http_url,
                    "mac": node.mac,
                    "can_wake": False,
                    "online": True,
                    "tx_running": running,
                    "pid": None,
                    "detail": f"TX ACTIVE ({rate} Hz, {sent} pkts)" if running else "ONLINE / IDLE",
                }
            except Exception:
                return {
                    "id": node.node_id,
                    "label": node.label,
                    "ssh_target": node.http_url,
                    "mac": node.mac,
                    "can_wake": False,
                    "online": False,
                    "tx_running": False,
                    "pid": None,
                    "detail": "OFFLINE / APP CLOSED",
                }
        ok, out = _ssh_run(
            node.ssh_target,
            "echo ONLINE; pgrep -f '[w]ifi_isac_tx/tx_beacon.py' | head -n 1 || true",
        )
        if not ok or "ONLINE" not in out:
            return {
                "id": node.node_id,
                "label": node.label,
                "ssh_target": node.ssh_target,
                "mac": node.mac,
                "can_wake": node.can_wake,
                "online": False,
                "tx_running": False,
                "pid": None,
                "detail": "SLEEPING / OFFLINE",
            }
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip() != "ONLINE"]
        pid = int(lines[0]) if lines and lines[0].isdigit() else None
        return {
            "id": node.node_id,
            "label": node.label,
            "ssh_target": node.ssh_target,
            "mac": node.mac,
            "can_wake": node.can_wake,
            "online": True,
            "tx_running": pid is not None,
            "pid": pid,
            "detail": f"TX ACTIVE (PID {pid})" if pid is not None else "ONLINE / IDLE",
        }

    def status_all(self) -> list[dict[str, Any]]:
        ids = list(self.nodes.keys())
        with ThreadPoolExecutor(max_workers=max(1, len(ids))) as pool:
            return list(pool.map(self.node_status, ids))

    def start_tx(self, node_id: str, rate_hz: float = 60.0) -> tuple[bool, str]:
        node = self.nodes[node_id]
        rate = max(10.0, min(400.0, float(rate_hz)))
        if node.http_url:
            try:
                with urllib.request.urlopen(f"{node.http_url}/start?rate={int(rate)}", timeout=3.0) as r:
                    d = json.loads(r.read().decode("utf-8"))
                return bool(d.get("running", False)), f"{node.label} TX started at {int(rate)} Hz (Android HTTP)"
            except Exception as exc:
                return False, f"{node.label} unreachable: {exc}"
        log_name = f"{node.node_id}_tx.log"
        # Stop any existing beacon in a separate SSH call so pkill never kills
        # the shell launching the new nohup process.
        self.stop_tx(node_id)
        cmd = (
            f"nohup python3 ~/wifi_isac_tx/tx_beacon.py --host {self.target_host} "
            f"--rate-hz {rate:.1f} --tag {node.tag} > ~/wifi_isac_tx/{log_name} 2>&1 < /dev/null & "
            "echo $!"
        )
        ok, out = _ssh_run(node.ssh_target, cmd, timeout_s=8.0)
        if ok and out.strip():
            return True, f"{node.label} TX started at {rate:.0f} Hz (PID {out.strip().splitlines()[-1]})"
        return False, f"{node.label} failed to start TX: {out or 'unreachable'}"

    def stop_tx(self, node_id: str) -> tuple[bool, str]:
        node = self.nodes[node_id]
        if node.http_url:
            try:
                with urllib.request.urlopen(f"{node.http_url}/stop", timeout=3.0):
                    return True, f"{node.label} TX stopped"
            except Exception as exc:
                return False, f"{node.label} unreachable: {exc}"
        ok, out = _ssh_run(
            node.ssh_target,
            "pkill -f '[w]ifi_isac_tx/tx_beacon.py' 2>/dev/null || true; echo STOPPED",
            timeout_s=6.0,
        )
        if ok and "STOPPED" in out:
            return True, f"{node.label} TX stopped"
        return False, f"{node.label} unreachable: {out}"

    def wake_node(self, node_id: str) -> tuple[bool, str]:
        node = self.nodes[node_id]
        if not node.can_wake or not node.wake_via_ssh or not node.wake_cmd:
            return False, f"{node.label} does not support Wake-on-LAN"
        ok, out = _ssh_run(node.wake_via_ssh, node.wake_cmd, timeout_s=8.0)
        if ok:
            return True, f"Magic Packet sent to {node.label} via {node.wake_via_ssh}"
        return False, f"Failed to wake {node.label}: {out}"

    def execute(self, node: str, action: str, rate_hz: float = 60.0) -> dict[str, Any]:
        """Run an action ('start', 'stop', 'wake', 'status') on one node or 'all'."""
        action = action.lower().strip()
        node = node.lower().strip()
        messages: list[str] = []
        ok_all = True

        if action == "status":
            return {"ok": True, "messages": ["Fleet status refreshed"], "fleet": self.status_all()}

        targets = list(self.nodes.keys()) if node == "all" else [node]
        for nid in targets:
            if nid not in self.nodes:
                ok_all = False
                messages.append(f"Unknown node: {nid}")
                continue
            if action == "start":
                ok, msg = self.start_tx(nid, rate_hz=rate_hz)
            elif action == "stop":
                ok, msg = self.stop_tx(nid)
            elif action == "wake":
                ok, msg = self.wake_node(nid)
            else:
                ok, msg = False, f"Unknown action: {action}"
            ok_all = ok_all and ok
            messages.append(msg)

        return {"ok": ok_all, "messages": messages, "fleet": self.status_all()}
