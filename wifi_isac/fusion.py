"""Multistatic 2D velocity solver and multi-link spatial fusion for WiSAC.

Combines per-MAC bistatic range-rates and activity scores across spatially
separated TX nodes (PI3-TX1, POCO-F1, SAMSUNG-S22, routers) into:
  1. Cross-link consensus activity score & room state
  2. Weighted 2D spatial hot-zone centroid on the apartment floorplan
  3. Least-squares 2D velocity vector v = (vx, vy) from multistatic range-rates:
        rate_i = (u_tx_i + u_rx) . v
     with condition-number gating and outlier rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NodeGeo:
    """Floorplan coordinates (x, y in [0, 1]) + calibrated metric (x_m, y_m) in metres."""

    mac: str
    label: str
    x: float
    y: float
    x_m: float = 0.0
    y_m: float = 0.0


# Calibrated from iPhone LiDAR Measure (Room 1):
#   PI3 <-> S22 = 8.11 m | PI3 <-> POCO = 4.85 m | S22 <-> POCO = 5.49 m | POCO <-> RX = 4.22 m
DEFAULT_RX_GEO = NodeGeo(
    mac="ac:eb:e6:da:07:a4", label="ESP32-C6 RX", x=0.060, y=0.620, x_m=-1.02, y_m=3.65
)

DEFAULT_TX_GEO: dict[str, NodeGeo] = {
    "b8:27:eb:53:97:ac": NodeGeo("b8:27:eb:53:97:ac", "PI3-TX1", 0.105, 0.860, x_m=0.00, y_m=0.00),
    "a4:50:46:1c:3f:29": NodeGeo("a4:50:46:1c:3f:29", "POCO-F1", 0.295, 0.620, x_m=3.20, y_m=3.65),
    "7e:03:f9:c7:74:f0": NodeGeo("7e:03:f9:c7:74:f0", "SAMSUNG-S22", 0.160, 0.280, x_m=0.00, y_m=8.11),
    "d8:07:b6:33:03:f8": NodeGeo("d8:07:b6:33:03:f8", "HOMEAP-EXT", 0.295, 0.580, x_m=3.20, y_m=4.10),
    "14:46:58:db:d7:4c": NodeGeo("14:46:58:db:d7:4c", "MAIN-ONT", 0.640, 0.530, x_m=8.50, y_m=4.60),
}


def _unit2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-9)


def solve_2d_velocity(
    target_xy: tuple[float, float],
    rx_xy: tuple[float, float],
    tx_measurements: list[tuple[tuple[float, float], float]],
    *,
    max_res_mps: float = 1.8,
    max_speed_mps: float = 8.0,
) -> tuple[float, float] | None:
    """Solve 2D velocity vector (vx, vy) from >= 2 multistatic bistatic range-rates.

    For each link i, the bistatic path length rate is:
        p_dot_i = (u_tx_i + u_rx) . v
    where u_tx_i points from TX_i toward the target, and u_rx points from RX
    toward the target.
    """
    if len(tx_measurements) < 2:
        return None

    x = np.asarray(target_xy, dtype=np.float64)
    rx = np.asarray(rx_xy, dtype=np.float64)
    u_rx = _unit2(x - rx)

    rows: list[np.ndarray] = []
    b_list: list[float] = []
    for tx_xy, rate_mps in tx_measurements:
        if not np.isfinite(rate_mps):
            continue
        tx = np.asarray(tx_xy, dtype=np.float64)
        u_tx = _unit2(x - tx)
        rows.append(u_tx + u_rx)
        b_list.append(float(rate_mps))

    if len(b_list) < 2:
        return None

    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)

    while len(b) >= 2:
        if float(np.linalg.cond(A)) > 35.0:
            return None
        v, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = np.abs(A @ v - b)
        if float(np.max(res)) <= max_res_mps or len(b) == 2:
            speed = float(np.linalg.norm(v))
            if speed <= max_speed_mps:
                return (round(float(v[0]), 3), round(float(v[1]), 3))
            return None
        worst = int(np.argmax(res))
        A = np.delete(A, worst, axis=0)
        b = np.delete(b, worst, axis=0)
    return None


class MultistaticFuser:
    """Fuses per-link WiSAC telemetry into a unified 2D floorplan track & state."""

    def __init__(
        self,
        *,
        rx_geo: NodeGeo = DEFAULT_RX_GEO,
        tx_geo: dict[str, NodeGeo] | None = None,
        min_rate_hz: float = 25.0,
    ) -> None:
        self.rx_geo = rx_geo
        self.tx_geo = dict(tx_geo) if tx_geo is not None else dict(DEFAULT_TX_GEO)
        self.min_rate_hz = min_rate_hz

    def fuse(self, link_items: list[dict[str, Any]], *, is_simulate: bool = False) -> dict[str, Any]:
        """Fuse live snapshots across all known TX links.

        Each item in ``link_items`` should contain:
        ``mac``, ``label``, ``pkt_rate_hz``, ``activity_score``, ``confirmed_lock``,
        ``static_presence``, ``trk_rr``.
        """
        eligible = [
            it for it in link_items
            if (is_simulate or float(it.get("pkt_rate_hz", 0.0)) >= self.min_rate_hz)
        ]
        if not eligible:
            return {
                "fused_level": "STANDBY",
                "fused_score": 0.0,
                "active_links": 0,
                "agreeing_links": 0,
                "static_presence": False,
                "hot_xy": None,
                "vel_xy": None,
                "speed_mps": None,
                "heading_deg": None,
            }

        scores = [float(it.get("activity_score", 0.0)) for it in eligible]
        locks = [bool(it.get("confirmed_lock", False)) for it in eligible]
        presences = [bool(it.get("static_presence", False)) for it in eligible]

        agreeing = sum(1 for sc, lk in zip(scores, locks) if lk or sc >= 25.0)
        any_presence = any(presences)

        # Consensus score: reward multi-link agreement, dampen isolated single-link noise
        max_sc = max(scores)
        if len(eligible) >= 2 and agreeing >= 2:
            top2 = sorted(scores, reverse=True)[:2]
            fused_score = 0.6 * top2[0] + 0.4 * top2[1]
        elif len(eligible) >= 2 and agreeing == 1 and not any(locks):
            # Single unconfirmed link spike when other high-rate links are quiet
            fused_score = 0.65 * max_sc
        else:
            fused_score = max_sc

        if fused_score >= 60.0:
            fused_level = "HIGH ACTIVITY"
        elif fused_score >= 25.0:
            fused_level = "WALKING"
        elif any_presence:
            fused_level = "OCCUPIED"
        else:
            fused_level = "QUIET"

        # Compute 2D hot-zone centroid (normalized for floorplan + metric for exact 2D velocity)
        w_sum = 0.0
        hx = 0.0
        hy = 0.0
        hx_m = 0.0
        hy_m = 0.0
        vel_meas: list[tuple[tuple[float, float], float]] = []

        for it in eligible:
            mac = str(it.get("mac", "")).lower()
            geo = self.tx_geo.get(mac)
            if geo is None:
                continue
            sc = float(it.get("activity_score", 0.0))
            pres = bool(it.get("static_presence", False))
            w = sc if sc >= 15.0 else (18.0 if pres else 0.0)
            if w > 0.0:
                # Bistatic Fresnel midpoint lies halfway between RX and TX
                mx = 0.5 * (self.rx_geo.x + geo.x)
                my = 0.5 * (self.rx_geo.y + geo.y)
                hx += w * mx
                hy += w * my
                hx_m += w * (0.5 * (self.rx_geo.x_m + geo.x_m))
                hy_m += w * (0.5 * (self.rx_geo.y_m + geo.y_m))
                w_sum += w

            rr = it.get("trk_rr")
            if rr is not None and (bool(it.get("confirmed_lock", False)) or sc >= 25.0):
                vel_meas.append(((geo.x_m, geo.y_m), float(rr)))

        hot_xy: list[float] | None = None
        vel_xy: list[float] | None = None
        speed_mps: float | None = None
        heading_deg: float | None = None

        if w_sum > 0.0:
            hot_pt = (hx / w_sum, hy / w_sum)
            hot_pt_m = (hx_m / w_sum, hy_m / w_sum)
            hot_xy = [round(hot_pt[0], 4), round(hot_pt[1], 4)]
            v2 = solve_2d_velocity(hot_pt_m, (self.rx_geo.x_m, self.rx_geo.y_m), vel_meas)
            if v2 is not None:
                vel_xy = [v2[0], v2[1]]
                speed_mps = round(float(np.hypot(v2[0], v2[1])), 2)
                heading_deg = round(float(np.degrees(np.arctan2(v2[1], v2[0]))), 1)

        return {
            "fused_level": fused_level,
            "fused_score": round(float(fused_score), 1),
            "active_links": len(eligible),
            "agreeing_links": agreeing,
            "static_presence": any_presence,
            "hot_xy": hot_xy,
            "vel_xy": vel_xy,
            "speed_mps": speed_mps,
            "heading_deg": heading_deg,
        }
