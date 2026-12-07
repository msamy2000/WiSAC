"""Futuristic Tactical Command Center web dashboard for wifi_isac (simulate & live-esp)."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from .charting import (
    LiveChannelCharter,
    build_csi_fingerprint,
    charting_summary,
    save_anchor_capture,
    save_walk_capture,
    train_channel_chart,
)
from .config import WifiCsiConfig
from .fleet import FleetController
from .fusion import MultistaticFuser
from .ml import (
    LiveRdClassifier,
    current_room_geometry,
    delete_recording,
    fuse_rd_frames,
    list_recent_clips,
    list_recordings,
    normalize_rd_frame,
    retag_recording,
    sanitize_label,
    save_labeled_clip,
    train_classifier,
)
from .processor import CpiDetection, WifiIsacProcessor
from .sources import generate_synthetic_wifi_csi, iter_esp_csi_serial

KNOWN_NODE_LABELS: dict[str, str] = {
    "b8:27:eb:53:97:ac": "PI3-TX1",
    "a4:50:46:1c:3f:29": "POCO-F1",
    "7e:03:f9:c7:74:f0": "SAMSUNG-S22",
    "14:46:58:db:d7:4c": "MAIN-ONT",
    "14:46:58:db:d7:4f": "MAIN-ONT-2",
    "d8:07:b6:33:03:f8": "HOMEAP-EXT",
}

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WiSAC — Command Center</title>
<link rel="icon" type="image/png" href="/assets/wisac_mark.png" />
<style>
  :root {
    color-scheme: dark;
    accent-color: #38bdf8;
    --bg: #05080f;
    --surface: rgba(13, 19, 31, 0.78);
    --surface-solid: #0d131f;
    --surface-elevated: rgba(20, 29, 46, 0.82);
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --border-accent: rgba(56, 189, 248, 0.42);
    --cyan: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f43f5e;
    --text: #f1f5f9;
    --text-secondary: #94a3b8;
    --muted: #64748b;
    --radius-lg: 16px;
    --radius-md: 12px;
    --radius-sm: 8px;
    --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
    --font-mono: "SF Mono", "JetBrains Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    --scrollbar-thumb: #475569;
    --scrollbar-track: #0b111c;
    --canvas-bg: #04070d;
  }

  /* Publication-grade RF Lab Light Theme (NVIDIA/IEEE Matplotlib aesthetic) */
  :root[data-theme="light"] {
    color-scheme: light;
    accent-color: #0284c7;
    --bg: #f1f5f9;
    --surface: rgba(255, 255, 255, 0.94);
    --surface-solid: #ffffff;
    --surface-elevated: #ffffff;
    --border: rgba(15, 23, 42, 0.12);
    --border-strong: rgba(15, 23, 42, 0.24);
    --border-accent: rgba(2, 132, 199, 0.45);
    --cyan: #0284c7;
    --green: #059669;
    --amber: #d97706;
    --red: #e11d48;
    --text: #0f172a;
    --text-secondary: #475569;
    --muted: #64748b;
    --scrollbar-thumb: #94a3b8;
    --scrollbar-track: #e2e8f0;
    --canvas-bg: #ffffff;
  }
  :root[data-theme="light"] body {
    background:
      linear-gradient(rgba(15, 23, 42, 0.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(15, 23, 42, 0.035) 1px, transparent 1px),
      var(--bg);
    background-size: 48px 48px, 48px 48px, 100% 100%;
  }
  :root[data-theme="light"] header {
    background: rgba(255, 255, 255, 0.92);
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
  }
  :root[data-theme="light"] .fleet-card,
  :root[data-theme="light"] .node-chip,
  :root[data-theme="light"] .trace-node,
  :root[data-theme="light"] .trace-detail,
  :root[data-theme="light"] .log-lines {
    background: #f8fafc;
  }
  :root[data-theme="light"] .tab-btn.active {
    color: #0284c7;
    background: rgba(2, 132, 199, 0.12);
    border-color: rgba(2, 132, 199, 0.35);
    box-shadow: none;
  }
  :root[data-theme="light"] select.cmd-select {
    background: #ffffff;
    color: var(--text);
  }

  * { box-sizing: border-box; }
  ::selection { background: rgba(56, 189, 248, 0.28); color: #ffffff; }

  body {
    margin: 0;
    min-height: 100vh;
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    background:
      radial-gradient(ellipse 80% 45% at 50% -10%, rgba(56, 189, 248, 0.11), transparent 65%),
      radial-gradient(ellipse 45% 35% at 88% 92%, rgba(52, 211, 153, 0.05), transparent 60%),
      linear-gradient(rgba(148, 163, 184, 0.028) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148, 163, 184, 0.028) 1px, transparent 1px),
      var(--bg);
    background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px, 100% 100%;
    color: var(--text);
    padding: 0 22px 28px;
  }

  .shell {
    max-width: 1520px;
    margin: 0 auto;
  }

  /* Focus ring */
  button:focus-visible, select:focus-visible, a:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  /* Floating Apple-Glass Command Bar */
  header {
    position: sticky;
    top: 12px;
    z-index: 40;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 10px 16px;
    margin: 12px 0 18px;
    background: rgba(11, 16, 27, 0.82);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    box-shadow:
      0 12px 36px rgba(0, 0, 0, 0.45),
      inset 0 1px 0 rgba(255, 255, 255, 0.07);
  }

  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-mark {
    width: 38px; height: 38px;
    border-radius: 10px;
    border: 1px solid rgba(56, 189, 248, 0.3);
    background: #070b12;
    object-fit: cover;
    box-shadow: 0 0 16px rgba(56, 189, 248, 0.18);
  }
  .brand-title-row { display: flex; align-items: center; gap: 8px; }
  .title-main {
    font-size: 1.05rem; font-weight: 700; letter-spacing: -0.02em;
    color: var(--text);
  }
  .classification-tag {
    font-family: var(--font-mono);
    font-size: 0.62rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--cyan);
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 2px 7px;
    border-radius: 999px;
  }
  .title-sub {
    font-size: 0.72rem; color: var(--text-secondary);
    letter-spacing: 0.01em; margin-top: 1px;
  }
  .pulse-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.18);
    animation: pulse 2s infinite ease-in-out;
    flex-shrink: 0;
  }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.45;transform:scale(.85)} }

  /* Segmented Apple Control Tabs */
  .tab-bar {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 4px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border);
    border-radius: 12px;
  }
  .tab-btn {
    background: transparent;
    color: var(--text-secondary);
    border: 1px solid transparent;
    padding: 6px 13px;
    border-radius: 8px;
    cursor: pointer;
    font-family: var(--font-sans);
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: -0.01em;
    transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    text-decoration: none;
    white-space: nowrap;
  }
  .tab-btn:hover { color: var(--text); background: rgba(255, 255, 255, 0.05); }
  .tab-btn.active {
    color: #ffffff;
    background: rgba(56, 189, 248, 0.16);
    border-color: rgba(56, 189, 248, 0.34);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  /* Telemetry Pills */
  .hud-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 10px;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
  }
  .pill strong { color: var(--text); font-weight: 600; }
  .pill.live { border-color: rgba(52, 211, 153, 0.26); background: rgba(52, 211, 153, 0.08); }
  .pill.live strong { color: var(--green); }
  .pill.alert { border-color: rgba(244, 63, 94, 0.45); background: rgba(244, 63, 94, 0.14); }
  .pill.alert strong { color: var(--red); }

  /* Tactile Apple/Precision Buttons */
  button.cmd-btn {
    background: rgba(255, 255, 255, 0.055);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    padding: 6px 12px;
    cursor: pointer;
    font-family: var(--font-sans);
    font-size: 0.74rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
    white-space: nowrap;
  }
  button.cmd-btn:hover { background: rgba(255, 255, 255, 0.11); border-color: rgba(255, 255, 255, 0.26); }
  button.cmd-btn:active { transform: scale(0.98); }
  button.cmd-btn.ok { border-color: rgba(52, 211, 153, 0.4); color: var(--green); background: rgba(52, 211, 153, 0.1); }
  button.cmd-btn.ok:hover { background: rgba(52, 211, 153, 0.18); }
  button.cmd-btn.danger { border-color: rgba(244, 63, 94, 0.42); color: #fb7185; background: rgba(244, 63, 94, 0.11); }
  button.cmd-btn.danger:hover { background: rgba(244, 63, 94, 0.2); }
  button.cmd-btn.warn { border-color: rgba(251, 191, 36, 0.42); color: var(--amber); background: rgba(251, 191, 36, 0.1); }
  button.cmd-btn.warn:hover { background: rgba(251, 191, 36, 0.18); }

  select.cmd-select {
    background: rgba(15, 23, 42, 0.9);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    padding: 5px 10px;
    font-family: var(--font-mono);
    font-size: 0.73rem;
  }

  /* Telemetry KPI Strip */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  @media (max-width: 1120px) { .kpi-row { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 640px) { .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

  .kpi {
    position: relative;
    background: var(--surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 13px 15px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
    overflow: hidden;
  }
  .kpi::before {
    content: "";
    position: absolute; top: 0; left: 14px; right: 14px; height: 2px;
    border-radius: 2px;
    background: linear-gradient(90deg, var(--cyan), transparent);
    opacity: 0.8;
  }
  .kpi.green::before { background: linear-gradient(90deg, var(--green), transparent); }
  .kpi.amber::before { background: linear-gradient(90deg, var(--amber), transparent); }
  .kpi.red::before { background: linear-gradient(90deg, var(--red), transparent); }
  .kpi .lbl {
    font-size: 0.68rem; font-weight: 600; color: var(--text-secondary);
    letter-spacing: 0.06em; text-transform: uppercase;
  }
  .kpi .val {
    font-family: var(--font-mono);
    font-size: 1.48rem; font-weight: 600; margin-top: 6px;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    color: var(--text);
  }
  .kpi.green .val { color: var(--green); }
  .kpi.amber .val { color: var(--amber); }
  .kpi.red .val { color: var(--red); }
  .act-bar-wrap {
    height: 4px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    margin-top: 8px; overflow: hidden;
  }
  .act-bar-fill {
    height: 100%; width: 0%; border-radius: 999px;
    background: var(--green);
    transition: width 0.25s ease, background 0.25s ease;
  }

  /* Glass Cards */
  .hud-card {
    position: relative;
    background: var(--surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 14px 16px;
    box-shadow:
      0 8px 28px rgba(0, 0, 0, 0.28),
      inset 0 1px 0 rgba(255, 255, 255, 0.055);
  }
  .card-hdr {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px;
    margin-bottom: 10px; padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .card-title {
    font-size: 0.82rem; font-weight: 600; letter-spacing: 0.01em;
    color: var(--text);
    display: inline-flex; align-items: center; gap: 8px;
  }
  .card-index {
    font-family: var(--font-mono);
    font-size: 0.68rem; font-weight: 600;
    color: var(--cyan);
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.22);
    padding: 1px 6px;
    border-radius: 6px;
  }
  .card-tag {
    font-family: var(--font-mono);
    font-size: 0.68rem; color: var(--text-secondary); letter-spacing: 0.04em;
  }

  /* Operations Top Deck: 00 Floorplan + 01 Radar Scope side-by-side */
  .ops-deck {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
    gap: 16px;
    margin-bottom: 16px;
    align-items: stretch;
  }
  .control-deck {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 16px;
    margin-bottom: 16px;
    align-items: stretch;
  }
  @media (max-width: 1120px) {
    .ops-deck, .control-deck { grid-template-columns: 1fr; }
  }

  /* Fleet Control & Node Links */
  .fleet-actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .fleet-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 8px;
  }
  .fleet-card {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    background: rgba(7, 11, 19, 0.72);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 10px 12px;
    transition: border-color 0.15s ease;
  }
  .fleet-card:hover { border-color: var(--border-strong); }
  .fleet-meta .name { font-size: 0.82rem; font-weight: 600; color: var(--text); }
  .fleet-meta .sub { font-family: var(--font-mono); font-size: 0.68rem; color: var(--muted); margin-top: 2px; }
  .fleet-status { font-family: var(--font-mono); font-size: 0.68rem; font-weight: 600; margin-top: 4px; }
  .fleet-status.tx { color: var(--green); }
  .fleet-status.idle { color: var(--amber); }
  .fleet-status.off { color: var(--red); }
  .fleet-btns { display: flex; gap: 6px; flex-wrap: wrap; }

  .node-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    max-height: 118px;
    overflow-y: auto;
    padding-right: 4px;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  .node-chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(7, 11, 19, 0.78);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    cursor: pointer;
    font-size: 0.73rem;
    color: var(--text);
    transition: border-color 0.15s ease, background 0.15s ease;
    white-space: nowrap;
  }
  .node-chip:hover { border-color: var(--border-accent); }
  .node-chip.active {
    border-color: var(--cyan);
    background: rgba(56, 189, 248, 0.15);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25);
  }
  .node-chip .mac { font-family: var(--font-mono); color: var(--muted); font-size: 0.66rem; }
  .node-chip .rate { font-family: var(--font-mono); color: var(--green); font-weight: 600; font-size: 0.7rem; }

  /* 3-Column DSP Analytics Grid (02 / 03 / 04) */
  .grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 1120px) { .grid { grid-template-columns: 1fr; } }

  canvas {
    width: 100%; height: 268px; display: block;
    background: var(--canvas-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
  }
  .cfr-deck {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 960px) { .cfr-deck { grid-template-columns: 1fr; } }
  .axis-bar {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
    margin-top: 8px;
    font-family: var(--font-mono);
    font-size: 0.69rem; color: var(--text-secondary);
  }

  /* Bottom Telemetry & ML Row */
  .bottom-deck {
    display: grid;
    grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
    gap: 16px;
  }
  @media (max-width: 1020px) { .bottom-deck { grid-template-columns: 1fr; } }

  .log-lines {
    height: 112px;
    overflow-y: auto;
    line-height: 1.55;
    font-family: var(--font-mono);
    font-size: 0.71rem;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
    background: rgba(4, 7, 13, 0.8);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  .log-lines .ts { color: var(--muted); }
  .log-lines .hit { color: var(--green); font-weight: 600; }
  .log-lines .warn { color: var(--amber); }

  /* WebKit scrollbar fallback when standard scrollbar-color is unsupported */
  @supports not (scrollbar-color: auto) {
    .node-bar::-webkit-scrollbar, .log-lines::-webkit-scrollbar { width: 10px; height: 10px; }
    .node-bar::-webkit-scrollbar-thumb, .log-lines::-webkit-scrollbar-thumb {
      background: var(--scrollbar-thumb); border-radius: 6px;
    }
    .node-bar::-webkit-scrollbar-track, .log-lines::-webkit-scrollbar-track {
      background: var(--scrollbar-track);
    }
  }

  /* Documentation & Overview Tables */
  .doc-table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin-top: 8px; }
  .doc-table th, .doc-table td {
    text-align: left; padding: 10px 12px;
    border-bottom: 1px solid var(--border); vertical-align: top;
  }
  .doc-table th {
    color: var(--text-secondary); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase;
  }
  .doc-table code {
    font-family: var(--font-mono);
    background: rgba(56, 189, 248, 0.1); color: var(--cyan);
    padding: 2px 6px; border-radius: 5px; font-size: 0.75rem;
  }
  .doc-link { color: var(--cyan); text-decoration: none; }
  .doc-link:hover { text-decoration: underline; }

  .briefing-wrap {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 960px) { .briefing-wrap { grid-template-columns: 1fr; } }
  .briefing-img {
    width: 100%;
    border-radius: var(--radius-md);
    border: 1px solid var(--border-strong);
    display: block;
    background: #070b12;
  }

  /* Interactive Live Signal-Path Trace */
  .trace-steps {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 14px;
  }
  @media (max-width: 960px) { .trace-steps { grid-template-columns: 1fr; } }
  .trace-node {
    text-align: left;
    background: rgba(7, 11, 19, 0.78);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 10px 12px;
    cursor: pointer;
    color: var(--text);
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .trace-node:hover { border-color: var(--border-accent); }
  .trace-node.active {
    border-color: var(--cyan);
    background: rgba(56, 189, 248, 0.14);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25);
  }
  .trace-node .st-num { font-family: var(--font-mono); font-size: 0.65rem; color: var(--cyan); font-weight: 600; }
  .trace-node .st-name { font-size: 0.78rem; font-weight: 600; margin-top: 3px; }
  .trace-node .st-sub { font-size: 0.68rem; color: var(--text-secondary); margin-top: 2px; }
  .trace-detail {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    background: rgba(4, 7, 13, 0.8);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 12px 14px;
    font-size: 0.78rem;
  }
  @media (max-width: 720px) { .trace-detail { grid-template-columns: 1fr; } }
  .trace-kv .k { font-family: var(--font-mono); font-size: 0.66rem; color: var(--cyan); text-transform: uppercase; letter-spacing: 0.08em; }
  .trace-kv .v { color: var(--text); margin-top: 4px; line-height: 1.5; font-family: var(--font-mono); font-size: 0.74rem; }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="brand">
      <img class="brand-mark" src="/assets/wisac_mark.png" alt="WiSAC Emblem" />
      <div>
        <div class="brand-title-row">
          <span class="pulse-dot" id="pulseDot"></span>
          <span class="title-main">WiSAC</span>
          <span class="classification-tag">RF Command Center</span>
        </div>
        <div class="title-sub">ESP32-C6 CSI Receiver &middot; Apple Silicon &middot; Multi-TX Mesh &middot; NVIDIA Aerial&trade; ISAC DSP</div>
      </div>
    </div>

    <nav class="tab-bar" role="tablist" aria-label="Command Center Sections">
      <button class="tab-btn active" role="tab" aria-selected="true" onclick="switchTab('live', this)">Operations</button>
      <button class="tab-btn" role="tab" aria-selected="false" onclick="switchTab('briefing', this)">ISAC &rarr; WiSAC</button>
      <button class="tab-btn" role="tab" aria-selected="false" onclick="switchTab('guide', this)">Field Guide</button>
      <button class="tab-btn" role="tab" aria-selected="false" onclick="switchTab('credits', this)">Credits</button>
      <a class="tab-btn" href="/readme" target="_blank" rel="noopener">Docs &#8599;</a>
    </nav>

    <div class="hud-pills">
      <span class="pill live">MODE <strong id="mode">-</strong></span>
      <span class="pill">BW <strong id="bw">-</strong></span>
      <span class="pill">CPI <strong id="cpiCount">0</strong></span>
      <span class="pill" id="motionPill"><strong id="motionState">SCANNING</strong></span>
      <span class="pill"><strong id="clock">--:--:--</strong></span>
      <span id="preset" style="display:none;">-</span>
      <button class="cmd-btn" id="themeBtn" onclick="toggleTheme()">RF Lab Light</button>
      <button class="cmd-btn" id="pauseBtn">Hold</button>
    </div>
  </header>

  <div id="tab-live" class="tab-pane active" role="tabpanel">
    <section class="kpi-row">
      <div class="kpi green" id="kpiAct">
        <div class="lbl">Room Activity</div>
        <div class="val" id="mActLevel">QUIET</div>
        <div class="act-bar-wrap"><div class="act-bar-fill" id="actBarFill"></div></div>
      </div>
      <div class="kpi"><div class="lbl">Kalman Range Rate</div><div class="val" id="mVel">-- m/s</div></div>
      <div class="kpi amber"><div class="lbl">Raw CFAR Peak</div><div class="val" id="mRawVel">-- m/s</div></div>
      <div class="kpi"><div class="lbl">Dynamic Range</div><div class="val" id="mDyn">-- dB</div></div>
      <div class="kpi green"><div class="lbl">Peak SNR</div><div class="val" id="mSnr">-- dB</div></div>
      <div class="kpi green"><div class="lbl">CFAR Locks</div><div class="val" id="mPeaks">0</div></div>
    </section>

    <section class="ops-deck">
      <div class="hud-card" style="display:flex;flex-direction:column;">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">00</span> Live Spatial Floorplan &amp; RF Corridors</span>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span id="chartStatusPill" class="card-tag" style="color:var(--cyan);">2D: --</span>
            <button class="cmd-btn danger" id="geofenceBtn" style="padding:3px 9px;font-size:0.68rem;" onclick="toggleGeofence()">Geofence: ARMED</button>
            <button class="cmd-btn" id="anchorModeBtn" style="padding:3px 9px;font-size:0.68rem;" onclick="toggleAnchorMode()">Pin Anchor: OFF</button>
            <button class="cmd-btn" id="walkBtn" style="padding:3px 9px;font-size:0.68rem;" onclick="startChartWalk()">Walk 60s</button>
            <button class="cmd-btn ok" id="trainChartBtn" style="padding:3px 9px;font-size:0.68rem;" onclick="trainChartNow()">Train 2D</button>
          </div>
        </div>
        <canvas id="floorCanvas" width="920" height="390" style="height:340px;flex:1;cursor:pointer;"></canvas>
        <div class="axis-bar">
          <span>
            <span style="color:#38bdf8;">&#9679; ESP32-C6 RX</span> &nbsp;
            <span style="color:#34d399;">&#9679; Quiet</span> &nbsp;
            <span style="color:#fbbf24;">&#9679; Walking</span> &nbsp;
            <span style="color:#f43f5e;">&#9679; High Activity</span>
          </span>
          <span id="floorStatusTag">LIVE ROOM OVERLAY</span>
        </div>
      </div>

      <div class="hud-card" style="display:flex;flex-direction:column;">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">01</span> Bistatic Radar Scope</span>
          <span class="card-tag" id="radarTag">SWEEP ACTIVE</span>
        </div>
        <canvas id="radarCanvas" width="520" height="340" style="height:340px;flex:1;"></canvas>
        <div class="axis-bar"><span>RINGS 10 / 20 / 30 / 45 m</span><span id="radarInfo">LOCK: STANDBY</span></div>
      </div>
    </section>

    <section class="control-deck">
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">TX</span> Mesh Fleet Control</span>
          <div class="fleet-actions">
            <select id="txRateSelect" class="cmd-select" aria-label="TX Rate">
              <option value="50">50 Hz</option>
              <option value="60" selected>60 Hz</option>
              <option value="100">100 Hz</option>
              <option value="200">200 Hz</option>
            </select>
            <button class="cmd-btn ok" onclick="fleetCmd('all','start')">&#9654; Start All</button>
            <button class="cmd-btn danger" onclick="fleetCmd('all','stop')">&#9632; Stop All</button>
            <button class="cmd-btn" onclick="fleetRefresh()" title="Sync Fleet">&#10227;</button>
          </div>
        </div>
        <div class="fleet-grid" id="fleetGrid">
          <div class="fleet-card"><div class="fleet-meta"><div class="name">Syncing fleet telemetry...</div></div></div>
        </div>
      </div>

      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">RF</span> Active Links <span id="nodeCountTag" style="color:var(--muted);font-weight:400;font-size:0.74rem;"></span></span>
          <button class="cmd-btn" id="meshOnlyBtn" style="padding:4px 10px;font-size:0.7rem;" onclick="toggleMeshFilter()">All Links</button>
        </div>
        <div class="node-bar" id="nodeBar"></div>
      </div>
    </section>

    <section class="grid">
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">02</span> Range-Doppler Matrix</span>
          <span class="card-tag">SVD CLUTTER + HANN + 2D FFT</span>
        </div>
        <canvas id="rdCanvas" width="460" height="270"></canvas>
        <div class="axis-bar"><span id="rdX">PATH: 0 .. 45 m</span><span id="rdY">RATE: -6 .. +6 m/s</span></div>
      </div>

      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">03</span> Micro-Doppler Waterfall</span>
          <span class="card-tag">80-CPI SPECTROGRAM</span>
        </div>
        <canvas id="specCanvas" width="460" height="270"></canvas>
        <div class="axis-bar"><span>TIME WINDOW (NEWEST RIGHT)</span><span id="specY">RATE: -6 .. +6 m/s</span></div>
      </div>

      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">04</span> Kalman Velocity Telemetry</span>
          <span class="card-tag">KALMANPEAK1D VS CA-CFAR</span>
        </div>
        <canvas id="trkCanvas" width="460" height="270"></canvas>
        <div class="axis-bar"><span style="color:var(--cyan);">&#9473; Kalman Track</span><span style="color:var(--amber);">&#9679; Raw CFAR Peak</span></div>
      </div>
    </section>

    <section class="cfr-deck">
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">LAB</span> Multi-Link CFR Power vs. Subcarrier</span>
          <span class="card-tag">RAW 2.4 GHz SUBCARRIERS (ALL ACTIVE TX)</span>
        </div>
        <canvas id="cfrSpecCanvas" width="580" height="230" style="height:230px;"></canvas>
        <div class="axis-bar"><span>X: Wi-Fi Subcarrier Index (0 .. 63)</span><span>Y: Mean CFR Power (dB)</span></div>
      </div>

      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">LAB</span> Multi-Link Average CFR Power vs. Time</span>
          <span class="card-tag">80-CPI ROLLING CHANNEL POWER</span>
        </div>
        <canvas id="cfrTimeCanvas" width="580" height="230" style="height:230px;"></canvas>
        <div class="axis-bar"><span>X: Recent CPI Window (Newest Right)</span><span>Y: Avg CFR Power (dB)</span></div>
      </div>
    </section>

    <section class="bottom-deck">
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">05</span> Room Motion Activity Timeline</span>
          <span class="card-tag" id="actScoreTag">SCORE: 0 / 100</span>
        </div>
        <canvas id="actCanvas" width="920" height="150" style="height:150px;"></canvas>
        <div class="axis-bar">
          <span>
            <span style="color:#34d399;">&#9632; 0–24 Quiet</span> &nbsp;
            <span style="color:#fbbf24;">&#9632; 25–59 Walking</span> &nbsp;
            <span style="color:#f43f5e;">&#9632; 60–100 High</span>
          </span>
          <span id="actDynInfo">DYN RANGE: -- dB</span>
        </div>
      </div>

      <div class="hud-card" style="display:flex;flex-direction:column;gap:12px;">
        <div>
          <div class="card-hdr" style="margin-bottom:8px;">
            <span class="card-title"><span class="card-index">06</span> ML Recorder &amp; Event Stream</span>
            <span class="card-tag" id="aiModelTag">AI MODEL: STANDBY</span>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:6px;">
            <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
              <input id="recLabel" list="recLabelList" class="cmd-select" value="EMPTY" placeholder="Type or pick tag..." aria-label="Activity Label" style="min-width:165px;text-transform:uppercase;" />
              <datalist id="recLabelList">
                <option value="EMPTY"></option>
                <option value="WALKING"></option>
                <option value="SITTING_IDLE_SOFA"></option>
                <option value="FOUR_ADULTS"></option>
                <option value="DOG"></option>
                <option value="ROBOT_VACUUM_EMPTY_ROOM"></option>
                <option value="THREE_SEATED_ADULT_DOG_WALKING"></option>
              </datalist>
              <select id="recDur" class="cmd-select" aria-label="Capture Duration">
                <option value="10">10 s</option>
                <option value="15" selected>15 s</option>
                <option value="30">30 s</option>
                <option value="60">60 s</option>
              </select>
              <button class="cmd-btn danger" id="recBtn" onclick="startRecording()">&#9679; Record</button>
              <button class="cmd-btn ok" id="trainMlBtn" onclick="triggerTrainMl()">&#9889; Train AI</button>
            </div>
            <span id="activeLinkLabel" style="font-family:var(--font-mono);font-size:0.68rem;color:var(--text-secondary);">LINK: AUTO</span>
          </div>
          <div style="font-family:var(--font-mono);font-size:0.68rem;color:var(--muted);" id="recSummary">SAVED CLIPS: NONE — record labeled clips, then click Train AI</div>
          <div id="recentClipsBox" style="margin-top:6px;display:flex;flex-direction:column;gap:4px;"></div>
        </div>
        <div class="log-lines" id="logLines"></div>
      </div>
    </section>
  </div>

  <div id="tab-briefing" class="tab-pane" role="tabpanel">
    <div class="hud-card" style="margin-bottom:16px;">
      <div class="card-hdr">
        <span class="card-title"><span class="card-index">TRACE</span> Live Signal-Path Trace (Real 2.4 GHz RF &rarr; Multistatic Decision)</span>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="cmd-btn ok" id="tracePlayBtn" onclick="toggleTraceAuto()">&#9654; Auto-Trace Path</button>
          <span class="card-tag">CLICK ANY STAGE TO INSPECT EQUATION &amp; MODULE</span>
        </div>
      </div>
      <div class="trace-steps" id="traceSteps"></div>
      <div class="trace-detail" id="traceDetail"></div>
    </div>

    <div class="briefing-wrap">
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">ID</span> WiSAC Brand Identity</span>
          <span class="card-tag">WI-FI INTEGRATED SENSING &amp; COMMUNICATION</span>
        </div>
        <img class="briefing-img" src="/assets/wisac_logo.png" alt="WiSAC Logo" style="max-width:420px;margin:0 auto 14px;" />
        <p style="font-size:0.84rem;color:var(--text-secondary);line-height:1.6;margin:0 0 12px;">
          <strong style="color:var(--text);">WiSAC</strong> adapts telecom-grade radar DSP from NVIDIA Aerial&trade; ISAC SDK to everyday 2.4 GHz Wi-Fi hardware — turning a $5 passive ESP32-C6 receiver, commodity Wi-Fi transmitters, and an Apple Silicon MacBook into a camera-free spatial motion &amp; velocity command center.
        </p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <a class="cmd-btn ok" href="/download/wisac-tx-beacon.apk" style="text-decoration:none;">&#8595; Download Android TX APK</a>
          <a class="cmd-btn" href="/readme" target="_blank" rel="noopener" style="text-decoration:none;">Open Full Architecture Docs &#8599;</a>
        </div>
      </div>
      <div class="hud-card">
        <div class="card-hdr">
          <span class="card-title"><span class="card-index">BRIEF</span> From ISAC to WiSAC — Why It Matters</span>
          <span class="card-tag">EXECUTIVE INFOGRAPHIC</span>
        </div>
        <img class="briefing-img" src="/assets/wisac_infographic.png" alt="From ISAC to WiSAC Infographic" />
      </div>
    </div>
  </div>

  <div id="tab-guide" class="tab-pane" role="tabpanel">
    <div class="hud-card" style="margin-bottom:16px;">
      <div class="card-hdr"><span class="card-title"><span class="card-index">G1</span> Top Bar, Theme, Fleet Control &amp; Telemetry KPIs</span><span class="card-tag">QUICK REFERENCE</span></div>
      <table class="doc-table">
        <thead><tr><th>Section / Label</th><th>Meaning</th></tr></thead>
        <tbody>
          <tr><td><code>MODE</code> / <code>BW</code> / <code>CPI</code> / <code>STATUS</code></td><td><code>LIVE-ESP</code> (USB-C ESP32-C6) or <code>SIMULATE</code>; channel bandwidth (20 MHz &asymp; 15 m range res.); sliding 64-packet CPIs processed. Status pills: <strong>CLEAR</strong>, <strong>OCCUPIED</strong> (learned static background shift &gt; 3.5 dB), <strong>CONFIRMED LOCK</strong> (3-of-5 M-of-N moving track), or <strong>STANDBY</strong> (&lt; 25 Hz link gated to prevent Doppler aliasing).</td></tr>
          <tr><td><code>RF Lab Light</code> / <code>Ops Dark</code></td><td>1-click light/dark theme toggle persisted in browser <code>localStorage</code>; re-renders all canvases, legends, and floorplan overlays immediately.</td></tr>
          <tr><td><code>00 Live Spatial Floorplan</code></td><td>Calibrated Room 1 metric map (LiDAR-measured <code>PI3-TX1</code>, <code>POCO-F1</code>, <code>SAMSUNG-S22</code>, and <code>ESP32-C6 RX</code>) with live bistatic Fresnel corridors, multistatic 2D velocity vector, <strong>Geofence: ARMED / OFF</strong> Room 1 intrusion alarm, and Tap-to-Anchor <strong>2D Channel Charting</strong> controls (<strong>Pin Anchor</strong>, <strong>Walk 60s</strong>, <strong>Train 2D</strong>).</td></tr>
          <tr><td><code>TX MESH FLEET CONTROL</code></td><td>Zero-SSH orchestration for <code>PI3-TX1</code> (<code>samy@pi</code>) and Android TX Beacon v2.2 nodes (<code>POCO-F1</code>, <code>SAMSUNG-S22</code>) with automatic UDP <code>:5501</code> discovery, persistent background foreground service, <strong>Start/Stop All</strong>, per-node controls, and selectable TX rate (<code>50 / 60 / 100 / 200 Hz</code>, default <code>60 Hz</code>).</td></tr>
          <tr><td><code>RF ACTIVE LINKS</code></td><td>Per-MAC transmitter chips (<code>PI3-TX1</code>, <code>POCO-F1</code>, <code>SAMSUNG-S22</code>, <code>HOMEAP-EXT</code>) with live CSI packet rate (Hz). Click any chip or floorplan pin to switch all DSP panels to that link.</td></tr>
          <tr><td><code>KPI Strip</code></td><td><strong>Kalman Range Rate</strong> &amp; <strong>Raw CFAR Peak</strong> (<code>m/s</code>), <strong>Dynamic Range</strong> &amp; <strong>Peak SNR</strong> (<code>dB</code>), <strong>CFAR Detections</strong>, and <strong>Room Activity</strong> (live 8-CPI temporal Fusion-Layer ML classification on Apple Silicon MPS).</td></tr>
        </tbody>
      </table>
    </div>
    <div class="hud-card">
      <div class="card-hdr"><span class="card-title"><span class="card-index">G2</span> Radar, CFR Lab, ML Recorder &amp; Signal-Path Panels</span><span class="card-tag">SIGNAL CHAIN</span></div>
      <table class="doc-table">
        <thead><tr><th>Panel / Tab</th><th>What You Are Seeing</th></tr></thead>
        <tbody>
          <tr><td><code>01 Bistatic Radar Scope</code></td><td>Polar scope with range rings (10/20/30/45 m) and live confirmed target lock blip. Because ESP32-C6 is 1-antenna (no AoA), blip angle encodes velocity sign and magnitude.</td></tr>
          <tr><td><code>02 Range-Doppler Matrix</code></td><td>2D FFT map after per-packet L2 AGC normalization, exact-timestamp NUDFT, <code>band_xcorr_common</code> phase stitching, Gram rank-1 static clutter removal, and Hann taper.</td></tr>
          <tr><td><code>03 Micro-Doppler Waterfall</code></td><td>Scrolling 80-CPI micro-Doppler history (newest right). Walking, pets, or waving produce bright streaks above/below the dashed <code>0 m/s</code> line.</td></tr>
          <tr><td><code>04 Kalman Velocity Telemetry</code></td><td>Live time-series plot with numeric Y-axis ticks comparing raw amber CA-CFAR detections against the cyan <code>KalmanPeak1D</code> tracked velocity.</td></tr>
          <tr><td><code>LAB Multi-Link CFR</code></td><td>Dual RF-lab diagnostics: <strong>CFR Power vs. Subcarrier (0..63, dB)</strong> across all active links and <strong>Average CFR Power vs. Time (80-CPI)</strong> for multipath/attenuation inspection.</td></tr>
          <tr><td><code>05 Activity Timeline</code></td><td>Scrolling history of fused multistatic motion, static presence (<code>OCCUPIED</code>), and ML room-state transitions.</td></tr>
          <tr><td><code>06 ML Recorder &amp; Event Stream</code></td><td>Labeled dataset recorder (<code>EMPTY</code>, <code>WALKING</code>, <code>SITTING_IDLE_SOFA</code>, <code>FOUR_ADULTS</code>, <code>DOG</code>, custom labels) feeding the Fusion-Layer 8-CPI temporal CNN (<code>models/room_classifier.pt</code>), alongside the live RF/Fleet/Geofence event stream.</td></tr>
          <tr><td><code>ISAC &rarr; WiSAC Tab</code></td><td>Architectural briefing, brand infographic, and interactive <strong>5-Stage Live Signal-Path Trace</strong> (<strong>TRACE</strong> / <strong>Auto-Trace Path</strong>) animating a real CSI frame from ESP32-C6 capture to MPS ML inference.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div id="tab-credits" class="tab-pane" role="tabpanel">
    <div class="hud-card">
      <div class="card-hdr"><span class="card-title"><span class="card-index">OSS</span> Credits, Original Authors &amp; Open-Source Licenses</span><span class="card-tag">APACHE-2.0 / CC BY 4.0 / BSD</span></div>
      <p style="font-size:0.82rem;color:var(--text-secondary);margin-top:0;line-height:1.55;">
        <strong style="color:var(--text);">WiSAC</strong> runs locally on an <strong style="color:var(--text);">Apple Silicon MacBook</strong> and an <strong style="color:var(--text);">Espressif ESP32-C6</strong> (no NVIDIA GPU or 5G O-RU required). Full credit goes to the original upstream authors and open-source libraries below:
      </p>
      <table class="doc-table">
        <thead><tr><th>Project</th><th>Original Author / Owner</th><th>License</th><th>Usage</th></tr></thead>
        <tbody>
          <tr>
            <td><strong>NVIDIA Aerial&trade; ISAC SDK</strong><br><a class="doc-link" href="https://github.com/NVIDIA/aerial-isac-sdk" target="_blank" rel="noopener">github.com/NVIDIA/aerial-isac-sdk</a></td>
            <td>NVIDIA Corporation &amp; Affiliates (&copy; 2026)</td>
            <td><code>Apache-2.0</code></td>
            <td>Pure-array DSP primitives in <code>aerial_isac.sensing</code> (<code>corrections</code>, <code>rangedoppler</code>, <code>peak</code>, <code>tracking</code>) running on MacBook CPU/NumPy, plus NeuralMTI temporal-stack inspiration.</td>
          </tr>
          <tr>
            <td><strong>Aerial ISAC SRS I/Q Dataset</strong><br><a class="doc-link" href="https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq" target="_blank" rel="noopener">huggingface.co/datasets/nvidia/aerial-isac-srs-iq</a></td>
            <td>NVIDIA Corporation (v1.1.0, 2026)</td>
            <td><code>CC BY 4.0</code></td>
            <td>Reference 5G ISAC benchmark dataset &amp; methodology (D. Villa et al., <em>arXiv:2512.06493</em>, 2026).</td>
          </tr>
          <tr>
            <td><strong>Espressif ESP-IDF &amp; esp-csi</strong><br><a class="doc-link" href="https://github.com/espressif/esp-csi" target="_blank" rel="noopener">github.com/espressif/esp-csi</a></td>
            <td>Espressif Systems (Shanghai) Co., Ltd.</td>
            <td><code>Apache-2.0</code></td>
            <td>ESP32-C6 RISC-V toolchain, Wi-Fi promiscuous CSI callback API, and USB-Serial/JTAG console.</td>
          </tr>
          <tr>
            <td><strong>ORAN-ISAC-Sensing-Via-NVIDIA-GPU</strong><br><a class="doc-link" href="https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU" target="_blank" rel="noopener">github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU</a></td>
            <td>RamyRedaM</td>
            <td><code>Apache-2.0</code></td>
            <td>Inspired M-of-N track confirmation, learned static clutter map, micro-Doppler descriptors, and multistatic 2D velocity solver.</td>
          </tr>
          <tr>
            <td><strong>Wi-Fi Channel Charting App</strong><br><a class="doc-link" href="https://github.com/IIP-Group/wifi-pos-cc-app" target="_blank" rel="noopener">github.com/IIP-Group/wifi-pos-cc-app</a></td>
            <td>F. Zumegen, F. O. &Ouml;zdemir, O. Tirkkonen, C. Studer (ETH Z&uuml;rich / Aalto, arXiv:2612.03925)</td>
            <td><code>Academic / OSS</code></td>
            <td>Inspired global L2 multi-link <code>|H|</code> fingerprint, temporal triplet loss, and velocity-limit loss for device-free 2D floorplan charting.</td>
          </tr>
          <tr>
            <td><strong>NumPy, SciPy, PyTorch, Matplotlib, pyserial</strong></td>
            <td>Open-Source Contributors</td>
            <td><code>BSD-3 / MIT / PSF</code></td>
            <td>Array math, CFAR filtering, Apple Silicon MPS ML training, USB serial ingestion, and plotting.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
let paused = false;
let selectedMac = "";
let meshOnly = false;
let geofenceArmed = true;
let anchorMode = false;
let lastAlarmTs = 0;
let sweepAngle = 0;
let lastState = null;
let lastLoggedCpi = -1;

function toggleAnchorMode() {
  anchorMode = !anchorMode;
  const btn = document.getElementById("anchorModeBtn");
  btn.textContent = anchorMode ? "TAP MAP TO PIN" : "Pin Anchor: OFF";
  btn.className = anchorMode ? "cmd-btn warn" : "cmd-btn";
  if (anchorMode) {
    logConsole(`<span class="warn">CHART</span> Tap your current spot on Room 1 floorplan to record a 5s CSI anchor.`);
  }
}

async function startChartWalk() {
  const btn = document.getElementById("walkBtn");
  const pill = document.getElementById("chartStatusPill");
  if (btn) { btn.disabled = true; btn.textContent = "Walking 60s..."; }
  if (pill) { pill.textContent = "2D: WALKING 60s..."; pill.style.color = "#fbbf24"; }
  logConsole(`<span class="warn">CHART</span> Starting 60s unlabeled walk capture for triplet-loss Channel Charting...`);
  try {
    const r = await fetch("/api/charting/walk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ duration_s: 60 }),
    });
    const d = await r.json();
    logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">CHART</span> ${d.message}`);
  } catch (e) {} finally {
    setTimeout(() => { if (btn) { btn.disabled = false; btn.textContent = "Walk 60s"; } }, 3000);
  }
}

async function trainChartNow() {
  const btn = document.getElementById("trainChartBtn");
  const pill = document.getElementById("chartStatusPill");
  if (btn) { btn.disabled = true; btn.textContent = "Training 2D..."; }
  if (pill) { pill.textContent = "2D: TRAINING ON MPS..."; pill.style.color = "#38bdf8"; }
  logConsole(`<span class="warn">CHART</span> Training 2D ChannelChartNet on Apple Silicon MPS...`);
  try {
    const r = await fetch("/api/charting/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const d = await r.json();
    logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">CHART</span> ${d.message}`);
    if (pill) {
      pill.textContent = d.ok
        ? `2D READY (${d.num_anchors || 0} anc, err=${d.metrics ? d.metrics.mean_anchor_err : '--'})`
        : `2D ERR: ${d.message}`;
      pill.style.color = d.ok ? "#00ff9d" : "#ff3b5c";
    }
    if (btn) btn.textContent = d.ok ? "✓ 2D Trained" : "Train 2D Failed";
  } catch (e) {
    if (pill) { pill.textContent = "2D: TRAIN ERROR"; pill.style.color = "#ff3b5c"; }
  } finally {
    setTimeout(() => {
      if (btn) { btn.disabled = false; btn.textContent = "Train 2D"; }
    }, 3500);
  }
}

function toggleGeofence() {
  geofenceArmed = !geofenceArmed;
  const btn = document.getElementById("geofenceBtn");
  btn.textContent = geofenceArmed ? "Geofence: ARMED" : "Geofence: OFF";
  btn.className = geofenceArmed ? "cmd-btn danger" : "cmd-btn";
}

function isLightTheme() {
  return document.documentElement.getAttribute("data-theme") === "light";
}
function applyTheme(mode) {
  if (mode === "light") {
    document.documentElement.setAttribute("data-theme", "light");
    const b = document.getElementById("themeBtn");
    if (b) b.textContent = "Ops Dark";
  } else {
    document.documentElement.removeAttribute("data-theme");
    const b = document.getElementById("themeBtn");
    if (b) b.textContent = "RF Lab Light";
  }
  try { localStorage.setItem("wisac_theme", mode); } catch (e) {}
}
function toggleTheme() {
  applyTheme(isLightTheme() ? "dark" : "light");
  if (lastState) {
    drawTrack(document.getElementById("trkCanvas"), lastState.history, lastState.v_min, lastState.v_max);
    drawCfrSpectrum(document.getElementById("cfrSpecCanvas"), lastState.cfr_links);
    drawCfrTimeline(document.getElementById("cfrTimeCanvas"), lastState.cfr_links);
  }
}
try {
  const savedTheme = localStorage.getItem("wisac_theme");
  if (savedTheme === "light") applyTheme("light");
} catch (e) {}

const TRACE_STAGES = [
  {
    num: "STAGE 01",
    name: "Commodity TX Mesh",
    sub: "Pi 3B · Poco F1 · Samsung S22",
    input: "60 Hz default UDP probes (50–200 Hz selectable, standard Wi-Fi TX power, UDP :5501 auto-discovery)",
    output: "2.4 GHz Ch 11 OFDM frames (802.11n/ax) illuminating Room 1 from 3 LiDAR-calibrated angles",
    equation: "s_tx(t) = Σ_k X_k · exp(j 2π k Δf t),  Δf = 312.5 kHz,  f_c = 2.462 GHz",
    module: "wifi_isac/fleet.py · android_tx_app/BeaconService.java (v2.2) · tx_beacon_standalone.py",
  },
  {
    num: "STAGE 02",
    name: "Indoor RF Channel",
    sub: "Bistatic Reflections + Doppler",
    input: "Direct LoS path + moving human reflections across Room 1 Fresnel corridors",
    output: "Time-varying complex channel response H(t, f_k) encoding path length & radial velocity",
    equation: "H(t, f_k) = H_static(f_k) + α · exp(-j 2π f_k τ(t)) · exp(-j 2π (ṗ / λ) t),  λ = 12.18 cm",
    module: "Physical 2.4 GHz indoor propagation (live) or wifi_isac/sources.py (synthetic)",
  },
  {
    num: "STAGE 03",
    name: "ESP32-C6 Passive RX",
    sub: "$5 Zero-Emission CSI Sniffer",
    input: "Promiscuous 2.4 GHz Wi-Fi L-LTF / HT-LTF training preambles (zero TX emission)",
    output: "Per-MAC 64-subcarrier complex CSI + microsecond local_timestamp over USB-C (921.6 kbps)",
    equation: "H_norm[n, k] = H[n, k] / (||H[n, :]||_2 + ε)   (cancels AGC gain steps)",
    module: "esp32c6_csi_rx/main/app_main.c · wifi_isac/sources.py:iter_esp_csi_serial",
  },
  {
    num: "STAGE 04",
    name: "Aerial ISAC DSP & Presence",
    sub: "NUDFT · SVD · CFAR · M-of-N",
    input: "64-packet sliding CPI window + exact packet timestamps + learned empty-room baseline",
    output: "Range-Doppler matrix, 3/5 M-of-N confirmed lock, static presence (dB), 6 micro-Doppler features",
    equation: "RD = 2D-NUDFT(SVD_clutter(PhaseComp(H_norm)))  →  CA-CFAR (P_fa=1e-6)  →  KalmanPeak1D",
    module: "aerial_isac.sensing · wifi_isac/processor.py · wifi_isac/features.py",
  },
  {
    num: "STAGE 05",
    name: "Multistatic Fusion & Geofence",
    sub: "2D Velocity + Room 1 Intrusion",
    input: "Per-link confirmed locks & bistatic range-rates ṗ_i from PI3-TX1, POCO-F1, SAMSUNG-S22",
    output: "Weighted 2D floorplan hot-zone, least-squares 2D velocity v=(vx,vy), and Room 1 Geofence Alarm",
    equation: "ṗ_i = (u_tx,i + u_rx) · v   (least-squares 2D velocity + cross-link consensus)",
    module: "wifi_isac/fusion.py · wifi_isac/dashboard.py (Apple Silicon local command center)",
  },
  {
    num: "STAGE 06",
    name: "Apple Silicon MPS AI & 2D Charting",
    sub: "8-CPI Temporal CNN + Channel Chart",
    input: "Fused Range-Doppler 8-CPI temporal stack [cur, mean_8, std_8] + 192-dim multi-link |H| fingerprint",
    output: "Live room activity class (EMPTY / WALKING / ADULTS / DOG / VACUUM) + device-free 2D (x, y) position",
    equation: "y_cls = RdActivityNet_3ch(RD_{t-7:t});  (x,y) = ChannelChartNet(L2_norm(|H_mesh|))",
    module: "wifi_isac/ml.py (NeuralMTI-inspired MPS CNN) · wifi_isac/charting.py (ETH Zürich-inspired)",
  },
];
let activeTraceIdx = 0;
let traceTimer = null;

function renderTrace(idx) {
  activeTraceIdx = idx;
  const stepsEl = document.getElementById("traceSteps");
  const detEl = document.getElementById("traceDetail");
  if (!stepsEl || !detEl) return;
  stepsEl.innerHTML = "";
  TRACE_STAGES.forEach((st, i) => {
    const b = document.createElement("button");
    b.className = "trace-node" + (i === idx ? " active" : "");
    b.innerHTML = `<div class="st-num">${st.num}</div><div class="st-name">${st.name}</div><div class="st-sub">${st.sub}</div>`;
    b.onclick = () => { stopTraceAuto(); renderTrace(i); };
    stepsEl.appendChild(b);
  });
  const s = TRACE_STAGES[idx];
  detEl.innerHTML = `
    <div class="trace-kv"><div class="k">Input</div><div class="v">${s.input}</div></div>
    <div class="trace-kv"><div class="k">Output</div><div class="v">${s.output}</div></div>
    <div class="trace-kv"><div class="k">Core Physics / Equation</div><div class="v" style="color:var(--cyan);">${s.equation}</div></div>
    <div class="trace-kv"><div class="k">Live Code Module</div><div class="v" style="color:var(--green);">${s.module}</div></div>
  `;
}
function stopTraceAuto() {
  if (traceTimer) { clearInterval(traceTimer); traceTimer = null; }
  const btn = document.getElementById("tracePlayBtn");
  if (btn) btn.textContent = "▶ Auto-Trace Path";
}
function toggleTraceAuto() {
  if (traceTimer) { stopTraceAuto(); return; }
  const btn = document.getElementById("tracePlayBtn");
  if (btn) btn.textContent = "■ Stop Trace";
  traceTimer = setInterval(() => {
    renderTrace((activeTraceIdx + 1) % TRACE_STAGES.length);
  }, 2200);
}
renderTrace(0);

function toggleMeshFilter() {
  meshOnly = !meshOnly;
  document.getElementById("meshOnlyBtn").textContent = meshOnly ? "Mesh Only" : "All Links";
  if (lastState) renderNodes(lastState.nodes, lastState.active_mac);
}

function switchTab(name, btn) {
  document.querySelectorAll(".tab-pane").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((el) => {
    el.classList.remove("active");
    if (el.getAttribute("role") === "tab") el.setAttribute("aria-selected", "false");
  });
  const pane = document.getElementById("tab-" + name);
  if (pane) pane.classList.add("active");
  if (btn) {
    btn.classList.add("active");
    if (btn.getAttribute("role") === "tab") btn.setAttribute("aria-selected", "true");
  }
}

document.getElementById("pauseBtn").onclick = () => {
  paused = !paused;
  document.getElementById("pauseBtn").textContent = paused ? "Resume" : "Hold";
  document.getElementById("pulseDot").style.background = paused ? "#fbbf24" : "#34d399";
};

function updateClock() {
  const d = new Date();
  document.getElementById("clock").textContent = d.toTimeString().slice(0, 8);
}
setInterval(updateClock, 1000);
updateClock();

function cyberColormap(t) {
  t = Math.max(0, Math.min(1, t));
  if (t < 0.25) {
    const u = t / 0.25;
    return [Math.round(3 + 8 * u), Math.round(8 + 25 * u), Math.round(20 + 60 * u)];
  } else if (t < 0.55) {
    const u = (t - 0.25) / 0.30;
    return [Math.round(11 * (1 - u)), Math.round(33 + 170 * u), Math.round(80 + 175 * u)];
  } else if (t < 0.82) {
    const u = (t - 0.55) / 0.27;
    return [Math.round(255 * u), Math.round(203 + 52 * u), Math.round(255 * (1 - 0.65 * u))];
  } else {
    const u = (t - 0.82) / 0.18;
    return [255, Math.round(255 - 120 * u), Math.round(90 + 165 * u)];
  }
}

function drawHeatmap(canvas, grid, peak, drawZeroLine) {
  const ctx = canvas.getContext("2d");
  const CW = canvas.width, CH = canvas.height;
  ctx.clearRect(0, 0, CW, CH);
  if (!grid || !grid.length || !grid[0].length) return;

  const H = grid.length, W = grid[0].length;
  let vmax = -1e9;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y][x] > vmax) vmax = grid[y][x];
  const vmin = vmax - 32.0;

  const off = document.createElement("canvas");
  off.width = W; off.height = H;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);
  for (let y = 0; y < H; y++) {
    const row = grid[H - 1 - y];
    for (let x = 0; x < W; x++) {
      const [r, g, b] = cyberColormap((row[x] - vmin) / (vmax - vmin + 1e-6));
      const idx = (y * W + x) * 4;
      img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, CW, CH);

  // Subtle HUD grid overlay
  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath(); ctx.moveTo((CW * i) / 4, 0); ctx.lineTo((CW * i) / 4, CH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, (CH * i) / 4); ctx.lineTo(CW, (CH * i) / 4); ctx.stroke();
  }
  if (drawZeroLine) {
    ctx.strokeStyle = "rgba(52, 211, 153, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(0, CH / 2); ctx.lineTo(CW, CH / 2); ctx.stroke();
    ctx.setLineDash([]);
  }

  // Target Lock Reticle
  if (peak && peak.rx_norm !== null && peak.ry_norm !== null) {
    const px = peak.rx_norm * CW;
    const py = (1 - peak.ry_norm) * CH;
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(px - 16, py); ctx.lineTo(px - 6, py);
    ctx.moveTo(px + 6, py); ctx.lineTo(px + 16, py);
    ctx.moveTo(px, py - 16); ctx.lineTo(px, py - 6);
    ctx.moveTo(px, py + 6); ctx.lineTo(px, py + 16);
    ctx.stroke();
  }
}

function drawRadar(canvas, state) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.43;
  ctx.clearRect(0, 0, W, H);

  // Concentric range rings
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 4; i++) {
    ctx.beginPath(); ctx.arc(cx, cy, (R * i) / 4, 0, Math.PI * 2); ctx.stroke();
  }
  // Crosshairs
  ctx.beginPath();
  ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
  ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
  ctx.stroke();

  // Rotating radar sweep wedge
  const sweepSpan = 0.52;
  const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, R);
  grad.addColorStop(0, "rgba(56, 189, 248, 0.28)");
  grad.addColorStop(1, "rgba(56, 189, 248, 0.015)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, R, sweepAngle - sweepSpan, sweepAngle);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + R * Math.cos(sweepAngle), cy + R * Math.sin(sweepAngle));
  ctx.stroke();

  // Receiver origin node
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath(); ctx.arc(cx, cy, 4, 0, Math.PI * 2); ctx.fill();

  // Target blip if detected
  if (state && state.latest && state.latest.path_m !== null && state.latest.trk_rr !== null) {
    const rNorm = Math.min(0.95, Math.max(0.12, state.latest.path_m / Math.max(1, state.max_range_m)));
    const vel = state.latest.trk_rr;
    const ang = -Math.PI / 2 + Math.max(-1.1, Math.min(1.1, vel / 3.0));
    const tx = cx + R * rNorm * Math.cos(ang);
    const ty = cy + R * rNorm * Math.sin(ang);

    ctx.fillStyle = "rgba(52, 211, 153, 0.22)";
    ctx.beginPath(); ctx.arc(tx, ty, 14, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#34d399"; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(tx, ty, 8, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#34d399";
    ctx.beginPath(); ctx.arc(tx, ty, 3.5, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = "#f1f5f9";
    ctx.font = "11px 'SF Mono', monospace";
    ctx.fillText(`${state.latest.path_m.toFixed(1)}m · ${vel >= 0 ? "+" : ""}${vel.toFixed(2)}m/s`, tx + 12, ty - 6);
  }
}

function drawTrack(canvas, history, vMin, vMax) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const light = isLightTheme();
  ctx.clearRect(0, 0, W, H);

  const padL = 44, padR = 12, padT = 12, padB = 14;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const mapY = (v) => padT + (1 - (v - vMin) / (vMax - vMin + 1e-6)) * plotH;

  // Grid & numeric Y-axis ticks
  ctx.strokeStyle = light ? "rgba(15, 23, 42, 0.12)" : "rgba(148, 163, 184, 0.12)";
  ctx.fillStyle = light ? "#475569" : "#94a3b8";
  ctx.font = "10px 'SF Mono', monospace";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const vTick = vMax - (i / 4) * (vMax - vMin);
    const y = mapY(vTick);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(vTick.toFixed(1), 4, y + 3.5);
  }
  const y0 = mapY(0);
  ctx.strokeStyle = light ? "rgba(5, 150, 105, 0.55)" : "rgba(52, 211, 153, 0.40)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(W - padR, y0); ctx.stroke();
  ctx.setLineDash([]);

  if (!history || history.length < 2) return;
  const n = history.length;
  const mapX = (i) => padL + (i / Math.max(1, n - 1)) * plotW;

  ctx.fillStyle = light ? "#d97706" : "#fbbf24";
  for (let i = 0; i < n; i++) {
    const v = history[i].raw_rr;
    if (v !== null && v !== undefined) {
      ctx.beginPath(); ctx.arc(mapX(i), mapY(v), 3.0, 0, Math.PI * 2); ctx.fill();
    }
  }

  ctx.strokeStyle = light ? "#0284c7" : "#38bdf8";
  ctx.shadowColor = light ? "transparent" : "rgba(56, 189, 248, 0.45)";
  ctx.shadowBlur = light ? 0 : 6;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < n; i++) {
    const v = history[i].trk_rr;
    if (v !== null && v !== undefined) {
      const x = mapX(i), y = mapY(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
    }
  }
  ctx.stroke();
  ctx.shadowBlur = 0;
}

const LAB_COLORS = ["#2563eb", "#f97316", "#10b981", "#e11d48", "#8b5cf6", "#06b6d4"];

function drawCfrSpectrum(canvas, cfrLinks) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const light = isLightTheme();
  ctx.clearRect(0, 0, W, H);
  if (!cfrLinks || !cfrLinks.length) return;

  const valid = cfrLinks.filter((l) => l.cfr_power_db && l.cfr_power_db.length > 1);
  if (!valid.length) return;

  let ymin = Infinity, ymax = -Infinity, maxSc = 1;
  for (const l of valid) {
    maxSc = Math.max(maxSc, l.cfr_power_db.length);
    for (const v of l.cfr_power_db) {
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
    }
  }
  if (!isFinite(ymin) || ymax - ymin < 2) { ymin = 0; ymax = 30; }
  const padY = (ymax - ymin) * 0.12;
  ymin -= padY; ymax += padY;

  const padL = 46, padR = 14, padT = 14, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const mapX = (k, n) => padL + (k / Math.max(1, n - 1)) * plotW;
  const mapY = (v) => padT + (1 - (v - ymin) / (ymax - ymin + 1e-6)) * plotH;

  // Crisp grid + numeric Y & X ticks
  ctx.strokeStyle = light ? "rgba(15, 23, 42, 0.12)" : "rgba(148, 163, 184, 0.14)";
  ctx.fillStyle = light ? "#334155" : "#94a3b8";
  ctx.font = "10px 'SF Mono', monospace";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const vTick = ymax - (i / 4) * (ymax - ymin);
    const y = mapY(vTick);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(vTick.toFixed(0) + " dB", 4, y + 3.5);
  }
  for (let i = 0; i <= 4; i++) {
    const kTick = Math.round((i / 4) * (maxSc - 1));
    const x = padL + (i / 4) * plotW;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(String(kTick), x - 6, H - 8);
  }

  // Overlaid per-TX CFR curves
  valid.forEach((l, idx) => {
    const col = LAB_COLORS[idx % LAB_COLORS.length];
    const arr = l.cfr_power_db;
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let k = 0; k < arr.length; k++) {
      const x = mapX(k, arr.length), y = mapY(arr[k]);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });

  // Compact Matplotlib-style legend (top right)
  const legW = 148, legH = valid.length * 15 + 10;
  const lx = W - padR - legW - 4, ly = padT + 4;
  ctx.fillStyle = light ? "rgba(255,255,255,0.9)" : "rgba(7,11,19,0.86)";
  ctx.strokeStyle = light ? "rgba(15,23,42,0.18)" : "rgba(148,163,184,0.25)";
  ctx.fillRect(lx, ly, legW, legH);
  ctx.strokeRect(lx, ly, legW, legH);
  valid.forEach((l, idx) => {
    const col = LAB_COLORS[idx % LAB_COLORS.length];
    const ry = ly + 13 + idx * 15;
    ctx.strokeStyle = col; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(lx + 8, ry - 3); ctx.lineTo(lx + 22, ry - 3); ctx.stroke();
    ctx.fillStyle = light ? "#0f172a" : "#e2e8f0";
    ctx.font = "10px 'SF Mono', monospace";
    ctx.fillText(`${l.label} (${Math.round(l.pkt_rate_hz)}Hz)`, lx + 28, ry);
  });
}

function drawCfrTimeline(canvas, cfrLinks) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const light = isLightTheme();
  ctx.clearRect(0, 0, W, H);
  if (!cfrLinks || !cfrLinks.length) return;

  const valid = cfrLinks.filter((l) => l.cfr_avg_hist && l.cfr_avg_hist.length > 1);
  if (!valid.length) return;

  let ymin = Infinity, ymax = -Infinity, maxLen = 2;
  for (const l of valid) {
    maxLen = Math.max(maxLen, l.cfr_avg_hist.length);
    for (const v of l.cfr_avg_hist) {
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
    }
  }
  if (!isFinite(ymin) || ymax - ymin < 1.5) { ymin -= 2; ymax += 2; }
  const padY = (ymax - ymin) * 0.14;
  ymin -= padY; ymax += padY;

  const padL = 46, padR = 14, padT = 14, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const mapY = (v) => padT + (1 - (v - ymin) / (ymax - ymin + 1e-6)) * plotH;

  ctx.strokeStyle = light ? "rgba(15, 23, 42, 0.12)" : "rgba(148, 163, 184, 0.14)";
  ctx.fillStyle = light ? "#334155" : "#94a3b8";
  ctx.font = "10px 'SF Mono', monospace";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const vTick = ymax - (i / 4) * (ymax - ymin);
    const y = mapY(vTick);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(vTick.toFixed(1) + " dB", 2, y + 3.5);
  }
  for (let i = 0; i <= 4; i++) {
    const x = padL + (i / 4) * plotW;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(i === 4 ? "NOW" : `-${Math.round((4 - i) * maxLen / 4)}`, x - 10, H - 8);
  }

  valid.forEach((l, idx) => {
    const col = LAB_COLORS[idx % LAB_COLORS.length];
    const arr = l.cfr_avg_hist;
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + ((maxLen - arr.length + i) / Math.max(1, maxLen - 1)) * plotW;
      const y = mapY(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });

  // Compact legend
  const legW = 112, legH = valid.length * 15 + 10;
  const lx = W - padR - legW - 4, ly = padT + 4;
  ctx.fillStyle = light ? "rgba(255,255,255,0.9)" : "rgba(7,11,19,0.86)";
  ctx.strokeStyle = light ? "rgba(15,23,42,0.18)" : "rgba(148,163,184,0.25)";
  ctx.fillRect(lx, ly, legW, legH);
  ctx.strokeRect(lx, ly, legW, legH);
  valid.forEach((l, idx) => {
    const col = LAB_COLORS[idx % LAB_COLORS.length];
    const ry = ly + 13 + idx * 15;
    ctx.strokeStyle = col; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(lx + 8, ry - 3); ctx.lineTo(lx + 22, ry - 3); ctx.stroke();
    ctx.fillStyle = light ? "#0f172a" : "#e2e8f0";
    ctx.font = "10px 'SF Mono', monospace";
    ctx.fillText(l.label, lx + 28, ry);
  });
}

const houseMapImg = new Image();
houseMapImg.src = "/assets/house_map.png";

const FLOOR_RX = { x: 0.060, y: 0.62, label: "ESP32-C6 (RX)" };
const FLOOR_TX_NODES = [
  { mac: "b8:27:eb:53:97:ac", x: 0.105, y: 0.86, label: "PI3-TX1" },
  { mac: "7e:03:f9:c7:74:f0", x: 0.160, y: 0.28, label: "SAMSUNG-S22" },
  { mac: "a4:50:46:1c:3f:29", x: 0.295, y: 0.62, label: "POCO-F1" },
  { mac: "d8:07:b6:33:03:f8", x: 0.295, y: 0.58, label: "HOMEAP-EXT" },
  { mac: "14:46:58:db:d7:4c", x: 0.640, y: 0.53, label: "MAIN-ONT" },
];
// Room 1 Restricted Geofence Box (normalized floorplan coordinates)
const GEOFENCE_BOX = { x1: 0.05, y1: 0.26, x2: 0.31, y2: 0.88, label: "ROOM 1 RESTRICTED ZONE" };

function drawFloorplan(canvas, state) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Fit house_map.png preserving aspect ratio
  let ox = 0, oy = 0, dw = W, dh = H;
  if (houseMapImg.complete && houseMapImg.naturalWidth > 0) {
    const ar = houseMapImg.naturalWidth / houseMapImg.naturalHeight;
    if (W / H > ar) {
      dh = H; dw = H * ar; ox = (W - dw) / 2; oy = 0;
    } else {
      dw = W; dh = W / ar; ox = 0; oy = (H - dh) / 2;
    }
    ctx.drawImage(houseMapImg, ox, oy, dw, dh);
  }
  const px = (nx) => ox + nx * dw;
  const py = (ny) => oy + ny * dh;

  const rxX = px(FLOOR_RX.x), rxY = py(FLOOR_RX.y);
  const nodeMap = {};
  if (state && state.nodes) {
    for (const n of state.nodes) nodeMap[n.mac] = n;
  }

  // Draw bistatic Fresnel/sensing corridors from each TX to ESP32-C6 RX
  const pulse = 0.5 + 0.5 * Math.sin(Date.now() / 220);
  for (const t of FLOOR_TX_NODES) {
    const txX = px(t.x), txY = py(t.y);
    const live = nodeMap[t.mac];
    const score = live ? (live.activity_score ?? 0) : 0;
    const rate = live ? (live.pkt_rate_hz ?? 0) : 0;
    const isSel = state && state.active_mac === t.mac;

    let col = "rgba(0, 255, 157, 0.22)";
    let stroke = "rgba(0, 255, 157, 0.70)";
    if (score >= 60) {
      col = `rgba(255, 59, 92, ${0.22 + 0.16 * pulse})`;
      stroke = "#ff3b5c";
    } else if (score >= 25) {
      col = `rgba(255, 183, 3, ${0.18 + 0.12 * pulse})`;
      stroke = "#ffb703";
    } else if (rate < 2) {
      col = "rgba(110, 148, 181, 0.08)";
      stroke = "rgba(110, 148, 181, 0.35)";
    }

    // Elliptical bistatic sensing corridor between TX and RX
    const mx = (rxX + txX) / 2, my = (rxY + txY) / 2;
    const dist = Math.hypot(txX - rxX, txY - rxY);
    const ang = Math.atan2(txY - rxY, txX - rxX);
    ctx.save();
    ctx.translate(mx, my);
    ctx.rotate(ang);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.ellipse(0, 0, dist * 0.54, Math.max(14, dist * 0.16), 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isSel ? 2.4 : 1.2;
    ctx.setLineDash(isSel ? [] : [4, 4]);
    ctx.beginPath();
    ctx.moveTo(-dist / 2, 0);
    ctx.lineTo(dist / 2, 0);
    ctx.stroke();
    ctx.restore();

    // TX pin
    ctx.fillStyle = stroke;
    ctx.beginPath(); ctx.arc(txX, txY, isSel ? 6.5 : 5, 0, Math.PI * 2); ctx.fill();
    if (isSel) {
      ctx.strokeStyle = "#00f0ff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(txX, txY, 10, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.fillStyle = "#dff6ff";
    ctx.font = "bold 11px monospace";
    const lbl = `${t.label}${rate >= 1 ? " " + Math.round(rate) + "Hz" : ""}`;
    ctx.fillText(lbl, txX - 18, txY + (t.y > 0.7 ? 18 : -10));
  }

  // Draw ESP32-C6 RX pin (with antenna cone pointing East into Room 1)
  ctx.fillStyle = "rgba(0, 240, 255, 0.14)";
  ctx.beginPath();
  ctx.moveTo(rxX, rxY);
  ctx.arc(rxX, rxY, 44, -0.65, 0.65);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#00f0ff";
  ctx.beginPath(); ctx.arc(rxX, rxY, 6.5, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = "#dff6ff"; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(rxX, rxY, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = "#38bdf8";
  ctx.font = "bold 11px 'SF Mono', monospace";
  ctx.fillText("ESP32-C6 RX", rxX + 12, rxY - 10);

  // Draw Room 1 Restricted Geofence Zone & live Intrusion Alarm
  if (geofenceArmed) {
    const gx = px(GEOFENCE_BOX.x1), gy = py(GEOFENCE_BOX.y1);
    const gw = px(GEOFENCE_BOX.x2) - gx, gh = py(GEOFENCE_BOX.y2) - gy;
    let breached = false;
    if (state && state.fused && state.fused.hot_xy && (state.fused.fused_level === "WALKING" || state.fused.fused_level === "HIGH ACTIVITY")) {
      const [hx, hy] = state.fused.hot_xy;
      breached = hx >= GEOFENCE_BOX.x1 && hx <= GEOFENCE_BOX.x2 && hy >= GEOFENCE_BOX.y1 && hy <= GEOFENCE_BOX.y2;
    }
    ctx.save();
    ctx.fillStyle = breached
      ? `rgba(244, 63, 94, ${0.14 + 0.14 * pulse})`
      : "rgba(244, 63, 94, 0.05)";
    ctx.fillRect(gx, gy, gw, gh);
    ctx.strokeStyle = breached ? "#f43f5e" : "rgba(244, 63, 94, 0.45)";
    ctx.lineWidth = breached ? 2.2 : 1.2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(gx, gy, gw, gh);
    ctx.setLineDash([]);
    ctx.fillStyle = breached ? "#f43f5e" : "rgba(244, 63, 94, 0.78)";
    ctx.font = "bold 10px 'SF Mono', monospace";
    ctx.fillText(breached ? "⚠ INTRUSION ALERT // ROOM 1 BREACH" : GEOFENCE_BOX.label, gx + 6, gy + 14);
    ctx.restore();
    if (breached && Date.now() - lastAlarmTs > 4000) {
      lastAlarmTs = Date.now();
      logConsole(`<span style="color:#f43f5e;font-weight:700;">ALARM</span> ROOM 1 GEOFENCE BREACH (${state.fused.fused_level}, ${state.fused.agreeing_links}/${state.fused.active_links} links)`);
    }
  }

  // Multistatic Fused Hot-Zone & 2D Velocity Vector Arrow
  if (state && state.fused && state.fused.hot_xy) {
    const fx = px(state.fused.hot_xy[0]);
    const fy = py(state.fused.hot_xy[1]);
    const fCol = state.fused.fused_level === "HIGH ACTIVITY" ? "#f43f5e"
      : (state.fused.fused_level === "WALKING" ? "#fbbf24" : "#38bdf8");
    ctx.fillStyle = state.fused.fused_level === "HIGH ACTIVITY"
      ? `rgba(244, 63, 94, ${0.18 + 0.12 * pulse})`
      : `rgba(56, 189, 248, ${0.16 + 0.10 * pulse})`;
    ctx.beginPath(); ctx.arc(fx, fy, 22, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = fCol; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(fx, fy, 11, 0, Math.PI * 2); ctx.stroke();

    if (state.fused.vel_xy) {
      const vx = state.fused.vel_xy[0], vy = state.fused.vel_xy[1];
      const mag = Math.hypot(vx, vy);
      if (mag > 0.15) {
        const scale = Math.min(48, 16 + mag * 10);
        const ax = fx + (vx / mag) * scale;
        const ay = fy + (vy / mag) * scale;
        ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(fx, fy); ctx.lineTo(ax, ay); ctx.stroke();
        ctx.fillStyle = "#f1f5f9";
        ctx.beginPath(); ctx.arc(ax, ay, 3.5, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  // Saved Channel-Charting Anchor Diamonds + Live 2D Channel-Charting Position & Trail
  if (state && state.charting) {
    const ch = state.charting;
    const pill = document.getElementById("chartStatusPill");
    if (pill && !pill.textContent.includes("TRAINING")) {
      if (ch.recording_mode === "anchor") {
        pill.textContent = `PINNING ANCHOR (${ch.recording_frames}f)...`;
        pill.style.color = "#ff3b5c";
      } else if (ch.recording_mode === "walk") {
        pill.textContent = `WALKING (${ch.recording_frames}f)...`;
        pill.style.color = "#fbbf24";
      } else if (ch.model_loaded) {
        pill.textContent = `2D READY (${ch.num_anchors} anc)`;
        pill.style.color = "#00ff9d";
      } else {
        pill.textContent = `2D: ${ch.num_anchors} anc`;
        pill.style.color = "#38bdf8";
      }
    }
    if (ch.anchors && ch.anchors.length) {
      for (let i = 0; i < ch.anchors.length; i++) {
        const a = ch.anchors[i];
        const ax = px(a.x), ay = py(a.y);
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = "rgba(14, 165, 233, 0.85)";
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 1.6;
        ctx.fillRect(-5, -5, 10, 10);
        ctx.strokeRect(-5, -5, 10, 10);
        ctx.restore();
        if (a.name) {
          ctx.font = "bold 11px 'SF Mono', monospace";
          const tw = ctx.measureText(a.name).width;
          const bx = ax + 9, by = ay - 9;
          ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1;
          ctx.fillRect(bx - 4, by - 2, tw + 8, 16);
          ctx.strokeRect(bx - 4, by - 2, tw + 8, 16);
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(a.name, bx, by + 10);
        }
      }
    }
    if (ch.trail && ch.trail.length > 1) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < ch.trail.length; i++) {
        const tx = px(ch.trail[i][0]), ty = py(ch.trail[i][1]);
        if (i === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
      }
      ctx.stroke();
    }
    if (ch.pos_xy) {
      const cxp = px(ch.pos_xy[0]), cyp = py(ch.pos_xy[1]);
      ctx.fillStyle = `rgba(56, 189, 248, ${0.22 + 0.14 * pulse})`;
      ctx.beginPath(); ctx.arc(cxp, cyp, 15, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(cxp, cyp, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      let nearPlace = "";
      if (ch.anchors && ch.anchors.length) {
        let bestD = 0.12;
        for (const a of ch.anchors) {
          if (!a.name) continue;
          const d = Math.hypot(ch.pos_xy[0] - a.x, ch.pos_xy[1] - a.y);
          if (d < bestD) { bestD = d; nearPlace = a.name; }
        }
      }
      ctx.fillStyle = isLightTheme() ? "#0f172a" : "#f8fafc";
      ctx.font = "bold 10px 'SF Mono', monospace";
      ctx.fillText(nearPlace ? `2D: ${nearPlace}` : "2D CHART", cxp + 10, cyp - 8);
    }
  }

  // Store transform for click hit-testing
  canvas._mapBox = { ox, oy, dw, dh };
}

document.getElementById("floorCanvas").addEventListener("click", async (ev) => {
  const c = ev.currentTarget;
  if (!c._mapBox) return;
  const rect = c.getBoundingClientRect();
  const cx = ((ev.clientX - rect.left) / rect.width) * c.width;
  const cy = ((ev.clientY - rect.top) / rect.height) * c.height;
  const { ox, oy, dw, dh } = c._mapBox;
  if (anchorMode) {
    const nx = (cx - ox) / Math.max(1, dw);
    const ny = (cy - oy) / Math.max(1, dh);
    if (nx >= 0 && nx <= 1 && ny >= 0 && ny <= 1) {
      const placeName = window.prompt("Name this place (e.g. Sofa, Desk, Doorway) — click OK then stand still 5s:", "");
      if (placeName === null) return;
      const cleanName = placeName.trim();
      logConsole(`<span class="warn">ANCHOR</span> Stand still for 5s at <strong>${cleanName || `(${nx.toFixed(2)}, ${ny.toFixed(2)})`}</strong>...`);
      try {
        const r = await fetch("/api/charting/anchor", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ x: nx, y: ny, duration_s: 5, name: cleanName }),
        });
        const d = await r.json();
        logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">ANCHOR</span> ${d.message}`);
      } catch (e) {}
    }
    return;
  }
  let best = null, bestD = 32;
  for (const t of FLOOR_TX_NODES) {
    const d = Math.hypot(cx - (ox + t.x * dw), cy - (oy + t.y * dh));
    if (d < bestD) { bestD = d; best = t; }
  }
  if (best) { selectedMac = best.mac; pollOnce(); }
});

function drawActivity(canvas, history) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Threshold guide lines at 25 (WALKING) and 60 (HIGH ACTIVITY)
  const yWalk = H * (1 - 0.25);
  const yHigh = H * (1 - 0.60);
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255, 183, 3, 0.35)";
  ctx.beginPath(); ctx.moveTo(0, yWalk); ctx.lineTo(W, yWalk); ctx.stroke();
  ctx.strokeStyle = "rgba(255, 59, 92, 0.40)";
  ctx.beginPath(); ctx.moveTo(0, yHigh); ctx.lineTo(W, yHigh); ctx.stroke();
  ctx.setLineDash([]);

  if (!history || !history.length) return;
  const n = history.length;
  const barW = Math.max(4, (W - 16) / Math.max(n, 20));
  for (let i = 0; i < n; i++) {
    const score = history[i].activity_score ?? 0;
    const bh = Math.max(2, (score / 100) * (H - 12));
    const x = 8 + i * ((W - 16) / Math.max(n, 1));
    const y = H - 6 - bh;
    ctx.fillStyle = score >= 60 ? "#ff3b5c" : (score >= 25 ? "#ffb703" : "#00ff9d");
    ctx.fillRect(x, y, Math.max(2, barW - 2), bh);
  }
}

function renderNodes(nodes, activeMac) {
  const bar = document.getElementById("nodeBar");
  const tag = document.getElementById("nodeCountTag");
  if (!nodes || !nodes.length) return;
  const shown = meshOnly ? nodes.filter((n) => n.known) : nodes;
  const list = shown.length ? shown : nodes;
  if (tag) tag.textContent = `(${list.length} SHOWN)`;
  bar.innerHTML = "";
  for (const n of list) {
    const chip = document.createElement("div");
    chip.className = "node-chip" + (n.mac === activeMac ? " active" : "");
    chip.innerHTML = `<strong>${n.label}</strong> <span class="mac">${n.mac}</span> <span class="rate">${n.pkt_rate_hz.toFixed(0)} Hz</span>`;
    chip.onclick = () => { selectedMac = n.mac; pollOnce(); };
    bar.appendChild(chip);
  }
}

function appendLog(s) {
  if (s.cpi_count === lastLoggedCpi) return;
  lastLoggedCpi = s.cpi_count;
  const box = document.getElementById("logLines");
  const ts = new Date().toTimeString().slice(0, 8);
  const L = s.latest;
  const div = document.createElement("div");
  if (L.num_peaks > 0 && L.raw_rr !== null) {
    div.innerHTML = `<span class="ts">[${ts}]</span> <span class="hit">TARGET LOCK</span> link=${s.active_label} cpi=#${s.cpi_count} v_raw=${L.raw_rr.toFixed(2)}m/s v_trk=${(L.trk_rr ?? 0).toFixed(2)}m/s path=${(L.path_m ?? 0).toFixed(1)}m snr=${(L.snr_db ?? 0).toFixed(1)}dB`;
  } else if (s.cpi_count % 5 === 0) {
    div.innerHTML = `<span class="ts">[${ts}]</span> <span class="warn">SCAN</span> link=${s.active_label} cpi=#${s.cpi_count} background_clutter_suppressed peaks=0`;
  } else {
    return;
  }
  box.appendChild(div);
  while (box.children.length > 40) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

async function pollOnce() {
  try {
    const url = selectedMac ? `/api/state?mac=${encodeURIComponent(selectedMac)}` : "/api/state";
    const resp = await fetch(url);
    if (!resp.ok) return;
    const s = await resp.json();
    lastState = s;

    document.getElementById("mode").textContent = s.mode.toUpperCase();
    document.getElementById("preset").textContent = s.preset.toUpperCase();
    document.getElementById("bw").textContent = s.bandwidth_mhz + " MHz";
    document.getElementById("cpiCount").textContent = s.cpi_count;
    document.getElementById("activeLinkLabel").textContent = `LINK: ${s.active_label} (${s.active_mac})`;

    const confirmed = Boolean(s.latest.confirmed_lock);
    const actLevel = s.latest.activity_level || "QUIET";
    const mp = document.getElementById("motionPill");
    if (confirmed) {
      mp.className = "pill alert";
      document.getElementById("motionState").textContent = "CONFIRMED LOCK";
    } else if (actLevel === "STANDBY") {
      mp.className = "pill";
      document.getElementById("motionState").textContent = "STANDBY";
    } else if (actLevel === "OCCUPIED") {
      mp.className = "pill";
      document.getElementById("motionState").textContent = "OCCUPIED";
    } else {
      mp.className = "pill live";
      document.getElementById("motionState").textContent = "CLEAR";
    }
    document.getElementById("radarTag").textContent = confirmed ? "3/5 TARGET LOCKED" : (actLevel === "STANDBY" ? "LOW-RATE STANDBY" : "SWEEP ACTIVE");
    document.getElementById("radarInfo").textContent = confirmed
      ? `LOCK: ${(s.latest.path_m ?? 0).toFixed(1)}m @ ${(s.latest.trk_rr ?? 0).toFixed(2)}m/s`
      : "LOCK: STANDBY";

    if (s.fused) {
      const f = s.fused;
      const spd = f.speed_mps !== null && f.speed_mps !== undefined ? ` · ${f.speed_mps.toFixed(1)} m/s` : "";
      const ai = f.ai_label ? ` · AI: ${f.ai_label} ${(f.ai_conf * 100).toFixed(0)}%` : "";
      document.getElementById("floorStatusTag").textContent =
        `FUSED: ${f.fused_level} (${f.agreeing_links}/${f.active_links} LINKS${spd}${ai})`;
    }

    const fmt = (v, u) => (v === null || v === undefined) ? "-- " + u : v.toFixed(2) + " " + u;
    document.getElementById("mVel").textContent = fmt(s.latest.trk_rr, "m/s");
    document.getElementById("mRawVel").textContent = fmt(s.latest.raw_rr, "m/s");
    document.getElementById("mDyn").textContent = fmt(s.latest.dyn_range_db, "dB");
    document.getElementById("mSnr").textContent = fmt(s.latest.snr_db, "dB");
    document.getElementById("mPeaks").textContent = s.latest.num_peaks;

    const actScore = s.latest.activity_score ?? 0;
    const kpiAct = document.getElementById("kpiAct");
    const actFill = document.getElementById("actBarFill");
    document.getElementById("mActLevel").textContent = actLevel;
    document.getElementById("actScoreTag").textContent = `SCORE: ${actScore.toFixed(0)} / 100`;
    const md = s.latest.md_features || {};
    const mdStr = md.md_spread_mps !== undefined ? ` · SPREAD ${md.md_spread_mps}m/s · PRES ${s.latest.presence_score_db ?? 0}dB` : "";
    document.getElementById("actDynInfo").textContent = `DYN: ${(s.latest.dyn_range_db ?? 0).toFixed(1)} dB${mdStr}`;
    actFill.style.width = `${Math.min(100, Math.max(0, actScore))}%`;
    if (actLevel === "STANDBY") {
      kpiAct.className = "kpi"; actFill.style.background = "#64748b";
    } else if (actLevel === "OCCUPIED") {
      kpiAct.className = "kpi"; actFill.style.background = "#38bdf8";
    } else if (actScore >= 60) {
      kpiAct.className = "kpi red"; actFill.style.background = "#f43f5e";
    } else if (actScore >= 25) {
      kpiAct.className = "kpi amber"; actFill.style.background = "#fbbf24";
    } else {
      kpiAct.className = "kpi green"; actFill.style.background = "#34d399";
    }

    document.getElementById("rdX").textContent = `PATH: 0 .. ${s.max_range_m.toFixed(1)} m`;
    document.getElementById("rdY").textContent = `RATE: ${s.v_min.toFixed(1)} .. ${s.v_max.toFixed(1)} m/s`;
    document.getElementById("specY").textContent = `RATE: ${s.v_min.toFixed(1)} .. ${s.v_max.toFixed(1)} m/s`;

    renderNodes(s.nodes, s.active_mac);
    drawHeatmap(document.getElementById("rdCanvas"), s.rd_db, s.peak_norm, true);
    drawHeatmap(document.getElementById("specCanvas"), s.spectrogram_db, null, true);
    drawTrack(document.getElementById("trkCanvas"), s.history, s.v_min, s.v_max);
    drawCfrSpectrum(document.getElementById("cfrSpecCanvas"), s.cfr_links);
    drawCfrTimeline(document.getElementById("cfrTimeCanvas"), s.cfr_links);
    drawActivity(document.getElementById("actCanvas"), s.history);
    appendLog(s);
  } catch (e) {}
}

function animateRadar() {
  if (!paused) {
    sweepAngle = (sweepAngle + 0.045) % (Math.PI * 2);
    drawRadar(document.getElementById("radarCanvas"), lastState);
    drawFloorplan(document.getElementById("floorCanvas"), lastState);
  }
  requestAnimationFrame(animateRadar);
}
animateRadar();

function logConsole(html) {
  const box = document.getElementById("logLines");
  const ts = new Date().toTimeString().slice(0, 8);
  const div = document.createElement("div");
  div.innerHTML = `<span class="ts">[${ts}]</span> ${html}`;
  box.appendChild(div);
  while (box.children.length > 50) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

function renderFleet(fleet) {
  const grid = document.getElementById("fleetGrid");
  if (!fleet || !fleet.length) return;
  grid.innerHTML = "";
  for (const n of fleet) {
    const stClass = n.tx_running ? "tx" : (n.online ? "idle" : "off");
    const card = document.createElement("div");
    card.className = "fleet-card";
    const wakeBtn = n.can_wake
      ? `<button class="cmd-btn warn" onclick="fleetCmd('${n.id}','wake')">&#9889; Wake</button>`
      : "";
    card.innerHTML = `
      <div class="fleet-meta">
        <div class="name">${n.label} <span style="color:var(--muted);font-weight:400;font-size:0.7rem;">(${n.ssh_target})</span></div>
        <div class="sub">MAC ${n.mac}</div>
        <div class="fleet-status ${stClass}">&#9679; ${n.detail}</div>
      </div>
      <div class="fleet-btns">
        ${wakeBtn}
        <button class="cmd-btn ok" onclick="fleetCmd('${n.id}','start')">Start</button>
        <button class="cmd-btn danger" onclick="fleetCmd('${n.id}','stop')">Stop</button>
      </div>
    `;
    grid.appendChild(card);
  }
}

async function fleetRefresh() {
  try {
    const resp = await fetch("/api/fleet");
    if (resp.ok) {
      const data = await resp.json();
      renderFleet(data.fleet);
    }
  } catch (e) {}
}

async function fleetCmd(node, action) {
  const rate = Number(document.getElementById("txRateSelect").value || 60);
  logConsole(`<span class="warn">CMD</span> Sending <strong>${action.toUpperCase()}</strong> -> <strong>${node.toUpperCase()}</strong> (${rate} Hz)...`);
  try {
    const resp = await fetch("/api/fleet", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node, action, rate_hz: rate }),
    });
    if (resp.ok) {
      const data = await resp.json();
      renderFleet(data.fleet);
      for (const m of (data.messages || [])) {
        logConsole(`<span class="${data.ok ? 'hit' : 'warn'}">FLEET</span> ${m}`);
      }
    }
  } catch (e) {
    logConsole(`<span class="warn">ERR</span> Fleet command failed: ${e}`);
  }
}

async function refreshMl() {
  try {
    const resp = await fetch("/api/ml");
    if (!resp.ok) return;
    const m = await resp.json();
    const tag = document.getElementById("aiModelTag");
    const trainBtn = document.getElementById("trainMlBtn");
    if (m.training && m.training.active) {
      tag.textContent = `TRAINING ON MPS... ${m.training.status || ''}`;
      tag.style.color = "#38bdf8";
      if (trainBtn) trainBtn.disabled = true;
    } else {
      if (trainBtn) trainBtn.disabled = false;
      if (m.recording && m.recording.active) {
        tag.textContent = `RECORDING ${m.recording.label} (${m.recording.frames} frames)...`;
        tag.style.color = "#ff3b5c";
      } else if (m.model_loaded) {
        tag.textContent = `AI READY (${m.classes.length} cls: ${m.classes.join("/")})`;
        tag.style.color = "#00ff9d";
      } else {
        tag.textContent = "AI MODEL: NOT TRAINED YET";
        tag.style.color = "#ffb703";
      }
    }
    const entries = Object.entries(m.recordings || {});
    const sumEl = document.getElementById("recSummary");
    if (entries.length) {
      sumEl.textContent = "SAVED: " + entries.map(([k, v]) => `${k}=${v.clips} (${v.frames}f)`).join(" | ");
      // Keep datalist synced with all existing recorded labels
      const dl = document.getElementById("recLabelList");
      if (dl) {
        const existing = new Set(Array.from(dl.options).map(o => o.value));
        entries.forEach(([k]) => {
          if (!existing.has(k)) {
            const opt = document.createElement("option");
            opt.value = k;
            dl.appendChild(opt);
          }
        });
      }
    } else {
      sumEl.textContent = "SAVED CLIPS: NONE — record labeled clips, then click Train AI";
    }
    // Render compact Recent Clips list with 1-click Retag & Delete
    const box = document.getElementById("recentClipsBox");
    if (box) {
      const clips = (m.recent_clips || []).slice(0, 4);
      if (!clips.length) {
        box.innerHTML = "";
      } else {
        box.innerHTML = clips.map(c => `
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-family:var(--font-mono);font-size:0.66rem;padding:3px 6px;border:1px solid var(--border);border-radius:4px;background:rgba(15,23,42,0.35);">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
              <strong style="color:var(--cyan);">${c.label}</strong> · ${c.frames}f · ${c.filename.replace("clip_", "").replace(".npz", "")}
            </span>
            <span style="display:flex;gap:4px;flex-shrink:0;">
              <button class="cmd-btn" style="padding:1px 6px;font-size:0.62rem;" onclick="retagClip('${c.label}','${c.filename}')">&#9998; Retag</button>
              <button class="cmd-btn danger" style="padding:1px 6px;font-size:0.62rem;" onclick="deleteClip('${c.label}','${c.filename}')">&times;</button>
            </span>
          </div>`).join("");
      }
    }
  } catch (e) {}
}

async function startRecording() {
  const label = (document.getElementById("recLabel").value || "").trim().toUpperCase();
  if (!label) {
    logConsole(`<span class="warn">REC</span> Enter a tag name before recording.`);
    return;
  }
  const duration_s = Number(document.getElementById("recDur").value || 15);
  const mac = selectedMac || (lastState ? lastState.active_mac : "");
  logConsole(`<span class="warn">REC</span> Starting ${duration_s}s labeled capture for <strong>${label}</strong>...`);
  try {
    const resp = await fetch("/api/record", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, duration_s, mac }),
    });
    if (resp.ok) {
      const d = await resp.json();
      logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">REC</span> ${d.message}`);
      refreshMl();
    }
  } catch (e) {}
}

async function retagClip(oldLabel, filename) {
  const proposed = window.prompt(`New tag for ${filename} (currently ${oldLabel}):`, oldLabel);
  if (!proposed || proposed.trim().toUpperCase() === oldLabel) return;
  try {
    const resp = await fetch("/api/ml/retag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ old_label: oldLabel, filename, new_label: proposed.trim() }),
    });
    const d = await resp.json();
    logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">TAG</span> ${d.message}`);
    refreshMl();
  } catch (e) {}
}

async function deleteClip(label, filename) {
  if (!window.confirm(`Delete ${label}/${filename}?`)) return;
  try {
    const resp = await fetch("/api/ml/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, filename }),
    });
    const d = await resp.json();
    logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">DEL</span> ${d.message}`);
    refreshMl();
  } catch (e) {}
}

async function triggerTrainMl() {
  logConsole(`<span class="warn">ML</span> Launching Apple Silicon MPS training (25 epochs, zero-leakage split)...`);
  try {
    const resp = await fetch("/api/ml/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ epochs: 25 }),
    });
    const d = await resp.json();
    logConsole(`<span class="${d.ok ? 'hit' : 'warn'}">ML</span> ${d.message}`);
    refreshMl();
  } catch (e) {}
}

refreshMl();
setInterval(refreshMl, 4000);

fleetRefresh();
setInterval(fleetRefresh, 10000);

async function pollLoop() {
  if (!paused) await pollOnce();
  setTimeout(pollLoop, 160);
}
pollLoop();
</script>
</body>
</html>
"""


class DashboardState:
    """Thread-safe ring buffer of the latest Range-Doppler and tracking state for one link."""

    def __init__(
        self,
        cfg: WifiCsiConfig,
        mode: str,
        *,
        mac: str = "sim:00:00:00:00:01",
        label: str = "SIM-TX1",
        history_len: int = 80,
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        self.mac = mac
        self.label = label
        self._lock = threading.RLock()
        self.cpi_count = 0
        self.pkt_count = 0
        self._pkt_times: deque[float] = deque(maxlen=600)
        self._last_seen: float = time.monotonic()
        self.rd_db: list[list[float]] = []
        self.spec_cols: deque[list[float]] = deque(maxlen=history_len)
        self.history: deque[dict[str, Any]] = deque(maxlen=history_len)
        self.cfr_power_db: list[float] = []
        self.cfr_avg_hist: deque[float] = deque(maxlen=history_len)
        self.latest: dict[str, Any] = {
            "time_s": 0.0,
            "raw_rr": None,
            "trk_rr": None,
            "path_m": None,
            "snr_db": None,
            "num_peaks": 0,
            "dyn_range_db": 0.0,
            "activity_score": 0.0,
            "activity_level": "QUIET",
            "ai_label": None,
            "ai_conf": None,
        }
        self._recent_hits: deque[int] = deque(maxlen=10)
        self._latest_rd_norm: np.ndarray | None = None
        self._classifier: LiveRdClassifier | None = None
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_label = ""
        self._rec_end_t = 0.0
        self._rec_frames: list[np.ndarray] = []
        self._rec_data_dir = Path("data/recordings")
        self.peak_norm: dict[str, float | None] = {"rx_norm": None, "ry_norm": None}
        _, path_m, rr = cfg.compute_axes()
        self.max_range_m = float(path_m[-1])
        self.v_min = float(np.min(rr))
        self.v_max = float(np.max(rr))

    def note_packet(self) -> None:
        now = time.monotonic()
        with self._lock:
            self.pkt_count += 1
            self._last_seen = now
            self._pkt_times.append(now)

    def packet_rate_hz(self, window_s: float = 3.0) -> float:
        now = time.monotonic()
        with self._lock:
            if not self._pkt_times or (now - self._last_seen) > 5.0:
                return 0.0
            cutoff = now - window_s
            recent = sum(1 for t in self._pkt_times if t >= cutoff)
            if recent < 2:
                return 0.0
            span = min(window_s, max(0.5, now - self._pkt_times[0]))
            return recent / span

    def start_recording(self, label: str, duration_s: float, data_dir: Path) -> None:
        with self._rec_lock:
            self._rec_active = True
            self._rec_label = label
            self._rec_end_t = time.monotonic() + max(2.0, min(120.0, float(duration_s)))
            self._rec_frames = []
            self._rec_data_dir = data_dir

    def recording_status(self) -> dict[str, Any]:
        with self._rec_lock:
            return {
                "active": self._rec_active,
                "label": self._rec_label,
                "frames": len(self._rec_frames),
            }

    def update(self, det: CpiDetection) -> None:
        rd = det.rd_power_db
        step_d = max(1, rd.shape[0] // 96)
        rd_small = rd[::step_d, :]
        spec_col = np.max(rd_small, axis=1)

        # Capture frame if a labeled ML recording is active on this link
        with self._rec_lock:
            if self._rec_active:
                self._rec_frames.append(rd.copy())
                if time.monotonic() >= self._rec_end_t:
                    frames_to_save = list(self._rec_frames)
                    lbl = self._rec_label
                    out_dir = self._rec_data_dir
                    self._rec_active = False
                    self._rec_frames = []
                    if frames_to_save:
                        save_labeled_clip(
                            out_dir,
                            lbl,
                            frames_to_save,
                            metadata={"mac": self.mac, "label": self.label, "preset": self.cfg.name},
                        )

        ai_label: str | None = None
        ai_conf: float | None = None
        if self._classifier is not None:
            try:
                ai_label, ai_conf, _probs = self._classifier.predict(rd)
            except Exception:
                ai_label, ai_conf = None, None

        rx_norm = None
        ry_norm = None
        if det.peak_path_length_m is not None and det.peak_range_rate_mps is not None:
            rx_norm = float(det.peak_path_length_m / max(1e-6, self.max_range_m))
            ry_norm = float(
                (self.v_max - det.peak_range_rate_mps)
                / max(1e-6, self.v_max - self.v_min)
            )
            ry_norm = 1.0 - ry_norm

        dyn_range_db = float(np.max(rd) - np.median(rd))
        rd_norm = normalize_rd_frame(rd)

        with self._lock:
            self.cpi_count += 1
            self._latest_rd_norm = rd_norm
            if det.cfr_power_db is not None:
                self.cfr_power_db = np.round(det.cfr_power_db, 2).tolist()
                self.cfr_avg_hist.append(round(float(det.cfr_avg_db), 2))
            self._recent_hits.append(1 if det.num_cfar_peaks > 0 else 0)
            hit_ratio = sum(self._recent_hits) / max(1, len(self._recent_hits))
            # Calibrated on real ESP32-C6 baselines: quiet ~15 dB & <10% hits;
            # walking/running ~18-22+ dB & 25-60%+ hits.
            act_score = float(np.clip((dyn_range_db - 14.5) * 7.5 + hit_ratio * 65.0, 0.0, 100.0))
            if act_score >= 60.0:
                act_level = "HIGH ACTIVITY"
            elif act_score >= 25.0:
                act_level = "WALKING"
            elif det.static_presence:
                act_level = "OCCUPIED"
            else:
                act_level = "QUIET"

            self.rd_db = np.round(rd_small, 2).tolist()
            self.spec_cols.append(np.round(spec_col, 2).tolist())
            self.latest = {
                "time_s": round(det.time_s, 3),
                "raw_rr": None if det.peak_range_rate_mps is None else round(det.peak_range_rate_mps, 3),
                "trk_rr": None if det.tracked_range_rate_mps is None else round(det.tracked_range_rate_mps, 3),
                "path_m": None if det.peak_path_length_m is None else round(det.peak_path_length_m, 3),
                "snr_db": None if det.peak_snr_db is None else round(det.peak_snr_db, 2),
                "num_peaks": det.num_cfar_peaks,
                "confirmed_lock": bool(det.confirmed_lock),
                "presence_score_db": round(float(det.presence_score_db), 2),
                "static_presence": bool(det.static_presence),
                "md_features": det.md_features,
                "dyn_range_db": round(dyn_range_db, 2),
                "activity_score": round(act_score, 1),
                "activity_level": act_level,
                "ai_label": ai_label,
                "ai_conf": None if ai_conf is None else round(ai_conf, 3),
            }
            self.peak_norm = {"rx_norm": rx_norm, "ry_norm": ry_norm}
            self.history.append(self.latest)

    def snapshot(
        self,
        nodes: list[dict[str, Any]] | None = None,
        *,
        fused: dict[str, Any] | None = None,
        cfr_links: list[dict[str, Any]] | None = None,
        charting: dict[str, Any] | None = None,
        min_live_rate_hz: float = 25.0,
    ) -> dict[str, Any]:
        live_rate = self.packet_rate_hz() if self.mode == "live-esp" else self.cfg.packet_rate_hz
        with self._lock:
            cols = list(self.spec_cols)
            spec_grid: list[list[float]] = []
            if cols:
                n_rows = len(cols[0])
                spec_grid = [[cols[c][r] for c in range(len(cols))] for r in range(n_rows)]
            latest_out = dict(self.latest)
            peak_out = dict(self.peak_norm)
            if self.mode == "live-esp" and live_rate < min_live_rate_hz:
                latest_out["activity_level"] = "STANDBY"
                latest_out["activity_score"] = 0.0
                latest_out["confirmed_lock"] = False
                latest_out["num_peaks"] = 0
                latest_out["raw_rr"] = None
                latest_out["trk_rr"] = None
                peak_out = {"rx_norm": None, "ry_norm": None}
            return {
                "mode": self.mode,
                "preset": self.cfg.name,
                "bandwidth_mhz": self.cfg.bandwidth_hz / 1e6,
                "active_mac": self.mac,
                "active_label": self.label,
                "nodes": nodes or [{"mac": self.mac, "label": self.label, "pkt_rate_hz": round(self.cfg.packet_rate_hz, 1)}],
                "fused": fused,
                "charting": charting,
                "cfr_links": cfr_links if cfr_links is not None else [
                    {
                        "mac": self.mac,
                        "label": self.label,
                        "pkt_rate_hz": round(live_rate, 1),
                        "cfr_power_db": list(self.cfr_power_db),
                        "cfr_avg_hist": list(self.cfr_avg_hist),
                    }
                ],
                "cpi_count": self.cpi_count,
                "max_range_m": self.max_range_m,
                "v_min": self.v_min,
                "v_max": self.v_max,
                "latest": latest_out,
                "peak_norm": peak_out,
                "rd_db": self.rd_db,
                "spectrogram_db": spec_grid,
                "history": list(self.history),
            }


class MultiLinkRegistry:
    """Tracks per-MAC DashboardState objects so the UI can switch live TX nodes."""

    def __init__(
        self,
        cfg: WifiCsiConfig,
        mode: str,
        *,
        data_dir: str | Path = "data/recordings",
        model_path: str | Path = "models/room_classifier.pt",
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        self.data_dir = Path(data_dir)
        self.model_path = Path(model_path)
        self.classifier: LiveRdClassifier | None = None
        if self.model_path.exists():
            try:
                self.classifier = LiveRdClassifier(self.model_path)
            except Exception:
                self.classifier = None
        self._lock = threading.RLock()
        self._states: dict[str, DashboardState] = {}
        self._fuser = MultistaticFuser(min_rate_hz=25.0)
        # Fusion-layer ML recorder & live MPS inference state
        self._rec_active: bool = False
        self._rec_label: str = ""
        self._rec_end_t: float = 0.0
        self._rec_frames: list[np.ndarray] = []
        self._rec_links_seen: set[str] = set()
        self._fused_ai_label: str | None = None
        self._fused_ai_conf: float | None = None
        self._train_active: bool = False
        self._train_status: str = ""
        self._train_metrics: dict[str, Any] = {}
        # Device-Free Channel Charting (Tap-to-Anchor + Triplet Walk)
        self.chart_dir = Path("data/charting")
        self.chart_model_path = Path("models/channel_chart.pt")
        self.charter: LiveChannelCharter | None = None
        if self.chart_model_path.exists():
            try:
                self.charter = LiveChannelCharter(self.chart_model_path)
            except Exception:
                self.charter = None
        self._chart_mode: str = ""  # "", "anchor", "walk"
        self._chart_end_t: float = 0.0
        self._chart_xy_target: tuple[float, float] = (0.0, 0.0)
        self._chart_name: str = ""
        self._chart_fps: list[np.ndarray] = []
        self._chart_ts: list[float] = []
        self._chart_pos_xy: list[float] | None = None
        self._chart_trail: deque[list[float]] = deque(maxlen=16)

    def get_or_create(self, mac: str) -> DashboardState:
        key = mac.lower()
        with self._lock:
            if key not in self._states:
                label = KNOWN_NODE_LABELS.get(key, f"NODE-{len(self._states) + 1}")
                st = DashboardState(self.cfg, self.mode, mac=key, label=label)
                self._states[key] = st
            return self._states[key]

    def on_link_cpi(self) -> None:
        """Compute multi-link fused Range-Doppler frame for ML recording & live MPS inference."""
        active_norms: list[np.ndarray] = []
        active_labels: list[str] = []
        with self._lock:
            for st in self._states.values():
                if st._latest_rd_norm is None:
                    continue
                if self.mode == "live-esp":
                    if st.mac not in KNOWN_NODE_LABELS or st.packet_rate_hz() < 25.0:
                        continue
                active_norms.append(st._latest_rd_norm)
                active_labels.append(st.label)

        if not active_norms:
            return
        fused_norm = fuse_rd_frames(active_norms, already_normalized=True)

        # Live Fusion-Layer MPS inference
        if self.classifier is not None:
            try:
                lbl, conf, _ = self.classifier.predict(fused_norm, already_normalized=True)
                with self._lock:
                    self._fused_ai_label = lbl
                    self._fused_ai_conf = round(conf, 3)
            except Exception:
                pass

        # Fusion-Layer Dataset Recording
        frames_to_save: list[np.ndarray] | None = None
        save_label = ""
        save_links: list[str] = []
        with self._lock:
            if self._rec_active:
                self._rec_frames.append(fused_norm)
                self._rec_links_seen.update(active_labels)
                if time.monotonic() >= self._rec_end_t:
                    frames_to_save = list(self._rec_frames)
                    save_label = self._rec_label
                    save_links = sorted(self._rec_links_seen)
                    self._rec_active = False
                    self._rec_frames = []
                    self._rec_links_seen = set()

        if frames_to_save:
            save_labeled_clip(
                self.data_dir,
                save_label,
                frames_to_save,
                metadata={
                    "source": "fusion_layer",
                    "links": save_links,
                    "preset": self.cfg.name,
                    "geometry": current_room_geometry(),
                },
                already_normalized=True,
            )

        # Device-Free Channel Charting: build 192-dim multi-link CFR fingerprint
        cfr_map: dict[str, list[float]] = {}
        with self._lock:
            for mac, st in self._states.items():
                if st.cfr_power_db:
                    cfr_map[mac] = list(st.cfr_power_db)
        fp = build_csi_fingerprint(cfr_map)

        if self.charter is not None and float(np.linalg.norm(fp)) > 0.1:
            try:
                px, py = self.charter.predict(fp)
                with self._lock:
                    self._chart_pos_xy = [px, py]
                    self._chart_trail.append([px, py])
            except Exception:
                pass

        save_chart_kind = ""
        save_chart_fps: list[np.ndarray] = []
        save_chart_ts: list[float] = []
        save_chart_xy = (0.0, 0.0)
        save_chart_name = ""
        with self._lock:
            if self._chart_mode:
                self._chart_fps.append(fp)
                self._chart_ts.append(time.monotonic())
                if time.monotonic() >= self._chart_end_t:
                    save_chart_kind = self._chart_mode
                    save_chart_fps = list(self._chart_fps)
                    save_chart_ts = list(self._chart_ts)
                    save_chart_xy = self._chart_xy_target
                    save_chart_name = self._chart_name
                    self._chart_mode = ""
                    self._chart_fps = []
                    self._chart_ts = []

        if save_chart_kind == "anchor" and save_chart_fps:
            save_anchor_capture(self.chart_dir, save_chart_xy[0], save_chart_xy[1], save_chart_fps, name=save_chart_name)
        elif save_chart_kind == "walk" and len(save_chart_fps) >= 5:
            save_walk_capture(self.chart_dir, save_chart_fps, save_chart_ts)

    def charting_status(self) -> dict[str, Any]:
        summary = charting_summary(self.chart_dir)
        with self._lock:
            return {
                **summary,
                "model_loaded": self.charter is not None,
                "recording_mode": self._chart_mode,
                "recording_frames": len(self._chart_fps),
                "pos_xy": self._chart_pos_xy,
                "trail": list(self._chart_trail),
            }

    def start_chart_anchor(self, x: float, y: float, duration_s: float = 5.0, name: str = "") -> tuple[bool, str]:
        with self._lock:
            self._chart_mode = "anchor"
            self._chart_xy_target = (float(x), float(y))
            self._chart_name = name
            self._chart_end_t = time.monotonic() + max(2.0, float(duration_s))
            self._chart_fps = []
            self._chart_ts = []
        return True, f"Recording {duration_s:.0f}s anchor at ({x:.2f}, {y:.2f})"

    def start_chart_walk(self, duration_s: float = 60.0) -> tuple[bool, str]:
        with self._lock:
            self._chart_mode = "walk"
            self._chart_end_t = time.monotonic() + max(5.0, float(duration_s))
            self._chart_fps = []
            self._chart_ts = []
        return True, f"Recording {duration_s:.0f}s unlabeled walk for Channel Charting triplet loss"

    def train_chart_model(self) -> tuple[bool, str, dict[str, Any]]:
        try:
            res = train_channel_chart(self.chart_dir, self.chart_model_path, device="auto")
            self.charter = LiveChannelCharter(self.chart_model_path)
            return (
                True,
                f"2D Channel Chart trained on {res['device']} ({res['num_anchors']} anchors, {res['walk_frames']} walk frames, err={res['mean_anchor_err']})",
                res,
            )
        except Exception as exc:
            return False, str(exc), {}

    def ml_status(self) -> dict[str, Any]:
        with self._lock:
            rec = {
                "active": self._rec_active,
                "label": self._rec_label,
                "frames": len(self._rec_frames),
            }
            ai_label = self._fused_ai_label
            ai_conf = self._fused_ai_conf
            training = {
                "active": self._train_active,
                "status": self._train_status,
                "metrics": dict(self._train_metrics),
            }
        return {
            "model_loaded": self.classifier is not None,
            "classes": self.classifier.classes if self.classifier is not None else [],
            "scope": "fusion_layer",
            "ai_label": ai_label,
            "ai_conf": ai_conf,
            "recording": rec,
            "training": training,
            "recordings": list_recordings(self.data_dir),
            "recent_clips": list_recent_clips(self.data_dir, limit=8),
        }

    def trigger_record(self, label: str, duration_s: float, mac: str | None = None) -> tuple[bool, str]:
        try:
            clean_label = sanitize_label(label)
        except ValueError as exc:
            return False, str(exc)
        with self._lock:
            active_labels = [
                st.label
                for st in self._states.values()
                if self.mode == "simulate"
                or (st.mac in KNOWN_NODE_LABELS and st.packet_rate_hz() >= 25.0)
            ]
            if not active_labels and not self._states:
                return False, "No active RF link available to record"
            self._rec_label = clean_label
            self._rec_end_t = time.monotonic() + max(2.0, float(duration_s))
            self._rec_frames = []
            self._rec_links_seen = set(active_labels)
            self._rec_active = True
        link_str = " + ".join(sorted(active_labels)) if active_labels else "ALL ACTIVE LINKS"
        return True, f"Recording {duration_s:.0f}s of {clean_label} on FUSION LAYER ({link_str})"

    def retag_clip(self, old_label: str, filename: str, new_label: str) -> tuple[bool, str]:
        return retag_recording(self.data_dir, old_label, filename, new_label)

    def delete_clip(self, label: str, filename: str) -> tuple[bool, str]:
        return delete_recording(self.data_dir, label, filename)

    def trigger_train_ml(self, epochs: int = 25) -> tuple[bool, str]:
        with self._lock:
            if self._train_active:
                return False, "ML training is already running in the background"
            self._train_active = True
            self._train_status = f"Starting ({epochs} epochs)..."
            self._train_metrics = {}

        def _worker() -> None:
            try:
                metrics = train_classifier(
                    self.data_dir,
                    self.model_path,
                    epochs=max(5, min(60, int(epochs))),
                )
                clf = LiveRdClassifier(self.model_path)
                with self._lock:
                    self.classifier = clf
                    self._train_metrics = metrics
                    val_acc = float(metrics.get("val_accuracy", 0.0)) * 100.0
                    bal_acc = float(metrics.get("balanced_val_accuracy", val_acc / 100.0)) * 100.0
                    self._train_status = f"Done: {val_acc:.1f}% val / {bal_acc:.1f}% macro ({len(clf.classes)} cls)"
            except Exception as exc:
                with self._lock:
                    self._train_status = f"Failed: {exc}"
            finally:
                with self._lock:
                    self._train_active = False

        threading.Thread(target=_worker, daemon=True, name="wisac-ml-train").start()
        return True, f"Training started on Apple Silicon MPS ({epochs} epochs); model will hot-reload automatically"

    def snapshot(self, requested_mac: str | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            # Prune stale unknown random-MAC probe transmitters (> 45s silent)
            stale = [
                k
                for k, st in self._states.items()
                if k not in KNOWN_NODE_LABELS
                and self.mode == "live-esp"
                and (now - st._last_seen) > 45.0
            ]
            for k in stale:
                del self._states[k]
            items = list(self._states.items())
        if not items:
            empty = DashboardState(self.cfg, self.mode, mac="scanning", label="SCANNING")
            return empty.snapshot(nodes=[])

        nodes = []
        fuse_inputs = []
        for _k, st in items:
            known = st.mac in KNOWN_NODE_LABELS
            rate = round(st.packet_rate_hz() if self.mode == "live-esp" else self.cfg.packet_rate_hz, 1)
            # Only surface known mesh nodes or currently active links (>= 2 Hz or >= 1 CPI)
            if not known and self.mode == "live-esp" and rate < 2.0 and st.cpi_count < 1:
                continue
            low_rate = self.mode == "live-esp" and rate < 25.0
            sc = 0.0 if low_rate else st.latest.get("activity_score", 0.0)
            lvl = "STANDBY" if low_rate else st.latest.get("activity_level", "QUIET")
            entry = {
                "mac": st.mac,
                "label": st.label,
                "known": known,
                "pkt_rate_hz": rate,
                "cpi_count": st.cpi_count,
                "activity_score": sc,
                "activity_level": lvl,
                "confirmed_lock": False if low_rate else bool(st.latest.get("confirmed_lock", False)),
                "static_presence": False if low_rate else bool(st.latest.get("static_presence", False)),
                "trk_rr": None if low_rate else st.latest.get("trk_rr"),
            }
            nodes.append(entry)
            if known or self.mode == "simulate":
                fuse_inputs.append(entry)
        if not nodes:
            nodes = [
                {
                    "mac": st.mac,
                    "label": st.label,
                    "known": st.mac in KNOWN_NODE_LABELS,
                    "pkt_rate_hz": round(st.packet_rate_hz(), 1),
                    "cpi_count": st.cpi_count,
                }
                for _k, st in items[:8]
            ]

        # Known mesh nodes first (sorted by live rate), then top active external links (capped at 12)
        nodes.sort(key=lambda n: (not n["known"], -n["pkt_rate_hz"], -n["cpi_count"]))
        nodes = nodes[:12]

        fused = self._fuser.fuse(fuse_inputs, is_simulate=(self.mode == "simulate"))
        with self._lock:
            fused["ai_label"] = self._fused_ai_label
            fused["ai_conf"] = self._fused_ai_conf

        chosen: DashboardState | None = None
        if requested_mac and requested_mac.lower() in self._states:
            chosen = self._states[requested_mac.lower()]
        else:
            # Prefer PI3-TX1 (cleanest hardware clock) when active (>= 20 Hz)
            pi_mac = "b8:27:eb:53:97:ac"
            if pi_mac in self._states and self._states[pi_mac].packet_rate_hz() >= 20.0:
                chosen = self._states[pi_mac]
            else:
                top_mac = nodes[0]["mac"]
                chosen = self._states[top_mac]
        # Build multi-link overlaid CFR telemetry for RF Lab plots (top 5 known/active links)
        cfr_links: list[dict[str, Any]] = []
        for n in nodes:
            if len(cfr_links) >= 5:
                break
            if not n.get("known") and self.mode == "live-esp":
                continue
            st_obj = self._states.get(n["mac"])
            if st_obj is None:
                continue
            with st_obj._lock:
                if st_obj.cfr_power_db:
                    cfr_links.append(
                        {
                            "mac": st_obj.mac,
                            "label": st_obj.label,
                            "pkt_rate_hz": n["pkt_rate_hz"],
                            "cfr_power_db": list(st_obj.cfr_power_db),
                            "cfr_avg_hist": list(st_obj.cfr_avg_hist),
                        }
                    )

        return chosen.snapshot(
            nodes=nodes,
            fused=fused,
            cfr_links=cfr_links,
            charting=self.charting_status(),
        )


def _sim_worker(cfg: WifiCsiConfig, registry: MultiLinkRegistry, stop_event: threading.Event) -> None:
    st = registry.get_or_create("sim:00:00:00:00:01")
    st.label = "SIM-TX1"
    proc = WifiIsacProcessor(cfg)
    stream = generate_synthetic_wifi_csi(cfg, duration_s=12.0, snr_db=25.0, seed=42)
    W, S = cfg.cpi_packets, cfg.cpi_stride
    stride_s = S / cfg.packet_rate_hz
    t_offset = 0.0
    while not stop_event.is_set():
        for start in range(0, stream.csi.shape[0] - W + 1, S):
            if stop_event.is_set():
                break
            end = start + W
            mid_t = t_offset + 0.5 * (float(stream.timestamps_s[start]) + float(stream.timestamps_s[end - 1]))
            det = proc.process_cpi(stream.csi[start:end], time_s=mid_t)
            st.update(det)
            registry.on_link_cpi()
            stop_event.wait(stride_s)
        t_offset += float(stream.timestamps_s[-1])


def _live_esp_worker(
    cfg: WifiCsiConfig,
    registry: MultiLinkRegistry,
    stop_event: threading.Event,
    *,
    port: str,
    baud: int,
    mac: str | None,
) -> None:
    procs: dict[str, WifiIsacProcessor] = {}
    bufs: dict[str, list[np.ndarray]] = {}
    ts_bufs: dict[str, list[float]] = {}
    target_scs: dict[str, int] = {}

    for ts_s, pkt_mac, vec in iter_esp_csi_serial(port, baudrate=baud, expected_mac=mac):
        if stop_event.is_set():
            break
        key = pkt_mac.lower()
        st = registry.get_or_create(key)
        st.note_packet()

        if key not in target_scs:
            target_scs[key] = int(vec.shape[0])
            procs[key] = WifiIsacProcessor(cfg)
            bufs[key] = []
            ts_bufs[key] = []
        if vec.shape[0] != target_scs[key]:
            continue

        bufs[key].append(vec)
        ts_bufs[key].append(ts_s)
        if len(bufs[key]) >= cfg.cpi_packets:
            window = np.stack(bufs[key][-cfg.cpi_packets :], axis=0)[:, None, :]
            win_ts = np.asarray(ts_bufs[key][-cfg.cpi_packets :], dtype=np.float64)
            det = procs[key].process_cpi(window, time_s=float(win_ts[-1]), timestamps_s=win_ts)
            st.update(det)
            registry.on_link_cpi()
            bufs[key] = bufs[key][cfg.cpi_stride :]
            ts_bufs[key] = ts_bufs[key][cfg.cpi_stride :]


def create_server(
    cfg: WifiCsiConfig,
    *,
    mode: str = "simulate",
    host: str = "127.0.0.1",
    port_http: int = 8080,
    serial_port: str | None = None,
    baud: int = 921600,
    mac: str | None = None,
) -> tuple[ThreadingHTTPServer, MultiLinkRegistry, threading.Event, threading.Thread]:
    """Create the HTTP command-center server and start its background sensing thread."""
    registry = MultiLinkRegistry(cfg, mode=mode)

    def _on_phone_discovered(mac: str, label: str) -> None:
        KNOWN_NODE_LABELS[mac.lower()] = label

    fleet = FleetController(on_discover=_on_phone_discovered)
    stop_event = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path in (
                "/assets/house_map.png",
                "/assets/wisac_logo.png",
                "/assets/wisac_mark.png",
                "/assets/wisac_infographic.png",
            ):
                asset_name = parsed.path.split("/")[-1]
                img_path = Path(__file__).resolve().parent / "assets" / asset_name
                if img_path.exists():
                    body = img_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=300")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            elif parsed.path in ("/download/wisac-tx-beacon.apk", "/download/nisac-tx-beacon.apk"):
                apk_path = Path(__file__).resolve().parent.parent / "android_tx_app" / "nisac-tx-beacon.apk"
                if apk_path.exists():
                    body = apk_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/vnd.android.package-archive")
                    self.send_header("Content-Disposition", 'attachment; filename="wisac-tx-beacon.apk"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            elif parsed.path == "/readme":
                readme_path = Path(__file__).resolve().parent.parent / "docs" / "COMMAND_CENTER_README.html"
                if readme_path.exists():
                    body = readme_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            elif parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                req_mac = qs.get("mac", [None])[0]
                self._send_json(registry.snapshot(requested_mac=req_mac))
            elif parsed.path == "/api/fleet":
                self._send_json({"ok": True, "fleet": fleet.status_all()})
            elif parsed.path == "/api/ml":
                self._send_json(registry.ml_status())
            elif parsed.path == "/api/charting":
                self._send_json(registry.charting_status())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in (
                "/api/fleet",
                "/api/record",
                "/api/ml/retag",
                "/api/ml/delete",
                "/api/ml/train",
                "/api/charting/anchor",
                "/api/charting/walk",
                "/api/charting/train",
            ):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json({"ok": False, "message": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
                    return
                if parsed.path == "/api/fleet":
                    res = fleet.execute(
                        node=str(req.get("node", "all")),
                        action=str(req.get("action", "status")),
                        rate_hz=float(req.get("rate_hz", 60.0)),
                    )
                    self._send_json(res)
                elif parsed.path == "/api/record":
                    ok, msg = registry.trigger_record(
                        label=str(req.get("label", "EMPTY")),
                        duration_s=float(req.get("duration_s", 15.0)),
                        mac=req.get("mac"),
                    )
                    self._send_json({"ok": ok, "message": msg, **registry.ml_status()})
                elif parsed.path == "/api/ml/retag":
                    ok, msg = registry.retag_clip(
                        old_label=str(req.get("old_label", "")),
                        filename=str(req.get("filename", "")),
                        new_label=str(req.get("new_label", "")),
                    )
                    self._send_json({"ok": ok, "message": msg, **registry.ml_status()})
                elif parsed.path == "/api/ml/delete":
                    ok, msg = registry.delete_clip(
                        label=str(req.get("label", "")),
                        filename=str(req.get("filename", "")),
                    )
                    self._send_json({"ok": ok, "message": msg, **registry.ml_status()})
                elif parsed.path == "/api/ml/train":
                    ok, msg = registry.trigger_train_ml(epochs=int(req.get("epochs", 25)))
                    self._send_json({"ok": ok, "message": msg, **registry.ml_status()})
                elif parsed.path == "/api/charting/anchor":
                    ok, msg = registry.start_chart_anchor(
                        x=float(req.get("x", 0.16)),
                        y=float(req.get("y", 0.58)),
                        duration_s=float(req.get("duration_s", 5.0)),
                        name=str(req.get("name", "")),
                    )
                    self._send_json({"ok": ok, "message": msg, **registry.charting_status()})
                elif parsed.path == "/api/charting/walk":
                    ok, msg = registry.start_chart_walk(duration_s=float(req.get("duration_s", 60.0)))
                    self._send_json({"ok": ok, "message": msg, **registry.charting_status()})
                else:
                    ok, msg, res = registry.train_chart_model()
                    self._send_json({"ok": ok, "message": msg, "metrics": res, **registry.charting_status()})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    if mode == "simulate":
        worker = threading.Thread(target=_sim_worker, args=(cfg, registry, stop_event), daemon=True)
    elif mode == "live-esp":
        if not serial_port:
            raise ValueError("serial_port is required for live-esp mode")
        worker = threading.Thread(
            target=_live_esp_worker,
            args=(cfg, registry, stop_event),
            kwargs={"port": serial_port, "baud": baud, "mac": mac},
            daemon=True,
        )
    else:
        raise ValueError(f"Unsupported dashboard mode: {mode}")

    server = ThreadingHTTPServer((host, port_http), Handler)
    worker.start()
    return server, registry, stop_event, worker


def run_dashboard(
    cfg: WifiCsiConfig,
    *,
    mode: str = "simulate",
    host: str = "127.0.0.1",
    port_http: int = 8080,
    serial_port: str | None = None,
    baud: int = 921600,
    mac: str | None = None,
) -> None:
    server, _registry, stop_event, _worker = create_server(
        cfg,
        mode=mode,
        host=host,
        port_http=port_http,
        serial_port=serial_port,
        baud=baud,
        mac=mac,
    )
    print(f"WiSAC Command Center ({mode}, {cfg.name}) listening at http://{host}:{port_http}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
