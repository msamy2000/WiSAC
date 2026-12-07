"""Wi-Fi CSI physical-layer and DSP presets for aerial_isac.sensing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerial_isac.sensing.const import SPEED_OF_LIGHT


@dataclass(frozen=True)
class WifiCsiConfig:
    """Configuration for a Wi-Fi OFDM CSI sensing link."""

    name: str
    carrier_freq_hz: float
    bandwidth_hz: float
    subcarrier_spacing_hz: float
    n_antennas: int
    n_subcarriers: int
    packet_rate_hz: float
    cpi_packets: int
    cpi_stride: int
    fft_size_delay: int
    fft_size_doppler: int
    max_range_m: float = 40.0
    clutter_method: str = "gram"
    svd_num_clutter: int = 1
    slow_time_window: str = "hann"
    phase_comp_mode: str = "band_xcorr_common"
    zero_doppler_anchor: bool = True
    cfar_pfa: float = 1e-6
    cfar_guard: tuple[int, int] = (2, 2)
    cfar_train: tuple[int, int] = (6, 8)
    nms_size: tuple[int, int] = (3, 3)
    min_doppler_mps: float = 0.25
    normalize_packet_power: bool = False
    use_nudft_timestamps: bool = False

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.carrier_freq_hz

    @property
    def range_resolution_m(self) -> float:
        """Bistatic path-length resolution c / B."""
        return SPEED_OF_LIGHT / self.bandwidth_hz

    @property
    def max_unambiguous_range_rate_mps(self) -> float:
        """Half of the unambiguous bistatic range-rate span."""
        return 0.5 * self.packet_rate_hz * self.wavelength_m

    @property
    def cpi_duration_s(self) -> float:
        return self.cpi_packets / self.packet_rate_hz

    def compute_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (range_keep_idx, path_length_m, range_rate_mps).

        Conventions match aerial_isac docs/overview.md:
        - path_length_m: bistatic path length R_TX + R_RX in metres.
        - range_rate_mps: d(path_length)/dt in m/s (positive when lengthening).
        """
        df = self.subcarrier_spacing_hz
        d_len = SPEED_OF_LIGHT / (self.fft_size_delay * df)
        full_path_m = np.arange(self.fft_size_delay, dtype=np.float64) * d_len
        keep = np.nonzero(full_path_m <= self.max_range_m)[0]
        if keep.size == 0:
            keep = np.arange(min(self.fft_size_delay, 64))
        path_length_m = full_path_m[keep]

        D = self.fft_size_doppler
        doppler_hz = (np.arange(D, dtype=np.float64) - (D // 2)) * (
            self.packet_rate_hz / D
        )
        # Positive phase rate corresponds to shortening path length, so
        # range_rate = -lambda * f_d (positive = moving away / lengthening).
        range_rate_mps = -doppler_hz * self.wavelength_m
        return keep, path_length_m, range_rate_mps


PRESETS: dict[str, WifiCsiConfig] = {
    # Intel Wi-Fi 6E AX211 (Windows laptop booted into Ubuntu Live USB + PicoScenes)
    "ax211_160mhz": WifiCsiConfig(
        name="ax211_160mhz",
        carrier_freq_hz=5.25e9,
        bandwidth_hz=160e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=2,
        n_subcarriers=468,
        packet_rate_hz=200.0,
        cpi_packets=128,
        cpi_stride=32,
        fft_size_delay=1024,
        fft_size_doppler=256,
        max_range_m=35.0,
    ),
    "ax211_80mhz": WifiCsiConfig(
        name="ax211_80mhz",
        carrier_freq_hz=5.21e9,
        bandwidth_hz=80e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=2,
        n_subcarriers=234,
        packet_rate_hz=200.0,
        cpi_packets=128,
        cpi_stride=32,
        fft_size_delay=512,
        fft_size_doppler=256,
        max_range_m=35.0,
    ),
    # ESP32-C6 DevKitC N16 over Dual USB-C (esp-csi: live 64-tone 20 MHz, Wi-Fi 6 HE-LTF, HT40)
    "esp32c6_live_20mhz": WifiCsiConfig(
        name="esp32c6_live_20mhz",
        carrier_freq_hz=2.437e9,
        bandwidth_hz=20e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=1,
        n_subcarriers=64,
        packet_rate_hz=100.0,
        cpi_packets=64,
        cpi_stride=16,
        fft_size_delay=256,
        fft_size_doppler=128,
        max_range_m=45.0,
        svd_num_clutter=1,
        cfar_pfa=1e-6,
        cfar_guard=(2, 1),
        cfar_train=(8, 4),
        min_doppler_mps=0.30,
        normalize_packet_power=True,
        use_nudft_timestamps=True,
    ),
    "esp32c6_wifi6_20mhz": WifiCsiConfig(
        name="esp32c6_wifi6_20mhz",
        carrier_freq_hz=2.437e9,
        bandwidth_hz=20e6,
        subcarrier_spacing_hz=78_125.0,
        n_antennas=1,
        n_subcarriers=242,
        packet_rate_hz=100.0,
        cpi_packets=64,
        cpi_stride=16,
        fft_size_delay=512,
        fft_size_doppler=128,
        max_range_m=45.0,
        cfar_guard=(2, 1),
        cfar_train=(8, 4),
    ),
    "esp32c6_40mhz": WifiCsiConfig(
        name="esp32c6_40mhz",
        carrier_freq_hz=2.437e9,
        bandwidth_hz=40e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=1,
        n_subcarriers=114,
        packet_rate_hz=100.0,
        cpi_packets=64,
        cpi_stride=16,
        fft_size_delay=512,
        fft_size_doppler=128,
        max_range_m=45.0,
        cfar_guard=(2, 1),
        cfar_train=(8, 4),
    ),
    # ESP32-S3 over USB-C (esp-csi)
    "esp32_40mhz": WifiCsiConfig(
        name="esp32_40mhz",
        carrier_freq_hz=2.437e9,
        bandwidth_hz=40e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=1,
        n_subcarriers=114,
        packet_rate_hz=100.0,
        cpi_packets=64,
        cpi_stride=16,
        fft_size_delay=512,
        fft_size_doppler=128,
        max_range_m=45.0,
        cfar_guard=(2, 1),
        cfar_train=(8, 4),
    ),
    "esp32_20mhz": WifiCsiConfig(
        name="esp32_20mhz",
        carrier_freq_hz=2.437e9,
        bandwidth_hz=20e6,
        subcarrier_spacing_hz=312_500.0,
        n_antennas=1,
        n_subcarriers=52,
        packet_rate_hz=100.0,
        cpi_packets=64,
        cpi_stride=16,
        fft_size_delay=256,
        fft_size_doppler=128,
        max_range_m=45.0,
        cfar_guard=(2, 1),
        cfar_train=(8, 4),
    ),
}


def get_preset(name: str) -> WifiCsiConfig:
    if name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown Wi-Fi CSI preset '{name}'. Available: {valid}")
    return PRESETS[name]
