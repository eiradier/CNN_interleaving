"""Canal en el dominio del tiempo (TDL/CDL de TR 38.901 vía Sionna), con ICI.

Modelo por trayectos, igual que TR 38.901 §7.7:

    y_r(t) = sum_p a_{r,p}(t) x(t - tau_p)

* ``a_{r,p}(t)`` y ``tau_p`` salen de los generadores TDL/CDL de Sionna. Los
  coeficientes se generan a fs/``decim`` (fs/16 >= 1,9 MHz, cientos de veces
  el Doppler máximo de 6,5 kHz) y se interpolan linealmente a fs (error
  relativo ~ (2 pi fD Ts)^2/8 < 1e-6).
* El retardo fraccionario ``x(t - tau_p)`` se aplica en frecuencia sobre la
  trama completa con relleno de ceros (retardo de banda limitada exacto).

Equivale a ``cir_to_time_channel`` + ``ApplyTimeChannel`` de Sionna
(``channel_taps.py``, comparado en los tests), que truncan la sinc a
[l_min, l_max], pero usa O(P·Ns) memoria en vez de O(L·Ns) más la de la suma
de rayos a fs, lo que hace posible simular 100 MHz (fs = 122,88 MHz) en CPU.
Como a_p(t) varía dentro de cada símbolo, la ICI queda incluida.

Para la CSI perfecta se da el canal medio de cada símbolo (término diagonal
de la matriz de ICI): H[l,k] = sum_p abar_{p,l} exp(-j 2 pi k df tau_p), con
abar_{p,l} la media de a_p sobre la ventana FFT del símbolo l.
"""
from __future__ import annotations

import numpy as np
import torch

from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray

from .config import SimConfig
from .nr import PdschGrid

C_LIGHT = 299_792_458.0


def doppler_hz(speed_kmh: float, fc: float) -> float:
    return speed_kmh / 3.6 * fc / C_LIGHT


def make_model(cfg: SimConfig, speed_range_kmh: tuple[float, float] | None = None):
    """Modelo TDL/CDL. Con ``speed_range_kmh`` = (vmin, vmax), Sionna sortea una
    velocidad uniforme en ese rango para cada realización (usado en el dataset)."""
    fc = cfg.carrier_frequency_hz
    v = cfg.speed_kmh / 3.6 if cfg.time_varying else 0.0
    vmin, vmax = (v, v) if speed_range_kmh is None else (speed_range_kmh[0] / 3.6,
                                                         speed_range_kmh[1] / 3.6)
    kind, prof = cfg.channel_model.split("-")
    if kind == "TDL":
        return TDL(prof, delay_spread=cfg.delay_spread_s, carrier_frequency=fc,
                   min_speed=vmin, max_speed=vmax, num_rx_ant=cfg.n_rx, num_tx_ant=1,
                   device=cfg.device)
    if kind == "CDL":
        # Antenas omni de un solo elemento: potencia media del canal = 1 (comprobado).
        ut = PanelArray(num_rows_per_panel=1, num_cols_per_panel=cfg.n_rx,
                        polarization="single", polarization_type="V",
                        antenna_pattern="omni", carrier_frequency=fc, device=cfg.device)
        bs = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1,
                        polarization="single", polarization_type="V",
                        antenna_pattern="omni", carrier_frequency=fc, device=cfg.device)
        return CDL(prof, delay_spread=cfg.delay_spread_s, carrier_frequency=fc,
                   ut_array=ut, bs_array=bs, direction="downlink",
                   min_speed=vmin, max_speed=vmax, device=cfg.device)
    raise ValueError(cfg.channel_model)


class TimeChannel:
    decim = 16
    l_min = 0          # sin desplazamiento de la ventana FFT en el demodulador

    def __init__(self, cfg: SimConfig, grid: PdschGrid):
        self.cfg, self.grid = cfg, grid
        self.model = make_model(cfg)
        self.fs = grid.sample_rate
        self.ns = grid.num_time_samples
        # relleno para el retardo circular: retardo máx. (13 DS cubre A/C/D) + colas
        pad = int(np.ceil(13 * cfg.delay_spread_s * self.fs)) + 64
        self.n_fft = self.ns + pad

    # ------------------------------------------------------------------
    def realize(self, batch: int):
        """Realización del canal: (a [B, n_rx, P, Ns], tau [B, P])."""
        step = max(1, self.cfg.channel_chunk)
        a_all, tau_all = [], []
        n_c = int(np.ceil(self.ns / self.decim)) + 2
        t = torch.arange(self.ns, device=self.cfg.device) / self.decim
        i0 = t.floor().long()
        for b0 in range(0, batch, step):
            nb_ = min(step, batch - b0)
            if self.cfg.time_varying:
                a, tau = self.model(nb_, n_c, self.fs / self.decim)
            else:
                a, tau = self.model(nb_, 1, self.fs / self.decim)
                a = a.expand(*a.shape[:-1], n_c)
            a = a[:, 0, :, 0, 0]                       # [B, n_rx, P, n_c]
            w = (t - i0).to(a.real.dtype)
            a_all.append(a[..., i0] * (1 - w) + a[..., i0 + 1] * w)
            tau_all.append(tau[:, 0, 0])               # [B, P]
        return torch.cat(a_all, 0), torch.cat(tau_all, 0)

    def taps(self, batch: int):
        """Una realización de canal (compartible entre mapeos)."""
        return self.realize(batch)

    def propagate(self, x_time: torch.Tensor, real) -> torch.Tensor:
        """x_time [B, Ns] -> y [B, n_rx, Ns] sin ruido."""
        a, tau = real
        X = torch.fft.fft(x_time, n=self.n_fft)                       # [B, F]
        f = torch.fft.fftfreq(self.n_fft, d=1 / self.fs).to(tau.device).double()
        y = torch.zeros(x_time.shape[0], a.shape[1], self.ns, dtype=a.dtype, device=a.device)
        for p in range(tau.shape[1]):   # bucle en trayectos: memoria O(B·Ns)
            ph = torch.exp(-2j * np.pi * f[None, :] * tau[:, p:p + 1].double())
            xd = torch.fft.ifft(X * ph.to(X.dtype))[:, :self.ns]      # x(t - tau_p)
            y += a[:, :, p, :] * xd[:, None, :]
        return y

    def mean_symbol_channel(self, real) -> torch.Tensor:
        """Canal medio por símbolo y subportadora ocupada [B, n_rx, n_symbols, n_sc]."""
        a, tau = real
        g = self.grid
        N = g.fft_size
        starts = torch.as_tensor(g.symbol_start, device=a.device)
        cs = torch.cumsum(torch.nn.functional.pad(a.to(torch.complex128), (1, 0)), dim=-1)
        abar = (cs[..., starts + N] - cs[..., starts]) / N               # [B, rx, P, S]
        k = (torch.arange(g.n_sc, device=a.device) + g.first_sc - N // 2).double()
        df = self.cfg.subcarrier_spacing_hz
        E = torch.exp(-2j * np.pi * df * tau.double()[:, :, None] * k[None, None, :])  # [B, P, K]
        return torch.einsum("brps,bpk->brsk", abar.to(E.dtype), E).to(a.dtype)
