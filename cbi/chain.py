"""Cadena de enlace PDSCH sin CNN (paso 1).

bits -> DlschCodec (CRC, segmentación, LDPC, rate matching, scrambling PDSCH)
     -> QAM -> mapeo configurable a RE de datos -> DMRS -> OFDM (CP NR)
     -> canal TDL/CDL en el tiempo -> demodulación OFDM -> ruido
     -> CSI (perfecta = canal medio por símbolo, ICI como ruido) -> MRC
     -> desmapeo QAM (LLR) -> deshacer mapeo -> decodificación LDPC por CB.

Ruido: se añade en frecuencia, tras el demodulador. Como la FFT de Sionna es
unitaria y el ruido es blanco, es estadísticamente idéntico a añadirlo en el
tiempo y permite reutilizar la misma realización de canal para todas las SNR.
SNR = Es/N0 por RE de datos (energía media de símbolo 1, potencia media del
canal 1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import sionna.phy
from sionna.phy.mapping import Demapper, Mapper
from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator

from .channel import TimeChannel
from .codec import DlschCodec
from .estimation import ls_estimate
from .config import SimConfig
from .mapping import build_order, demap_symbols, map_symbols
from .nr import PdschGrid


def set_seeds(seed: int) -> None:
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)


@dataclass
class Frame:
    """Resultado sin ruido de una trama (se reutiliza para todas las SNR)."""
    u: torch.Tensor          # [B, S, TBS] bits de información
    cb_true: torch.Tensor    # [B, S, C, K_cb]
    y: torch.Tensor          # [B, n_rx, n_symbols, n_sc] sin ruido
    h: torch.Tensor          # [B, n_rx, n_symbols, n_sc] canal medio por símbolo
    ici_var: torch.Tensor    # [B, n_rx, n_symbols] potencia de ICI medida por símbolo
    x_grid: torch.Tensor     # [B, n_symbols, n_sc] rejilla transmitida


class Link:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.grid = g = PdschGrid(cfg)
        p = g.tb_params
        self.codec = DlschCodec(p["tbs"], p["cb_size"], p["num_cb"], p["cw_lengths"], p["qm"],
                                p["target_rate"], cfg.n_rnti, cfg.n_id, cfg.ldpc_iterations,
                                cfg.device, cfg.ldpc_decoder)
        qm = g.tb_params["qm"]
        self.mapper = Mapper("qam", qm, device=cfg.device)
        self.demapper = Demapper(cfg.demapping_method, "qam", qm, device=cfg.device)
        re_l, re_k = g.data_re
        self.re_l, self.re_k = re_l, re_k
        n_cb_frame = g.tb_params["num_cb"] * cfg.n_slots
        n_win = 1 if cfg.interleaver_depth is None else int(np.ceil(g.n_symbols / cfg.interleaver_depth))
        qm = g.tb_params["qm"]
        cb_edges = np.concatenate([s * g.n_data_re_slot + self.codec.edges[:-1] // qm
                                   for s in range(cfg.n_slots)] + [[g.n_data_re]])
        self.cb_edges = cb_edges
        # Ninguna ventana mezcla slots de guarda con slots que cuentan.
        ncb = g.tb_params["num_cb"]
        self.win_breaks = sorted({ncb * cfg.lead_guard_slots, ncb * (cfg.n_slots - cfg.guard_slots)}
                                 - {0, n_cb_frame})
        self.order = build_order(re_l, re_k, cfg.mapping, cfg.interleaver_depth,
                                 seed=cfg.mapping_seed,
                                 n_freq_groups=max(1, int(round(n_cb_frame / n_win))),
                                 cb_edges=cb_edges, window_mode=cfg.interleaver_window,
                                 breaks=self.win_breaks)
        self.re_flat = torch.as_tensor(re_l * g.n_sc + re_k, device=cfg.device)
        self.dmrs = torch.as_tensor(g.dmrs_values(), device=cfg.device)
        if cfg.channel_model != "awgn":
            self.channel = TimeChannel(cfg, g)
            self.mod = OFDMModulator(torch.as_tensor(g.cp), device=cfg.device)
            self.demod = OFDMDemodulator(g.fft_size, self.channel.l_min,
                                         torch.as_tensor(g.cp), device=cfg.device)
        else:
            self.channel = None

    # ------------------------------------------------------------ transmisor
    def transmit(self, batch: int):
        g, S = self.grid, self.cfg.n_slots
        tbs = g.tb_params["tbs"]
        u = torch.randint(0, 2, (batch, S, tbs), device=self.cfg.device).float()
        c = self.codec.encode(u.reshape(batch * S, tbs))                # [B*S, G]
        sym = self.mapper(c).reshape(batch, S * g.n_data_re_slot)    # flujo TB0,TB1,...
        re_vals = map_symbols(sym, self.order)                       # orden de RE de datos
        x = self.dmrs.expand(batch, -1, -1).clone()
        x.reshape(batch, -1)[:, self.re_flat] = re_vals
        cb_true = self.codec.cb_info(u.reshape(batch * S, tbs)).reshape(batch, S, self.codec.num_cb, -1)
        return u, cb_true, x

    def run_frame(self, batch: int, taps: torch.Tensor | None = None) -> Frame:
        """Trama sin ruido. ``taps`` permite reutilizar la misma realización de
        canal entre mapeos (números aleatorios comunes: comparación pareada)."""
        g = self.grid
        u, cb_true, x = self.transmit(batch)
        if self.channel is None:   # AWGN: H = 1, sin ICI
            y = x[:, None].expand(-1, self.cfg.n_rx, -1, -1).clone()
            h = torch.ones_like(y)
            ici = torch.zeros(batch, self.cfg.n_rx, g.n_symbols, device=y.device)
            return Frame(u, cb_true, y, h, ici, x)
        xf = torch.zeros(batch, g.n_symbols, g.fft_size, dtype=x.dtype, device=x.device)
        xf[..., g.first_sc:g.first_sc + g.n_sc] = x
        xt = self.mod(xf)
        if taps is None:
            taps = self.channel.taps(batch)
        yt = self.channel.propagate(xt, taps)
        yf = self.demod(yt)[..., g.first_sc:g.first_sc + g.n_sc]   # [B, rx, S, n_sc]
        h = self.channel.mean_symbol_channel(taps).to(yf.dtype)
        resid = yf - h * x[:, None]
        occ = (x[:, None] != 0)
        ici = (resid.abs() ** 2 * occ).sum(-1) / occ.sum(-1).clamp(min=1)
        return Frame(u, cb_true, yf, h, ici.real.float(), x)

    # -------------------------------------------------------------- receptor
    def _make_cnn(self):
        """Estimador CNN con futuro g = cnn_g. Comprueba que todos los símbolos de
        los slots que cuentan para el BLER (sin slots de guarda) tengan la ventana
        completa dentro de la trama, es decir, que respeten la latencia nominal."""
        from pathlib import Path
        from .cnn import CNNEstimator
        path = Path(self.cfg.cnn_model)
        if not path.is_file():
            path = Path.home() / "cbi_data" / "models" / f"{self.cfg.cnn_model}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        est = CNNEstimator(self, path, pos=int(ck["L_img"]) - self.cfg.cnn_g)
        S0 = self.cfg.lead_guard_slots * 14
        S1 = (self.cfg.n_slots - self.cfg.guard_slots) * 14
        if not est.valid[S0:S1].all():
            raise ValueError("la ventana de la CNN se sale de la trama en slots que cuentan; "
                             "añade lead_guard_slots / guard_slots")
        return est

    def receive(self, fr: Frame, snr_db: float, h_est=None, ici_var=None, noise=None):
        """Devuelve errores por CB [B, S, C] (bool) para una SNR.

        ``noise``: ruido complejo de varianza unidad [B, n_rx, n_symbols, n_sc]
        (opcional, para usar el mismo ruido con varios mapeos)."""
        g, S = self.grid, self.cfg.n_slots
        B = fr.y.shape[0]
        no = 10 ** (-snr_db / 10)
        if noise is None:
            noise = torch.complex(torch.randn_like(fr.y.real), torch.randn_like(fr.y.real)) / np.sqrt(2)
        y = fr.y + noise * np.sqrt(no)
        if h_est is None:
            if self.cfg.csi == "perfect":
                h_est = fr.h
            elif self.cfg.csi == "ls":
                h_est = ls_estimate(y, self.dmrs, self.grid.dmrs_symbol_mask)
            elif self.cfg.csi in ("lmmse", "lmmse_robust"):
                if getattr(self, "_lmmse", None) is None:
                    from .lmmse import LMMSEEstimator
                    self._lmmse = LMMSEEstimator(
                        self, "genie" if self.cfg.csi == "lmmse" else "robust",
                        n_future=self.cfg.lmmse_future_dmrs)
                ici_m = float((fr.ici_var if ici_var is None else ici_var).mean())
                h_est = self._lmmse(y, no + ici_m)
            elif self.cfg.csi == "cnn":
                if getattr(self, "_cnn", None) is None:
                    self._cnn = self._make_cnn()
                h_est = self._cnn(y, snr_db=snr_db)
            else:
                raise ValueError(self.cfg.csi)
        h = h_est
        ici = fr.ici_var if ici_var is None else ici_var
        sig2 = (no + ici)[..., None]                                 # [B, rx, S, 1]
        yd = y.reshape(B, self.cfg.n_rx, -1)[..., self.re_flat]
        hd = h.reshape(B, self.cfg.n_rx, -1)[..., self.re_flat]
        sd = sig2.expand(-1, -1, -1, g.n_sc).reshape(B, self.cfg.n_rx, -1)[..., self.re_flat]
        # MRC (una capa): x^ = sum h* y / sum |h|^2, var = sum |h|^2 s2 / (sum |h|^2)^2
        p = (hd.abs() ** 2).sum(1)
        xh = (hd.conj() * yd).sum(1) / p
        nv = ((hd.abs() ** 2) * sd).sum(1) / p ** 2
        xs = demap_symbols(xh, self.order)                           # orden de flujo
        nvs = demap_symbols(nv, self.order)
        llr = self.demapper(xs, nvs.real.float())                    # [B, S*G]
        llr = llr.reshape(B * S, -1)
        cb_hat = self.codec.decode_cbs(llr).reshape(B, S, self.codec.num_cb, -1)
        return (cb_hat != fr.cb_true).any(-1)
