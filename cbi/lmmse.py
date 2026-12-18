"""Estimador LMMSE separable (frecuencia y luego tiempo) en DMRS.

Mismo esquema que ``sionna.phy.ofdm.LMMSEChannelEstimator`` (orden "f-t",
error de la primera etapa supuesto diagonal), con una diferencia: el filtro
temporal sólo usa los DMRS anteriores al símbolo y los ``n_future`` DMRS
siguientes. Con ``n_future = 1`` la latencia es la misma que la del LS con
interpolación lineal (g_piloto); el de Sionna usa todos los pilotos de la
rejilla, también los futuros, lo que se saltaría la contabilidad de latencia.

Estadísticas de segundo orden (``stats``):
  * ``genie``: covarianza en frecuencia R_f y correlación temporal rho_t
    estimadas de realizaciones del propio canal (mismo modelo, velocidad y
    delay spread). Es la cota superior de un estimador clásico lineal.
  * ``robust``: diseño práctico sin conocer el perfil: PDP uniforme en
    [0, T_CP] y espectro Doppler de Jakes con el Doppler máximo fD (que se
    supone conocido; ``cfg.lmmse_doppler_scale`` permite introducir un error).

Modelo: h(l, k) con E[h(l,k) h(l',k')^*] = R_f[k,k'] * rho_t(l - l').
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.special
import torch

from .channel import doppler_hz


# ------------------------------------------------------------ estadísticas
def genie_stats(link, n_frames: int = 64, seed: int = 999):
    """R_f [K, K] y rho_t [S] (rho_t[0] = 1) a partir de realizaciones del canal.

    Usa un generador aparte (fork del RNG de torch y semilla propia para
    Sionna) para no alterar la secuencia aleatoria de la simulación."""
    import sionna.phy
    c = sionna.phy.config
    # Guardar los generadores de Sionna (no sólo la semilla: volver a fijar la
    # semilla reiniciaría la secuencia y se repetirían realizaciones de canal).
    saved = (c._seed, c._py_rng, c._np_rng, dict(c._torch_rngs))
    with torch.random.fork_rng():      # protege también el generador global de torch
        c.seed = seed
        K, S = link.grid.n_sc, link.grid.n_symbols
        Rf = torch.zeros(K, K, dtype=torch.complex128)
        corr = torch.zeros(S, dtype=torch.complex128)
        cnt = torch.zeros(S)
        done = 0
        while done < n_frames:
            b = min(8, n_frames - done)
            real = link.channel.taps(b)
            h = link.channel.mean_symbol_channel(real).to(torch.complex128)  # [B, rx, S, K]
            x = h.reshape(-1, K)
            Rf += x.T @ x.conj()            # sum h_k h_k'^*
            for d in range(S):
                corr[d] += (h[..., d:, :] * h[..., :S - d, :].conj()).sum()
                cnt[d] += h[..., d:, :].numel()
            done += b
        c._seed, c._py_rng, c._np_rng, c._torch_rngs = saved
    Rf = Rf / (n_frames * link.cfg.n_rx * S)
    rho = (corr / cnt) / (corr[0] / cnt[0])
    return Rf.to(torch.complex64), rho.to(torch.complex64)


def robust_stats(link):
    g, cfg = link.grid, link.cfg
    K = g.n_sc
    df = cfg.subcarrier_spacing_hz
    t_cp = float(g.cp[1]) / g.sample_rate
    dk = torch.arange(K)[:, None] - torch.arange(K)[None, :]
    x = 2 * np.pi * dk.double() * df * t_cp
    Rf = torch.where(dk == 0, torch.ones_like(x, dtype=torch.complex128),
                     (1 - torch.exp(-1j * x)) / (1j * torch.where(dk == 0, 1.0, x)))
    fd = doppler_hz(cfg.speed_kmh, cfg.carrier_frequency_hz) if cfg.time_varying else 0.0
    fd *= cfg.lmmse_doppler_scale          # error en el Doppler supuesto (1 = exacto)
    t_sym = (g.fft_size + float(g.cp.mean())) / g.sample_rate
    rho = scipy.special.j0(2 * np.pi * fd * t_sym * np.arange(g.n_symbols))
    return Rf.to(torch.complex64), torch.as_tensor(rho, dtype=torch.complex64)


# ---------------------------------------------------------------- filtro
class LMMSEEstimator:
    def __init__(self, link, stats: str = "genie", n_future: int = 1, n_past: int = 2,
                 loading: float = 1e-3):
        self.link = link
        g = link.grid
        self.Rf, self.rho = genie_stats(link) if stats == "genie" else robust_stats(link)
        self.power = float(self.Rf.diagonal().real.mean())
        self.d_syms = np.where(g.dmrs_symbol_mask)[0]
        self.pil = np.arange(0, g.n_sc, 2)                   # tipo 1, puerto 1000
        self.n_future, self.n_past = n_future, n_past
        # Carga diagonal mínima (relativa a la potencia) en el filtro temporal:
        # cubre el error de estimar rho_t y la no separabilidad del canal.
        # Con n_past = 4 y sin ella, el filtro quedaba mal condicionado (pesos ~30).
        self.loading = loading
        # DMRS usados para cada símbolo: n_past anteriores (incluido él
        # mismo si es DMRS) y los n_future siguientes.
        self.sets = []
        for l in range(g.n_symbols):
            past = self.d_syms[self.d_syms <= l][-n_past:]
            fut = self.d_syms[self.d_syms > l][:n_future]
            self.sets.append(np.concatenate([past, fut]).astype(int))
        self._cache = {}

    CACHE_MAX = 64          # filtros guardados como máximo (a 100 MHz, ~43 MB cada uno)
    SIG2_STEP_DB = 0.05     # resolución de la varianza de diseño del filtro

    def _filters(self, sig2: float):
        # sig2 incluye la ICI medida en cada lote, que cambia de un lote a otro.
        # Sin cuantizar, cada lote creaba un filtro nuevo y la caché crecía sin
        # límite (a 100 MHz, ~0,6 GB/min por trabajo: cortes por falta de memoria).
        # Se diseña con sig2 redondeada a 0,05 dB (desajuste despreciable).
        q = round(10 * np.log10(float(sig2)) / self.SIG2_STEP_DB)
        sig2 = 10 ** (q * self.SIG2_STEP_DB / 10)
        key = q
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) >= self.CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))       # descarta el más antiguo
        Rf = self.Rf.to(torch.complex128)
        p = torch.as_tensor(self.pil)
        sp2 = sig2 / 2.0                                       # |X_dmrs|^2 = 2
        Rpp = Rf[p][:, p] + sp2 * torch.eye(len(p), dtype=Rf.dtype)
        A = torch.linalg.solve(Rpp, Rf[p, :]).T.conj()        # [K, P] = R_kp Rpp^-1
        # Rpp hermítica: A = R_kp Rpp^-1 = (Rpp^-1 R_pk)^H
        err_f = float((Rf.diagonal() - (A * Rf[:, p].conj()).sum(1)).real.mean())
        rho = self.rho.to(torch.complex128)
        pos = {d: i for i, d in enumerate(self.d_syms)}
        W = torch.zeros(self.link.grid.n_symbols, len(self.d_syms), dtype=torch.complex128)
        for l, S in enumerate(self.sets):
            # Covarianza conjunta de [h_l, h_S]. La correlación temporal estimada
            # de realizaciones (stats="genie") no es necesariamente semidefinida
            # positiva; a baja velocidad (rho ~ 1) aparecen valores propios
            # negativos y el filtro se vuelve inestable (pesos ~60 a ciertas SNR).
            # Se proyecta sobre la matriz semidefinida positiva más cercana.
            idx = np.concatenate([[l], S])
            dl = idx[:, None] - idx[None, :]
            C = self.power * torch.where(torch.as_tensor(dl) >= 0, rho[np.abs(dl)],
                                         rho[np.abs(dl)].conj())
            C = 0.5 * (C + C.conj().T)
            ev, V = torch.linalg.eigh(C)
            C = (V * ev.clamp(min=0).to(C.dtype)) @ V.conj().T
            r_ld = C[0, 1:]
            Rdd = C[1:, 1:] + max(err_f, self.loading * self.power) * torch.eye(len(S), dtype=C.dtype)
            w = torch.linalg.solve(Rdd.T, r_ld)                # r_ld Rdd^-1 (Rdd hermítica)
            for j, d in enumerate(S):
                W[l, pos[d]] = w[j]
        out = (A.to(torch.complex64), W.to(torch.complex64), err_f)
        self._cache[key] = out
        return out

    def __call__(self, y: torch.Tensor, sig2: float) -> torch.Tensor:
        """y [B, rx, S, K] -> H_est [B, rx, S, K]; sig2: ruido + ICI por RE."""
        A, W, _ = self._filters(sig2)
        x_p = self.link.dmrs[self.d_syms][:, 0::2]
        hp = y[..., self.d_syms, 0::2] / x_p                   # LS en pilotos [B,rx,nD,P]
        hf = hp @ A.T                                          # frecuencia [B,rx,nD,K]
        return torch.einsum("ld,brdk->brlk", W, hf)            # tiempo [B,rx,S,K]
