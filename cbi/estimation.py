"""Estimador clásico de referencia (paso 5): LS en DMRS + interpolación lineal.

* LS en los RE DMRS (tipo 1, puerto 1000: subportadoras pares):
  H_ls = Y / X_dmrs.
* Frecuencia: interpolación lineal a las subportadoras impares (media de las
  vecinas; la última se copia de la anterior).
* Tiempo: interpolación lineal entre el DMRS anterior y el siguiente,
  también entre slots (el siguiente DMRS puede estar en el slot siguiente:
  eso es lo que obliga a esperar g_piloto). Antes del primer DMRS de la
  trama o después del último se mantiene el valor (orden cero); en los
  experimentos se añade un slot de guarda al final que no cuenta en el BLER.
"""
from __future__ import annotations

import numpy as np
import torch


def time_interp_weights(dmrs_symbol_mask: np.ndarray):
    """Para cada símbolo l: (índice DMRS anterior, siguiente, peso del siguiente)."""
    d = np.where(dmrs_symbol_mask)[0]
    n = len(dmrs_symbol_mask)
    prev = np.empty(n, np.int64)
    nxt = np.empty(n, np.int64)
    w = np.zeros(n)
    for l in range(n):
        before = d[d <= l]
        after = d[d >= l]
        p = before[-1] if len(before) else after[0]
        q = after[0] if len(after) else before[-1]
        prev[l], nxt[l] = p, q
        w[l] = 0.0 if q == p else (l - p) / (q - p)
    return prev, nxt, w


def ls_estimate(y: torch.Tensor, dmrs_grid: torch.Tensor, dmrs_symbol_mask: np.ndarray):
    """y [B, rx, S, K], dmrs_grid [S, K] (0 fuera de la DMRS) -> H_est [B, rx, S, K]."""
    d_syms = np.where(dmrs_symbol_mask)[0]
    K = y.shape[-1]
    x_p = dmrs_grid[d_syms][:, 0::2]                          # [nD, K/2]
    h_p = y[..., d_syms, 0::2] / x_p                          # LS en los pilotos
    h_f = torch.empty(*h_p.shape[:-1], K, dtype=y.dtype, device=y.device)
    h_f[..., 0::2] = h_p
    h_f[..., 1:-1:2] = 0.5 * (h_p[..., :-1] + h_p[..., 1:])
    if K % 2 == 0:
        h_f[..., -1] = h_p[..., -1]
    prev, nxt, w = time_interp_weights(dmrs_symbol_mask)
    pos = {s: i for i, s in enumerate(d_syms)}
    ip = torch.as_tensor([pos[s] for s in prev], device=y.device)
    iq = torch.as_tensor([pos[s] for s in nxt], device=y.device)
    wt = torch.as_tensor(w, dtype=y.real.dtype, device=y.device)[:, None]
    return h_f[..., ip, :] * (1 - wt) + h_f[..., iq, :] * wt
