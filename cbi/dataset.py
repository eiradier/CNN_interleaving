"""Dataset para la CNN de estimación de canal (paso 6).

Entrada (supuesto documentado, decisión del usuario): LS en los símbolos DMRS
con interpolación lineal solo en frecuencia; los símbolos sin DMRS llevan el
último DMRS anterior (retención de orden cero: no usa información futura, así
que el futuro que ve la CNN es exactamente el de su ventana). Los símbolos
anteriores al primer DMRS de la trama van a cero y no se usan para entrenar.

Etiqueta: canal medio de cada símbolo (término diagonal de la matriz de ICI),
el mismo que usa la CSI perfecta de la cadena.

Representación en "retardo": DCT-II ortonormal sobre las subportadoras
ocupadas, truncada a ``M`` coeficientes. Desviación de la especificación
(que decía IFFT, dominio del retardo): con la IFFT, la fuga de la sinc por
los bordes de la banda deja un suelo de truncado de ~-23 dB en CDL-C incluso
con 112 taps; con la DCT (extensión en espejo, sin salto en los bordes) el
suelo con 64 coeficientes es de ~-48 dB. El índice DCT n corresponde a un
retardo n / (2 K df), así que sigue siendo una representación en retardo.
La CNN trabaja con imágenes [2, símbolos, M] (real e imaginaria).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.fft
import torch


def ls_freq(y: torch.Tensor, dmrs_grid: torch.Tensor, dmrs_symbol_mask: np.ndarray) -> torch.Tensor:
    """LS en los símbolos DMRS con interpolación lineal en frecuencia.
    y [B, rx, S, K] -> [B, rx, nD, K]."""
    d = np.where(dmrs_symbol_mask)[0]
    K = y.shape[-1]
    hp = y[..., d, 0::2] / dmrs_grid[d][:, 0::2]
    h = torch.empty(*hp.shape[:-1], K, dtype=y.dtype, device=y.device)
    h[..., 0::2] = hp
    h[..., 1:-1:2] = 0.5 * (hp[..., :-1] + hp[..., 1:])
    if K % 2 == 0:
        h[..., -1] = hp[..., -1]
    return h


def hold_index(dmrs_symbol_mask: np.ndarray) -> np.ndarray:
    """Para cada símbolo, índice (entre los DMRS) del último DMRS <= símbolo; -1 si no hay."""
    d = np.where(dmrs_symbol_mask)[0]
    src = np.full(len(dmrs_symbol_mask), -1)
    for i, s in enumerate(d):
        src[s:] = i
    return src


def hold_fill(h_dmrs: torch.Tensor, dmrs_symbol_mask: np.ndarray):
    """Coloca el LS de cada DMRS en su símbolo y rellena los siguientes con él
    hasta el próximo DMRS. [..., nD, X] -> ([..., S, X], primer símbolo válido)."""
    src = hold_index(dmrs_symbol_mask)
    ok = src >= 0
    out = torch.zeros(*h_dmrs.shape[:-2], len(src), h_dmrs.shape[-1], dtype=h_dmrs.dtype,
                      device=h_dmrs.device)
    out[..., np.where(ok)[0], :] = h_dmrs[..., src[ok], :]
    return out, int(np.where(ok)[0][0])


@lru_cache(maxsize=None)
def _dct_basis_np(K: int, M: int) -> np.ndarray:
    return scipy.fft.dct(np.eye(K), type=2, norm="ortho", axis=0)[:M].T.copy()   # [K, M]


def dct_basis(K: int, M: int, device=None) -> torch.Tensor:
    """Base DCT-II ortonormal [K, M]: coeficientes c = H @ B; H ~ c @ B.T."""
    return torch.as_tensor(_dct_basis_np(K, M), dtype=torch.float32, device=device)


def to_dct(H: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    Bc = B.to(H.dtype)
    return H @ Bc


def from_dct(c: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    Bc = B.to(c.dtype)
    return c @ Bc.T


def to_image(h: torch.Tensor) -> torch.Tensor:
    """[..., S, M] complejo -> [..., 2, S, M] real."""
    return torch.stack([h.real, h.imag], dim=-3)


def from_image(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[..., 0, :, :], x[..., 1, :, :])
