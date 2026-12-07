"""Modelo de latencia (paso 2). Todas las magnitudes en símbolos OFDM.

Variables (sección 3 de la especificación):
  L_C    duración de un code block (símbolos)
  L_img  ancho de la ventana de entrada de la CNN
  R, h   campo receptivo temporal y futuro máximo, h = (R-1)/2
  pos    posición (1..L_img) del símbolo estimado dentro de la ventana
  P      profundidad del interleaver, P >= L_C
  g      futuro realmente esperado: g = min(h, L_img - pos)
  D      latencia, D = P + g

Referencia deslizante sin interleaving: D0 = L_C + h. El interleaving no
empeora la referencia si P + g <= L_C + h.

Decisión propia (la especificación lo deja abierto, punto 5): si el futuro de
la CNN no llega al siguiente DMRS que hace falta para interpolar
(g_cnn < g_piloto), el receptor tiene que esperar a ese piloto, así que
g_efectivo = max(g_cnn, g_piloto). Con ``g_piloto = 0`` (por defecto) se
recupera exactamente el modelo de la especificación.

Modo por bloques con imágenes alineadas: imagen L_I, codeword L_C,
p = mcm(L_I, L_C), n = p / L_C, espera_j = ceil(j L_C / L_I) L_I - j L_C.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, lcm
from typing import Iterable, Optional, Sequence


def receptive_field(kernels: Sequence[int], dilations: Optional[Sequence[int]] = None) -> int:
    """Campo receptivo temporal de una pila de convoluciones (stride 1)."""
    dil = dilations or [1] * len(kernels)
    return 1 + sum((k - 1) * d for k, d in zip(kernels, dil))


def future_horizon(R: int) -> int:
    if R % 2 != 1:
        raise ValueError("R debe ser impar (kernels centrados)")
    return (R - 1) // 2


def pilot_wait(symbol: int, dmrs_symbols: Iterable[int], slot_len: int = 14) -> int:
    """g_piloto: símbolos que hay que esperar desde ``symbol`` (índice en el slot,
    0..13) hasta el siguiente DMRS usado para interpolar, buscando también en el
    slot siguiente. Un símbolo DMRS no espera (0). Si el símbolo está después
    del último DMRS del slot, el siguiente piloto es el primero del slot
    siguiente (interpolación entre slots)."""
    d = sorted(dmrs_symbols)
    nxt = [x for x in d if x >= symbol]
    nxt_sym = nxt[0] if nxt else d[0] + slot_len
    return nxt_sym - symbol


def max_pilot_wait(dmrs_symbols: Iterable[int], slot_len: int = 14) -> int:
    return max(pilot_wait(s, dmrs_symbols, slot_len) for s in range(slot_len))


@dataclass(frozen=True)
class SlidingResult:
    g: int
    D: int
    D0: int
    wait: int          # latencia extra respecto a la referencia, D - D0 (puede ser < 0)
    no_cost: bool      # P + g <= L_C + h
    P_max_no_cost: int


def sliding(L_C: int, L_img: int, pos: int, P: int, h: int, g_pilot: int = 0) -> SlidingResult:
    """Modo deslizante. ``pos`` va de 1 a L_img (pos = L_img es el último símbolo)."""
    if not 1 <= pos <= L_img:
        raise ValueError("pos debe estar en 1..L_img")
    if P < L_C:
        raise ValueError("P >= L_C")
    g = max(min(h, L_img - pos), g_pilot)
    D0 = L_C + h
    D = P + g
    return SlidingResult(g=g, D=D, D0=D0, wait=D - D0, no_cost=D <= D0, P_max_no_cost=D0 - g)


@dataclass(frozen=True)
class BlockResult:
    period: int
    n_codewords: int
    waits: tuple
    max_wait: int
    mean_wait: float


def block_mode(L_img: int, L_C: int) -> BlockResult:
    """Modo por bloques con imágenes alineadas (esperas extra del codeword j=1..n)."""
    p = lcm(L_img, L_C)
    n = p // L_C
    waits = tuple(ceil(j * L_C / L_img) * L_img - j * L_C for j in range(1, n + 1))
    return BlockResult(period=p, n_codewords=n, waits=waits, max_wait=max(waits),
                       mean_wait=sum(waits) / n)


def latency_model(L_C: int, L_img: int, pos: int, P: int, h: int,
                  dmrs_symbols: Optional[Iterable[int]] = None, symbol: Optional[int] = None,
                  mode: str = "sliding"):
    """Interfaz única del paso 2: devuelve g, D, espera y si cumple P+g <= L_C+h.

    En modo ``sliding`` se tiene en cuenta g_piloto si se dan ``dmrs_symbols``
    y ``symbol`` (posición en el slot del último símbolo del CB).
    En modo ``block`` se devuelven además las esperas por codeword.
    """
    gp = pilot_wait(symbol, dmrs_symbols) if (dmrs_symbols is not None and symbol is not None) else 0
    s = sliding(L_C, L_img, pos, P, h, gp)
    out = dict(g=s.g, g_pilot=gp, D=s.D, D0=s.D0, wait=s.wait, no_cost=s.no_cost,
               P_max_no_cost=s.P_max_no_cost)
    if mode == "block":
        b = block_mode(L_img, L_C)
        out.update(block_max_wait=b.max_wait, block_mean_wait=b.mean_wait, block_waits=b.waits)
    elif mode != "sliding":
        raise ValueError(mode)
    return out
