"""Latencia medida en la cadena (paso 2, segunda parte).

Para cada code block (CB) de la trama se calcula, a partir del mapeo real
(qué símbolo OFDM ocupa cada uno de sus símbolos modulados):

* ``t_ready``: instante en que los datos del CB están disponibles para
  transmitir. Con interleaving, todos los CB de una ventana tienen que estar
  listos al empezar la ventana: t_ready = primer símbolo de la ventana. Con
  frequency-first (sin interleaving), t_ready = primer símbolo del CB.
* ``t_dec``: instante (fin de símbolo) en que el CB es decodificable: tienen
  que haber llegado todos sus símbolos y, para cada uno, el futuro que necesita
  el estimador, g_sym = max(g, g_piloto(l)) (g de la CNN; g_piloto si la
  interpolación necesita el siguiente DMRS).

D_medida = t_dec - t_ready, en símbolos OFDM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .latency import pilot_wait
from .mapping import cb_group_windows
from .nr import N_SYMB_SLOT


def _window_of_re(link) -> np.ndarray:
    cfg = link.cfg
    if cfg.mapping == "freq_first":       # cada CB es su propia "ventana"
        win = np.empty(link.grid.n_data_re, np.int64)
        for r in range(len(link.cb_edges) - 1):
            win[link.cb_edges[r]:link.cb_edges[r + 1]] = r
        return win
    if cfg.interleaver_window == "cb_groups":
        return cb_group_windows(link.re_l, link.cb_edges, cfg.interleaver_depth,
                                getattr(link, "win_breaks", ()))[0]
    P = cfg.interleaver_depth or link.grid.n_symbols
    return link.re_l // P


def measured_latency(link, g: int, use_pilot_wait: bool = False) -> pd.DataFrame:
    """Latencia medida de cada CB de la trama (ver docstring del módulo)."""
    grid = link.grid
    dmrs = grid.dmrs_syms_slot
    win = _window_of_re(link)
    w_first = {w: int(link.re_l[win == w].min()) for w in np.unique(win)}
    w_last = {w: int(link.re_l[win == w].max()) for w in np.unique(win)}
    sym_of_stream = link.re_l[link.order]
    rows = []
    for i in range(len(link.cb_edges) - 1):
        a, b = link.cb_edges[i], link.cb_edges[i + 1]
        syms = np.unique(sym_of_stream[a:b])
        w = int(win[a])                    # ventana del CB (todos sus RE FF están en ella)
        t_ready = w_first[w]
        need = [l + 1 + max(g, pilot_wait(int(l % N_SYMB_SLOT), dmrs) if use_pilot_wait else 0)
                for l in syms]
        t_dec = int(max(need))
        rows.append(dict(cb_index=i, t_ready=t_ready, t_dec=t_dec, D=t_dec - t_ready,
                         span=int(syms.max() - syms.min() + 1),
                         P_eff=w_last[w] - w_first[w] + 1, last_sym=int(syms.max())))
    return pd.DataFrame(rows)
