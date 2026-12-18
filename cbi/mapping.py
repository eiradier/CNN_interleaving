"""Mapeo de los símbolos modulados sobre los RE de datos (módulo independiente).

El flujo de símbolos (TB0, TB1, ... concatenados, cada TB con sus CB en orden)
se coloca sobre la lista de RE de datos de la trama. Un mapeo es una
permutación ``order``: el símbolo i va al RE de datos ``order[i]``, donde los
RE de datos están numerados en orden canónico frequency-first (TS 38.211
§7.3.1.5: primero subportadora, luego símbolo).

Variantes:
  * ``freq_first``    : order = identidad (orden NR).
  * ``time_first``    : dentro de cada ventana de P símbolos OFDM, primero
                         símbolo y luego subportadora.
  * ``time_first_fi`` : como ``time_first`` pero recorriendo las subportadoras
                         con un intercalador fila-columna, para que cada CB
                         conserve diversidad en frecuencia.
  * ``random``        : permutación aleatoria (semilla fija) dentro de cada ventana.

Ventanas de profundidad P (``depth``), dos modos:
  * ``cb_groups`` (por defecto): grupos de CB consecutivos enteros cuya
    extensión con frequency-first cabe en P símbolos. Cada CB queda en una
    sola ventana: latencia P_eff + g con P_eff <= P (modelo de la sección 3).
  * ``symbols``: ventanas fijas de símbolos [w*P, (w+1)*P); un CB puede quedar
    repartido entre dos ventanas (latencia hasta ~2P + g).
Dentro de una ventana sólo se reordenan los RE que ya caían en ella con
frequency-first, así que ningún símbolo sale de su ventana. ``depth=None``
usa toda la trama como una sola ventana.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

VARIANTS = ("freq_first", "time_first", "time_first_fi", "random")


def _row_column_order(n: int, n_cols: int) -> np.ndarray:
    """Rango de cada índice 0..n-1 tras escribir por filas en n_cols columnas
    y leer por columnas. Devuelve la clave de ordenación de cada índice."""
    n_cols = max(1, min(n_cols, n))
    idx = np.arange(n)
    row, col = idx // n_cols, idx % n_cols
    return np.lexsort((row, col))  # índices en orden de lectura por columnas


def n_count_slots(depth: Optional[int]) -> int:
    """Slots que cuentan en la trama para que las ventanas de P símbolos los
    cubran exactamente: múltiplo de mcm(P, 14) / 14 y al menos 2 (P = 21 -> 3)."""
    if depth is None:
        return 2
    return max(2, int(np.lcm(int(depth), 14)) // 14)


def cb_group_windows(re_l: np.ndarray, cb_edges: np.ndarray, depth: Optional[int],
                     breaks=()):
    """Ventanas formadas por grupos de CB consecutivos (modo ``cb_groups``).

    Se añaden CB al grupo mientras la extensión en símbolos OFDM del grupo
    con frequency-first (incluidos los símbolos DMRS intermedios) sea <= P.
    ``breaks``: índices de CB que siempre empiezan ventana (frontera entre los
    slots de guarda y los que cuentan, para que ninguna ventana los mezcle).
    Devuelve (ventana de cada RE, nº de CB de cada ventana)."""
    n = len(re_l)
    win = np.empty(n, np.int64)
    n_cb = []
    breaks = set(int(x) for x in breaks)
    w, g0, count = 0, 0, 0
    for r in range(len(cb_edges) - 1):
        a, b = cb_edges[r], cb_edges[r + 1]
        if count and (r in breaks or (depth is not None
                                      and re_l[b - 1] - re_l[cb_edges[g0]] + 1 > depth)):
            n_cb.append(count)
            w, g0, count = w + 1, r, 0
        win[a:b] = w
        count += 1
    n_cb.append(count)
    return win, np.array(n_cb)


def build_order(re_l: np.ndarray, re_k: np.ndarray, variant: str,
                depth: Optional[int] = None, seed: int = 0,
                n_freq_groups: int = 1, cb_edges: Optional[np.ndarray] = None,
                window_mode: str = "cb_groups", breaks=()) -> np.ndarray:
    """Construye la permutación ``order`` (ver docstring del módulo).

    :param re_l, re_k: símbolo global y subportadora de cada RE de datos, en
        orden canónico frequency-first.
    :param variant: una de ``VARIANTS``.
    :param depth: profundidad P en símbolos OFDM (None: toda la trama).
    :param seed: semilla de ``random``.
    :param n_freq_groups: columnas del intercalador de subportadoras de
        ``time_first_fi`` en modo ``symbols`` (en modo ``cb_groups`` se usa el
        número de CB de cada ventana).
    :param cb_edges: índices del flujo donde empieza cada CB, más el final
        (necesario en modo ``cb_groups``).
    :param window_mode: ``cb_groups`` (ventanas = grupos de CB enteros cuya
        extensión FF es <= P; es lo que supone el modelo D = P + g) o
        ``symbols`` (ventanas fijas [wP, (w+1)P) de símbolos; un CB puede
        quedar repartido entre dos ventanas).
    """
    re_l = np.asarray(re_l)
    re_k = np.asarray(re_k)
    n = len(re_l)
    if variant not in VARIANTS:
        raise ValueError(f"Mapeo desconocido: {variant}")
    canon = np.lexsort((re_k, re_l))
    if not np.array_equal(canon, np.arange(n)):
        raise ValueError("re_l/re_k deben venir en orden frequency-first")
    if variant == "freq_first":
        return np.arange(n)

    if depth is not None and depth < 1:
        raise ValueError("depth >= 1")
    if window_mode == "cb_groups":
        if cb_edges is None:
            raise ValueError("cb_groups necesita cb_edges")
        win, n_cb_win = cb_group_windows(re_l, np.asarray(cb_edges), depth, breaks)
    elif window_mode == "symbols":
        win = np.zeros(n, np.int64) if depth is None else re_l // depth
        n_cb_win = None
    else:
        raise ValueError(window_mode)

    rng = np.random.default_rng(seed)
    order = np.empty(n, np.int64)
    for w in np.unique(win):
        idx = np.where(win == w)[0]          # RE de la ventana (ya en orden FF)
        l, k = re_l[idx], re_k[idx]
        if variant == "time_first":
            sub = np.lexsort((l, k))         # clave primaria k, secundaria l
        elif variant == "time_first_fi":
            ks = np.unique(k)
            ng = n_freq_groups if n_cb_win is None else int(n_cb_win[w])
            read = _row_column_order(len(ks), ng)
            rank = np.empty(len(ks), np.int64)
            rank[read] = np.arange(len(ks))
            k_rank = rank[np.searchsorted(ks, k)]
            sub = np.lexsort((l, k_rank))
        else:  # random
            sub = rng.permutation(len(idx))
        order[idx] = idx[sub]
    # ``order`` debe asignar el i-ésimo símbolo de la ventana al RE idx[sub[i]];
    # como los símbolos que caen en la ventana son los mismos que con FF
    # (posiciones idx), order[idx[i]] = idx[sub[i]] es una permutación válida.
    assert np.array_equal(np.sort(order), np.arange(n))
    return order


def map_symbols(symbols: np.ndarray | "torch.Tensor", order: np.ndarray):
    """Devuelve los símbolos en orden de RE de datos: out[..., order[i]] = symbols[..., i]."""
    import torch
    inv = np.argsort(order)
    if isinstance(symbols, torch.Tensor):
        return symbols[..., torch.as_tensor(inv, device=symbols.device)]
    return symbols[..., inv]


def demap_symbols(re_values, order: np.ndarray):
    """Inversa de ``map_symbols``: out[..., i] = re_values[..., order[i]]."""
    import torch
    if isinstance(re_values, torch.Tensor):
        return re_values[..., torch.as_tensor(order, device=re_values.device)]
    return re_values[..., order]


def symbol_positions(order: np.ndarray, re_l: np.ndarray) -> np.ndarray:
    """Símbolo OFDM global en el que cae cada símbolo modulado i."""
    return np.asarray(re_l)[order]
