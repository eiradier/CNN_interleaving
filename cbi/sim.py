"""Monte Carlo de BLER con comparación pareada de mapeos.

Todos los mapeos de una misma configuración ven las mismas realizaciones de
canal y el mismo ruido (números aleatorios comunes): las diferencias entre
mapeos tienen mucha menos varianza que con simulaciones independientes.
"""
from __future__ import annotations

import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .chain import Link, set_seeds
from .config import SimConfig


def simulate(cfg: SimConfig, mappings: Iterable[str], min_batches: int = 3,
             low_bler_stop: float = 0.02, low_bler_min_cb: int = 600,
             verbose: bool = True) -> pd.DataFrame:
    """BLER de CB por mapeo y SNR.

    Criterios de parada por SNR: (a) todos los mapeos llegan a
    ``target_cb_errors``; (b) ningún error tras ``min_batches`` (y entonces
    tampoco se simulan SNR mayores); (c) todos los mapeos tienen BLER <
    ``low_bler_stop`` con al menos ``low_bler_min_cb`` CB (la zona por debajo
    del 2 % no interesa para la SNR al 10 %); (d) ``max_batches``.
    """
    set_seeds(cfg.seed)
    mappings = list(mappings)
    links = {m: Link(cfg.replace(mapping=m)) for m in mappings}
    ref = links[mappings[0]]
    snrs = list(cfg.snr_db)
    stats = {(m, s): dict(cb_err=0, n_cb=0, tb_err=0, n_tb=0) for m in mappings for s in snrs}
    active = {s: True for s in snrs}
    t0 = time.time()
    nb = 0
    for nb in range(1, cfg.max_batches + 1):
        taps = ref.channel.taps(cfg.batch_size) if ref.channel is not None else None
        frames = {m: links[m].run_frame(cfg.batch_size, taps) for m in mappings}
        y0 = frames[mappings[0]].y
        for s in snrs:
            if not active[s]:
                continue
            noise = torch.complex(torch.randn_like(y0.real), torch.randn_like(y0.real)) / np.sqrt(2)
            for m in mappings:
                e = links[m].receive(frames[m], s, noise=noise)
                if cfg.guard_slots or cfg.lead_guard_slots:
                    e = e[:, cfg.lead_guard_slots:cfg.n_slots - cfg.guard_slots]
                st = stats[(m, s)]
                st["cb_err"] += int(e.sum()); st["n_cb"] += e.numel()
                tb = e.any(-1)
                st["tb_err"] += int(tb.sum()); st["n_tb"] += tb.numel()
            errs = [stats[(m, s)]["cb_err"] for m in mappings]
            ncb = stats[(mappings[0], s)]["n_cb"]
            low = ncb >= low_bler_min_cb and max(errs) < low_bler_stop * ncb
            if low:
                active[s] = False
            if min(errs) >= cfg.target_cb_errors or (nb >= min_batches and max(errs) == 0):
                active[s] = False
                # SNR mayores: si a esta SNR ya no hay errores, tampoco los habrá
                if max(errs) == 0:
                    for s2 in snrs:
                        if s2 > s:
                            active[s2] = False
        if not any(active.values()):
            break
    if verbose:
        print(f"  {nb} lotes, {time.time() - t0:.0f} s")
    rows = []
    for (m, s), st in stats.items():
        if st["n_cb"] == 0:
            continue
        rows.append(dict(mapping=m, snr_db=s, **st,
                         cb_bler=st["cb_err"] / st["n_cb"], tb_bler=st["tb_err"] / st["n_tb"]))
    df = pd.DataFrame(rows)
    p = ref.grid.tb_params
    meta = dict(channel=cfg.channel_model, speed_kmh=cfg.speed_kmh, n_prb=cfg.n_prb,
                mcs=cfg.mcs_index, qm=p["qm"], tbs=p["tbs"], num_cb=p["num_cb"],
                L_C=ref.grid.cb_span_symbols(), P=cfg.interleaver_depth or ref.grid.n_symbols,
                n_slots=cfg.n_slots, guard_slots=cfg.guard_slots, dmrs=cfg.dmrs_additional_position, n_rx=cfg.n_rx,
                csi=cfg.csi, future_dmrs=cfg.lmmse_future_dmrs,
                lead_guard_slots=cfg.lead_guard_slots, cnn_model=cfg.cnn_model, cnn_g=cfg.cnn_g,
                delay_spread_ns=round(cfg.delay_spread_s * 1e9, 3), doppler_scale=cfg.lmmse_doppler_scale)
    for k, v in meta.items():
        df[k] = v
    return df


def snr_at_bler(snr: np.ndarray, bler: np.ndarray, target: float = 0.1) -> float:
    """SNR para BLER = target, interpolando log10(BLER) linealmente en SNR.
    NaN si la curva no cruza el objetivo dentro del rango simulado."""
    order = np.argsort(snr)
    snr, bler = np.asarray(snr)[order], np.asarray(bler)[order]
    for i in range(len(snr) - 1):
        b0, b1 = bler[i], bler[i + 1]
        if b0 >= target > b1:
            if b1 == 0:
                return float(snr[i + 1])  # cota superior: no hay punto con errores
            x0, x1 = np.log10(b0), np.log10(b1)
            return float(snr[i] + (np.log10(target) - x0) * (snr[i + 1] - snr[i]) / (x1 - x0))
    return float("nan")
