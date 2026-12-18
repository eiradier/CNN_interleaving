"""Paso 7 (bloque 4): coste computacional de las CNN frente al LMMSE.

Para cada modelo: parámetros, MACs reales por ventana y por slot (la cadena
estima cada símbolo con su propia ventana, así que en régimen permanente hay
14 inferencias por slot), y tiempo medido de inferencia por slot en GPU
(lote de 14 ventanas) y en CPU con un hilo. Se suma el coste de pasar a/desde
el dominio DCT (K x M por símbolo).

LMMSE separable: MACs reales por slot del filtrado en frecuencia (K x K/2 por
DMRS, de los pilotos a todas las subportadoras) y en tiempo (K x n_taps por símbolo), más su tiempo medido aplicándolo a
tramas de 4 slots. El cálculo de los pesos (inversiones) se hace una vez por
SNR/Doppler: se da aparte (MACs analíticos y tiempo medido por recálculo),
igual que el coste de estimar R_f para el LMMSE ideal (64 tramas de 4 slots
de canal, como genie_stats; sin contar de dónde saldría ese canal).

Salida: results/step7_complexity.csv y .md
Uso: python experiments/step7_complexity.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbi.cnn import load_model  # noqa: E402
from cbi.config import load_config  # noqa: E402
from cbi.chain import Link  # noqa: E402
from cbi.lmmse import LMMSEEstimator  # noqa: E402

DATA = Path.home() / "cbi_data" / "models"
MODELS = {"SRCNN": "20MHz_dmrs3_L14", "ResNet": "20MHz_dmrs3_L14_resnet",
          "ResNet sin extras": "20MHz_dmrs3_L14_resnet_noextras", "U-Net": "20MHz_dmrs3_L14_unet"}
S_SLOT = 14


def conv_macs(model: torch.nn.Module, x: torch.Tensor) -> int:
    tot = 0

    def hook(m, inp, out):
        nonlocal tot
        k = int(np.prod(m.kernel_size))
        if isinstance(m, torch.nn.ConvTranspose2d):
            tot += inp[0].numel() * m.out_channels // m.groups * k
        else:
            tot += out.numel() * m.in_channels // m.groups * k

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot


def timeit(fn, n=50, warm=10, sync=None):
    for _ in range(warm):
        fn()
    if sync:
        sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        sync()
    return (time.perf_counter() - t0) / n


def main():
    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=51, mcs_index=13, channel_model="CDL-C",
                      speed_kmh=500, n_slots=4, dmrs_additional_position=3, channel_chunk=4,
                      device="cpu")
    lk = Link(cfg)
    K = lk.grid.n_sc
    n_dmrs_slot = int(lk.grid.dmrs_symbol_mask[:S_SLOT].sum())
    rows = []
    for name, f in MODELS.items():
        m, ck = load_model(DATA / f"{f}.pt", "cpu")
        L, M = int(ck["L_img"]), int(ck["M"])
        C = m_in = ck.get("in_ch", 2)
        x1 = torch.randn(1, C, L, M)
        macs = conv_macs(m, x1)
        dct = 2 * 2 * K * M * (n_dmrs_slot + S_SLOT)      # real: a DCT (DMRS) y vuelta (cada símbolo)
        params = sum(p.numel() for p in m.parameters())
        xs = torch.randn(S_SLOT, C, L, M)
        torch.set_num_threads(1)
        with torch.no_grad():
            t_cpu = timeit(lambda: m(xs), n=10, warm=3)
        t_gpu = np.nan
        if torch.cuda.is_available():
            mg, xg = m.to("cuda"), xs.to("cuda")
            with torch.no_grad():
                t_gpu = timeit(lambda: mg(xg), n=100, warm=20, sync=torch.cuda.synchronize)
        rows.append(dict(estimador=name, params=params, in_ch=m_in,
                         MMAC_ventana=macs / 1e6, MMAC_slot=(S_SLOT * macs + dct) / 1e6,
                         ms_slot_gpu=t_gpu * 1e3, ms_slot_cpu1=t_cpu * 1e3))
        print(rows[-1], flush=True)

    torch.set_num_threads(1)
    fr = lk.run_frame(1)
    y = fr.y
    s2 = 10 ** (-2.0) + float(fr.ici_var.mean())
    n_slots_frame = cfg.n_slots
    for stats, label in (("genie", "LMMSE ideal"), ("robust", "LMMSE robusto")):
        for nf in (1, 3):
            E = LMMSEEstimator(lk, stats, n_future=nf)
            E(y, s2)                                    # pesos a la caché
            t = timeit(lambda: E(y, s2), n=10, warm=2) / n_slots_frame
            taps = 2 + nf                               # n_past = 2 DMRS + n_future
            n_pil = len(E.pil)                          # filtro en frecuencia K x n_pil
            macs = 4 * (K * n_pil * n_dmrs_slot + K * taps * S_SLOT)
            # Pesos: resolver Rpp [n_pil x n_pil] con K columnas (LU n^3/3 + sustitución
            # n^2 K, complejo -> x4 reales) + un sistema pequeño (1 + taps) por símbolo.
            w_macs = 4 * (n_pil ** 3 / 3 + n_pil ** 2 * K) + 4 * S_SLOT * (1 + taps) ** 3
            def recompute():
                E._cache.clear()
                E._filters(s2)
            t_w = timeit(recompute, n=5, warm=1)
            stat_macs = np.nan
            if stats == "genie":
                # estimar R_f (K x K) con N vectores de canal: N K^2 MACs complejos
                stat_macs = 4 * 64 * cfg.n_rx * lk.grid.n_symbols * K ** 2
            rows.append(dict(estimador=f"{label} f={nf}", params=0, in_ch=0, MMAC_ventana=np.nan,
                             MMAC_slot=macs / 1e6, ms_slot_gpu=np.nan, ms_slot_cpu1=t * 1e3,
                             MMAC_pesos=w_macs / 1e6, ms_pesos_cpu1=t_w * 1e3,
                             MMAC_estadistica=stat_macs / 1e6))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "step7_complexity.csv", index=False)
    (ROOT / "results" / "step7_complexity.md").write_text(df.round(3).to_markdown(index=False))
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
