"""Paso 5: estimadores clásicos de referencia (LS + interpolación lineal y LMMSE).

Para cada patrón DMRS (front-loaded, pos1, pos3) mide:
  * g_piloto: espera hasta el siguiente DMRS por símbolo (máx. y media), y la
    latencia medida de los CB con LS (g = g_piloto) por mapeo y P
    -> results/step5_gpilot.csv
  * BLER con LS frente a SNR, por mapeo -> results/step5_ls.csv

La trama tiene un slot de guarda al final (no cuenta en el BLER) para que
el último slot útil tenga el DMRS siguiente con el que interpolar.

Uso:
    python experiments/step5_ls.py --speeds 500 --cases 20MHz_16QAM
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cbi.chain import Link  # noqa: E402
from cbi.config import load_config  # noqa: E402
from cbi.mapping import n_count_slots  # noqa: E402
from cbi.latency import pilot_wait  # noqa: E402
from cbi.latency_measure import measured_latency  # noqa: E402
from cbi.nr import dmrs_symbols  # noqa: E402
from cbi.sim import simulate  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from step3_perfect_csi import CASES, MAPPINGS  # noqa: E402
from _runs import append, is_done, load_done  # noqa: E402

DMRS = {0: "front-loaded {2}", 1: "pos1 {2,11}", 3: "pos3 {2,5,8,11}"}


def gpilot_table(cases, Ps):
    rows = []
    for add in DMRS:
        d = dmrs_symbols(add)
        waits = [pilot_wait(s, d) for s in range(14) if s not in d]
        for case in cases:
            n_prb, mcs, _ = CASES[case]
            for P in Ps:
                for m in MAPPINGS:
                    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=mcs,
                                      dmrs_additional_position=add, mapping=m,
                                      interleaver_depth=P, n_slots=n_count_slots(P) + 1, channel_model="awgn")
                    lk = Link(cfg)
                    lat = measured_latency(lk, g=0, use_pilot_wait=True)
                    lat = lat[lat.t_ready < 28]          # sin el slot de guarda
                    rows.append(dict(dmrs=DMRS[add], case=case, P=P, mapping=m,
                                     gpilot_max=max(waits), gpilot_mean=float(np.mean(waits)),
                                     D_mean=lat.D.mean(), D_max=lat.D.max()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", type=float, nargs="+", default=[500])
    ap.add_argument("--cases", nargs="+", default=["20MHz_16QAM", "100MHz_16QAM"])
    ap.add_argument("--P", type=int, nargs="+", default=[14, 28])
    ap.add_argument("--dmrs", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--channel", default="CDL-C")
    ap.add_argument("--delay_spread", type=float, default=100.0, help="ns")
    ap.add_argument("--doppler_scale", type=float, nargs="+", default=[1.0],
                    help="LMMSE robusto: Doppler supuesto / Doppler real (error de Doppler)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_batches", type=int, default=80)
    ap.add_argument("--target_errors", type=int, default=100)
    ap.add_argument("--csi", nargs="+", default=["ls"],
                    help="ls | lmmse (estadísticas ideales) | lmmse_robust")
    ap.add_argument("--future", type=int, nargs="+", default=[1],
                    help="DMRS futuros del LMMSE (1 = misma latencia que LS); no aplica a ls")
    ap.add_argument("--out", default=str(ROOT / "results" / "step5_ls.csv"),
                    help="CSV de salida (para trabajos en paralelo, uno por trabajo)")
    ap.add_argument("--skip_bler", action="store_true")
    args = ap.parse_args()

    if args.skip_bler:
        gp = gpilot_table(list(CASES), sorted(set(args.P) | {14, 28}))   # siempre completa
        gp.to_csv(ROOT / "results" / "step5_gpilot.csv", index=False)
        print(gp.groupby(["dmrs", "P", "mapping"])[["gpilot_max", "D_mean", "D_max"]].max())
        return

    out = Path(args.out)
    canon = ROOT / "results" / "step5_ls.csv"
    done = load_done(canon, out)
    combos = []
    for csi in args.csi:
        for fut in (args.future if csi.startswith("lmmse") else [1]):
            for ds in (args.doppler_scale if csi == "lmmse_robust" else [1.0]):
                for add in args.dmrs:
                    for P in args.P:
                        combos.append((csi, fut, ds, add, P))
    for speed in args.speeds:
        for case in args.cases:
            n_prb, mcs, snrs = CASES[case]
            for csi, fut, dsc, add, P in combos:
                key = dict(case=case, speed_kmh=speed, P=P, dmrs=add, channel=args.channel,
                           csi=csi, future_dmrs=fut, delay_spread_ns=args.delay_spread,
                           doppler_scale=dsc)
                if is_done(done, key):
                    print("ya simulado:", key)
                    continue
                cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=mcs,
                                  speed_kmh=speed, interleaver_depth=P, n_slots=n_count_slots(P) + 1,
                                  guard_slots=1, channel_model=args.channel, csi=csi,
                                  delay_spread_s=args.delay_spread * 1e-9,
                                  lmmse_future_dmrs=fut, lmmse_doppler_scale=dsc,
                                  dmrs_additional_position=add, snr_db=snrs,
                                  batch_size=args.batch, max_batches=args.max_batches,
                                  target_cb_errors=args.target_errors,
                                  channel_chunk=4 if n_prb < 100 else 1)
                t0 = time.time()
                print(f"{case} v={speed:.0f} DMRS={DMRS[add]} P={P} csi={csi} fut={fut} doppler x{dsc} ...",
                      flush=True)
                df = simulate(cfg, MAPPINGS)
                df["case"] = case
                df["wall_s"] = time.time() - t0
                append(out, df)
                done = load_done(canon, out)

if __name__ == "__main__":
    main()
