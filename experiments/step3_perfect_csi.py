"""Paso 3: diversidad pura con CSI perfecta.

BLER frente a SNR para los mapeos frequency-first, time-first, time-first con
intercalado en frecuencia y aleatorio, a varias velocidades y L_C. El
receptor usa el canal medio de cada símbolo (CSI perfecta) y trata la ICI
como ruido (potencia medida por símbolo y antena).

Resultados: results/step3_perfect_csi.csv (se añaden filas; los casos ya
simulados se saltan, así que el script se puede relanzar).

Uso:
    python experiments/step3_perfect_csi.py --speeds 500 --P 14 28
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cbi.config import load_config  # noqa: E402
from cbi.mapping import n_count_slots  # noqa: E402
from cbi.sim import simulate  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from _runs import append, is_done, load_done  # noqa: E402

MAPPINGS = ["freq_first", "time_first", "time_first_fi", "random"]

# (n_prb, mcs, rejilla de SNR en dB). L_C ~ 12, 6, 4 (20 MHz) y 4, 1,3 (100 MHz)
CASES = {
    "20MHz_QPSK": (51, 4, [x * 1.0 for x in range(-4, 11)]),
    "20MHz_16QAM": (51, 13, [x * 1.0 for x in range(4, 21)]),
    "20MHz_64QAM": (51, 20, [x * 1.0 for x in range(8, 27)]),
    "100MHz_QPSK": (273, 4, [x * 1.0 for x in range(-4, 11)]),
    "100MHz_16QAM": (273, 13, [x * 1.0 for x in range(4, 21)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "base.yaml"))
    ap.add_argument("--speeds", type=float, nargs="+", default=[120, 500, 1000])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--P", type=int, nargs="+", default=[14, 28])
    ap.add_argument("--channel", default="CDL-C")
    ap.add_argument("--delay_spread", type=float, default=100.0, help="ns")
    ap.add_argument("--n_rx", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_batches", type=int, default=80)
    ap.add_argument("--target_errors", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results" / "step3_perfect_csi.csv"),
                    help="CSV de salida (para trabajos en paralelo, uno por trabajo)")
    args = ap.parse_args()

    out = Path(args.out)
    canon = ROOT / "results" / "step3_perfect_csi.csv"
    done = load_done(canon, out)
    for speed in args.speeds:
        for case in args.cases:
            n_prb, mcs, snrs = CASES[case]
            for P in args.P:
                key = dict(case=case, speed_kmh=speed, P=P, channel=args.channel, n_rx=args.n_rx,
                           delay_spread_ns=args.delay_spread)
                if is_done(done, key):
                    print("ya simulado:", key)
                    continue
                cfg = load_config(args.config, n_prb=n_prb, mcs_index=mcs, speed_kmh=speed,
                                  interleaver_depth=P, n_slots=n_count_slots(P), channel_model=args.channel,
                                  delay_spread_s=args.delay_spread * 1e-9,
                                  n_rx=args.n_rx, csi="perfect", snr_db=snrs,
                                  batch_size=args.batch, max_batches=args.max_batches,
                                  target_cb_errors=args.target_errors,
                                  channel_chunk=4 if n_prb < 100 else 1)
                t0 = time.time()
                print(f"{case} v={speed:.0f} km/h P={P} ...", flush=True)
                df = simulate(cfg, MAPPINGS)
                df["case"] = case
                df["wall_s"] = time.time() - t0
                append(out, df)
                done = load_done(canon, out)


if __name__ == "__main__":
    main()
