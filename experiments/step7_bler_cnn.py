"""Paso 7: BLER con la CNN como estimador de canal, por mapeo, P y futuro g.

Tramas de 4 slots: el primero da el pasado que necesita la ventana de la CNN
y el último el futuro; solo cuentan los dos centrales (la cadena comprueba que
en ellos todas las ventanas están completas, es decir, que se respeta g).
Mismo canal (CDL-C, 100 ns), MCS y rejillas de SNR que los pasos 3 y 5.

Salida: un CSV por trabajo (--out); merge_results.py los une en
results/step7_bler_cnn.csv.

Uso: python experiments/step7_bler_cnn.py --model 20MHz_dmrs3_L14_resnet \
        --speeds 500 --cases 20MHz_16QAM --P 14 28 --g 2 4 6
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from cbi.config import load_config  # noqa: E402
from cbi.mapping import n_count_slots  # noqa: E402
from cbi.sim import simulate  # noqa: E402
from step3_perfect_csi import CASES, MAPPINGS  # noqa: E402
from _runs import append, is_done, load_done  # noqa: E402


def lead_slots(g: int, L: int = 14, first_dmrs: int = 2) -> int:
    """Slots de guarda iniciales para que la ventana (L - 1 - g símbolos de pasado)
    del primer símbolo que cuenta empiece en o después del primer DMRS de la trama.
    Con L = 14: 1 slot si g >= 1, 2 slots si g = 0."""
    return max(1, -(-(first_dmrs + L - 1 - g) // 14))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[350, 500])
    ap.add_argument("--cases", nargs="+", default=["20MHz_16QAM"])
    ap.add_argument("--P", type=int, nargs="+", default=[14, 28])
    ap.add_argument("--g", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--channel", default="CDL-C")
    ap.add_argument("--delay_spread", type=float, default=100.0, help="ns")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_batches", type=int, default=80)
    ap.add_argument("--target_errors", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results" / "step7_bler_cnn.csv"))
    args = ap.parse_args()

    dmrs = 3 if "dmrs3" in args.model else (1 if "dmrs1" in args.model else 0)
    out = Path(args.out)
    canon = ROOT / "results" / "step7_bler_cnn.csv"
    done = load_done(canon, out)
    for speed in args.speeds:
        for case in args.cases:
            n_prb, mcs, snrs = CASES[case]
            for g in args.g:
                for P in args.P:
                    key = dict(case=case, speed_kmh=speed, P=P, dmrs=dmrs, cnn_model=args.model, cnn_g=g,
                               channel=args.channel, delay_spread_ns=args.delay_spread)
                    if is_done(done, key):
                        print("ya simulado:", key)
                        continue
                    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=mcs,
                                      speed_kmh=speed, interleaver_depth=P,
                                      n_slots=n_count_slots(P) + 1 + lead_slots(g),
                                      lead_guard_slots=lead_slots(g), guard_slots=1,
                                      channel_model=args.channel,
                                      delay_spread_s=args.delay_spread * 1e-9,
                                      csi="cnn", cnn_model=args.model, cnn_g=g,
                                      dmrs_additional_position=dmrs, snr_db=snrs,
                                      batch_size=args.batch, max_batches=args.max_batches,
                                      target_cb_errors=args.target_errors, channel_chunk=4)
                    t0 = time.time()
                    print(f"{case} v={speed:.0f} P={P} g={g} ...", flush=True)
                    df = simulate(cfg, MAPPINGS)
                    df["case"] = case
                    df["wall_s"] = time.time() - t0
                    append(out, df)
                    done = load_done(canon, out)


if __name__ == "__main__":
    main()
