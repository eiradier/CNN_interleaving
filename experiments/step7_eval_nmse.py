"""NMSE de la SRCNN frente a LS y LMMSE en la cadena (paso 7, antes del BLER).

Tramas nuevas de la cadena (CDL-C, 100 ns), 4 slots. NMSE (frente al canal
medio de cada símbolo) sobre los símbolos 15..42 (28 símbolos centrales), donde
todos los estimadores tienen pasado y futuro disponibles:
  * LS lineal (espera al siguiente DMRS)
  * LMMSE ideal con 1, 2 y 3 DMRS futuros
  * SRCNN con la ventana colocada para ver g = L_img - pos símbolos futuros

Salida: results/step7_nmse_<modelo>.csv y figures/step7_nmse_<modelo>.png
Uso: python experiments/step7_eval_nmse.py --model 20MHz_dmrs3_L14
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbi.chain import Link, set_seeds  # noqa: E402
from cbi.cnn import CNNEstimator  # noqa: E402
from cbi.config import load_config  # noqa: E402
from cbi.estimation import ls_estimate  # noqa: E402
from cbi.lmmse import LMMSEEstimator  # noqa: E402

DATA = Path.home() / "cbi_data"
EVAL = slice(15, 43)   # 28 símbolos; con g = 0 la ventana necesita 13 símbolos de pasado desde el DMRS 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[120, 350, 500, 1000])
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 15, 20, 25, 30])
    ap.add_argument("--gs", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--plot_only", action="store_true", help="solo redibuja desde el CSV")
    ap.add_argument("--snr_offsets", type=float, nargs="+", default=[0.0],
                    help="error (dB) en la SNR que recibe la CNN, para medir su sensibilidad")
    ap.add_argument("--tag", default="", help="sufijo del CSV/figura")
    ap.add_argument("--channel", default="CDL-C", help="canal de test (el de entrenamiento es CDL-A/C/D, 100 ns)")
    ap.add_argument("--delay_spread", type=float, default=100.0, help="ns")
    args = ap.parse_args()
    if args.plot_only:
        df = pd.read_csv(ROOT / "results" / f"step7_nmse_{args.model}.csv")
        plot(df, args.model, sorted(df.speed_kmh.unique()))
        return

    mpath = DATA / "models" / f"{args.model}.pt"
    ck = torch.load(mpath, map_location="cpu", weights_only=False)
    L = int(ck["L_img"])
    dmrs = 3 if "dmrs3" in args.model else (1 if "dmrs1" in args.model else 0)
    n_prb = 51 if args.model.startswith("20MHz") else 273
    rows = []
    for v in args.speeds:
        set_seeds(777 + int(v))
        cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=13, channel_model=args.channel,
                          delay_spread_s=args.delay_spread * 1e-9, speed_kmh=v, n_slots=4, dmrs_additional_position=dmrs, channel_chunk=4)
        lk = Link(cfg)
        lm = {f: LMMSEEstimator(lk, "genie", n_future=f) for f in (1, 2, 3)}
        lr = {f: LMMSEEstimator(lk, "robust", n_future=f) for f in (1, 3)}
        cnn = {g: CNNEstimator(lk, mpath, pos=L - g) for g in args.gs if L - g >= 1}
        acc = {}
        n = 0
        while n < args.frames:
            B = min(8, args.frames - n)
            fr = lk.run_frame(B)
            ref = fr.h[..., EVAL, :]
            p = float(ref.abs().pow(2).sum())
            for s in args.snrs:
                no = 10 ** (-s / 10)
                y = fr.y + torch.complex(torch.randn_like(fr.y.real), torch.randn_like(fr.y.real)) * np.sqrt(no / 2)
                ests = {"LS lineal": ls_estimate(y, lk.dmrs, lk.grid.dmrs_symbol_mask)}
                s2 = no + float(fr.ici_var.mean())
                for f, E in lm.items():
                    ests[f"LMMSE f={f}"] = E(y, s2)
                for f, E in lr.items():
                    ests[f"LMMSE robusto f={f}"] = E(y, s2)
                for g, E in cnn.items():
                    assert E.valid[EVAL].all()
                    for off in args.snr_offsets:
                        lab = f"CNN g={g}" if off == 0 else f"CNN g={g} SNR{off:+.0f}dB"
                        ests[lab] = E(y, snr_db=s + off)
                for k, h in ests.items():
                    e = float((h[..., EVAL, :] - ref).abs().pow(2).sum())
                    a = acc.setdefault((s, k), [0.0, 0.0])
                    a[0] += e; a[1] += p
            n += B
        for (s, k), (e, p) in acc.items():
            rows.append(dict(speed_kmh=v, snr_db=s, estimator=k, nmse_db=10 * np.log10(e / p)))
        print(f"{v:.0f} km/h hecho", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / f"step7_nmse_{args.model}{args.tag}.csv", index=False)
    print(df.pivot_table(index=["speed_kmh", "estimator"], columns="snr_db", values="nmse_db").round(1).to_string())
    plot(df[~df.estimator.str.contains(" SNR")], args.model + args.tag, args.speeds)


def plot(df, model, speeds):
    INK = "#191919"
    col = {"LS lineal": "#f2a600", "LMMSE f=1": "#f9b28f", "LMMSE f=2": "#f47230", "LMMSE f=3": "#a8420f",
           "LMMSE robusto f=1": "#7fdcc9", "LMMSE robusto f=3": "#00806a"}
    blues = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
    cnn_keys = sorted((k for k in df.estimator.unique() if k.startswith(("SRCNN", "CNN"))),
                      key=lambda k: int(k.split("=")[1]))
    for i, k in enumerate(cnn_keys):
        col[k] = blues[min(i, len(blues) - 1)]
    fig, axes = plt.subplots(1, len(speeds), figsize=(4.0 * len(speeds) + 1.6, 3.8), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), speeds):
        for k, c in col.items():
            g = df[(df.speed_kmh == v) & (df.estimator == k)].sort_values("snr_db")
            if len(g):
                ax.plot(g.snr_db, g.nmse_db, color=c, lw=2, ls="--" if k.startswith("L") else "-",
                        marker="o" if k.startswith(("SRCNN", "CNN")) else None, ms=4, label=k)
        ax.set_title(f"{v:.0f} km/h", fontsize=10)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, color="#e5e5e5", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("NMSE (dB)")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="center right")
    fig.suptitle(f"{model}: NMSE de estimación, CDL-C (g = símbolos futuros de la CNN)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1 - 1.5 / (4.0 * len(speeds) + 1.6), 1))
    fig.savefig(ROOT / "figures" / f"step7_nmse_{model}.png", dpi=140)


if __name__ == "__main__":
    main()
