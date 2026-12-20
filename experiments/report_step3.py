"""Tabla y figuras del paso 3 a partir de results/step3_perfect_csi.csv.

Salidas:
  results/step3_snr_at_10pct.csv   SNR para BLER de CB = 10 % por caso/velocidad/P/mapeo
  results/step3_snr_at_10pct.md    la misma tabla con la ganancia frente a freq-first
  figures/step3_<caso>_v<vel>.png  BLER de CB frente a SNR
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbi.sim import snr_at_bler  # noqa: E402

LABEL = {"freq_first": "frequency-first (NR)", "time_first": "time-first",
         "time_first_fi": "time-first + interl. frec.", "random": "aleatorio"}
STYLE = {"freq_first": dict(color="#1f3b73", marker="o"),
         "time_first": dict(color="#c4572a", marker="s"),
         "time_first_fi": dict(color="#2a8c5a", marker="^"),
         "random": dict(color="#7a5195", marker="D")}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(csv=ROOT / "results" / "step3_perfect_csi.csv", tag="step3"):
    df = pd.read_csv(csv)
    if "delay_spread_ns" in df:                      # solo el canal de referencia (100 ns)
        df = df[df.delay_spread_ns.fillna(100.0).round(3) == 100.0]
    keys = ["case", "speed_kmh", "P", "channel", "n_rx"]
    rows = []
    for k, g in df.groupby(keys + ["mapping"]):
        s = snr_at_bler(g.snr_db.values, g.cb_bler.values, 0.1)
        rows.append(dict(zip(keys + ["mapping"], k), L_C=g.L_C.iloc[0], num_cb=g.num_cb.iloc[0],
                         snr10=s))
    t = pd.DataFrame(rows)
    ff = t[t.mapping == "freq_first"].set_index(keys)["snr10"]
    t["gain_vs_ff_db"] = t.apply(lambda r: ff.get(tuple(r[k] for k in keys), np.nan) - r.snr10,
                                 axis=1)
    t = t.sort_values(keys + ["mapping"])
    t.to_csv(ROOT / "results" / f"{tag}_snr_at_10pct.csv", index=False)
    piv = t.pivot_table(index=["speed_kmh", "case", "L_C", "P"], columns="mapping",
                        values=["snr10", "gain_vs_ff_db"]).round(2)
    (ROOT / "results" / f"{tag}_snr_at_10pct.md").write_text(piv.to_markdown())
    print(piv.to_string())

    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    for (case, v), g in df.groupby(["case", "speed_kmh"]):
        Ps = sorted(g.P.unique())
        fig, axes = plt.subplots(1, len(Ps), figsize=(5.2 * len(Ps), 4), squeeze=False)
        for ax, P in zip(axes[0], Ps):
            for m, gm in g[g.P == P].groupby("mapping"):
                gm = gm.sort_values("snr_db")
                gm = gm[gm.cb_err > 0]
                lo, hi = wilson(gm.cb_err.values, gm.n_cb.values)
                ax.semilogy(gm.snr_db, gm.cb_bler, label=LABEL[m], **STYLE[m], ms=4, lw=1.4)
                ax.fill_between(gm.snr_db, lo, hi, color=STYLE[m]["color"], alpha=0.12, lw=0)
            ax.axhline(0.1, color="0.6", lw=0.8, ls=":")
            ax.set_ylim(1e-3, 1)
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel("BLER de code block")
            lc = g.L_C.iloc[0]
            ax.set_title(f"{case}, {v:.0f} km/h, L_C≈{lc:.1f}, P={P}")
            ax.grid(True, which="both", lw=0.3, alpha=0.5)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / f"{tag}_{case}_v{int(v)}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
