"""SNR necesaria (BLER de CB = 10 %) frente a la latencia D, con estimadores
clásicos y, si existe results/step7_bler_cnn.csv, con la CNN (espera fija de
g símbolos; tramas de 4 slots con un slot de guarda al principio y otro al final).

Cruza los resultados de los pasos 3 y 5 con la latencia medida en la cadena:
para cada configuración (caso, DMRS, P, mapeo, estimador, DMRS futuros) se
construye la trama con el mismo mapeo que en la simulación y se mide, para
cada code block, el instante en que es decodificable:

    t_dec = max_l (l + 1 + espera_estimador(l)),   D = t_dec - t_ready

con t_ready el inicio de su ventana de interleaving (inicio del CB en
frequency-first). Espera del estimador para el símbolo l (índice global):
  * CSI perfecta: 0
  * LS (interpolación lineal): hasta el siguiente DMRS (0 si l es DMRS)
  * LMMSE con f DMRS futuros: hasta el f-ésimo DMRS posterior a l
D de la configuración = máximo sobre los CB útiles (sin el slot de guarda).

Supuesto: la CSI perfecta se simuló con DMRS pos1 (paso 3); su latencia no
depende del DMRS y el TBS cambia poco, así que se compara con pos3 tal cual.

Salidas:
  results/snr_vs_latency.csv      una fila por configuración (D_max, D_media, SNR@10 %)
  results/snr_vs_latency_best.md  mejor SNR por estimador con D <= 7, 14, 28
  figures/snr_vs_latency.png      figura (filas: caso; columnas: velocidad)
Uso:  python experiments/fig_snr_vs_latency.py
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from cbi.chain import Link  # noqa: E402
from cbi.config import load_config  # noqa: E402
from cbi.latency_measure import _window_of_re  # noqa: E402
from cbi.mapping import n_count_slots  # noqa: E402
from cbi.sim import snr_at_bler  # noqa: E402
from step3_perfect_csi import CASES  # noqa: E402
from step7_bler_cnn import lead_slots  # noqa: E402

CASES_FIG = ["20MHz_16QAM", "20MHz_64QAM", "100MHz_16QAM"]
SPEEDS = [120, 350, 500]
MAPS = {"freq_first": "frequency-first (NR)", "time_first_fi": "intercalado (time-first + frec.)"}
FAMILY = {"perfect": "CSI perfecta", "lmmse": "LMMSE ideal", "lmmse_robust": "LMMSE robusto", "ls": "LS",
          "cnn_resnet": "CNN ResNet", "cnn_unet": "CNN U-Net", "cnn_srcnn": "CNN SRCNN"}
# Paleta categórica validada (references/palette.md): cada estimador tiene su slot fijo
COLOR = {"perfect": "#257de0", "lmmse": "#f47230", "lmmse_robust": "#00b894", "ls": "#f2a600",
         "cnn_resnet": "#ee7fac", "cnn_unet": "#008a17", "cnn_srcnn": "#6a4ce2"}
CNN_MODELS = {"cnn_resnet": "20MHz_dmrs3_L14_resnet", "cnn_unet": "20MHz_dmrs3_L14_unet",
              "cnn_srcnn": "20MHz_dmrs3_L14"}
FIG_FAMILIES = ["perfect", "lmmse", "lmmse_robust", "cnn_resnet", "cnn_unet", "cnn_srcnn"]  # LS solo en la tabla
MARKER = {"freq_first": "o", "time_first_fi": "s"}
INK, GRID = "#191919", "#e5e5e5"
BUDGETS = [7, 14, 28]


def wait_fn(dmrs_global: np.ndarray, csi: str, fut: int):
    d = np.sort(dmrs_global)

    def w(l: int) -> int:
        if csi == "perfect":
            return 0
        if csi == "cnn":                 # espera fija de g símbolos (fut = g)
            return fut
        if csi == "ls":
            nxt = d[d >= l]
            return int(nxt[0] - l)
        nxt = d[d > l]
        return int(nxt[fut - 1] - l)
    return w


@lru_cache(maxsize=None)
def latency(case: str, dmrs: int, P: int, mapping: str, csi: str, fut: int):
    n_prb, mcs, _ = CASES[case]
    nc = n_count_slots(P)
    ls_ = lead_slots(fut) if csi == "cnn" else 0
    n_slots, lead, guard = {"perfect": (nc, 0, 0), "cnn": (nc + 1 + ls_, ls_, 1)}.get(csi, (nc + 1, 0, 1))
    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=mcs,
                      dmrs_additional_position=dmrs, mapping=mapping, interleaver_depth=P,
                      n_slots=n_slots, guard_slots=guard, lead_guard_slots=lead,
                      channel_model="awgn")
    lk = Link(cfg)
    g = lk.grid
    base = np.array(g.dmrs_syms_slot)
    dmrs_global = np.concatenate([base + 14 * k for k in range(n_slots + 6)])
    w = wait_fn(dmrs_global, csi, fut)
    win = _window_of_re(lk)
    w_first = {k: int(lk.re_l[win == k].min()) for k in np.unique(win)}
    sym = lk.re_l[lk.order]
    ncb = g.tb_params["num_cb"]
    D = []
    for i in range(ncb * lead, ncb * (n_slots - guard)):
        a, b = lk.cb_edges[i], lk.cb_edges[i + 1]
        t_dec = max(l + 1 + w(int(l)) for l in np.unique(sym[a:b]))
        D.append(t_dec - w_first[int(win[a])])
    return int(max(D)), float(np.mean(D))


def load_points() -> pd.DataFrame:
    s5 = pd.read_csv(ROOT / "results" / "step5_summary.csv")
    s5["future_dmrs"] = s5["future_dmrs"].fillna(1).astype(int)
    s5 = s5[s5.case.isin(CASES_FIG) & s5.mapping.isin(MAPS)]
    s3 = pd.read_csv(ROOT / "results" / "step3_snr_at_10pct.csv")
    s3 = s3[(s3.channel == "CDL-C") & (s3.n_rx == 1) & s3.case.isin(CASES_FIG) & s3.speed_kmh.isin(SPEEDS) & s3.mapping.isin(MAPS)]
    s3 = s3.assign(csi="perfect", future_dmrs=0, dmrs=1)
    cols = ["case", "speed_kmh", "dmrs", "P", "csi", "future_dmrs", "mapping", "snr10"]
    parts = [s5[cols], s3[cols]]
    f7 = ROOT / "results" / "step7_bler_cnn.csv"
    if f7.exists():
        s7 = pd.read_csv(f7)
        s7 = s7[(s7.channel == "CDL-C") & (s7.delay_spread_ns.fillna(100.0).round(3) == 100.0)]
        fam = {v: k for k, v in CNN_MODELS.items()}
        s7 = s7[s7.cnn_model.isin(fam) & s7.case.isin(CASES_FIG) & s7.mapping.isin(MAPS)]
        rows = []
        for (mo, c, v, P, m, g, d), gg in s7.groupby(["cnn_model", "case", "speed_kmh", "P", "mapping", "cnn_g", "dmrs"]):
            gg = gg.sort_values("snr_db")
            rows.append(dict(case=c, speed_kmh=v, dmrs=d, P=P, csi=fam[mo], future_dmrs=int(g), mapping=m,
                             snr10=snr_at_bler(gg.snr_db.values, gg.cb_bler.values, 0.1)))
        if rows:
            parts.append(pd.DataFrame(rows)[cols])
    pts = pd.concat(parts, ignore_index=True)
    # Con frequency-first P no cambia el mapeo: las simulaciones con distinta P solo
    # difieren en el ruido Monte Carlo y quedarse con la mejor sesgaría a favor de NR.
    pts = pts[(pts.mapping != "freq_first") | (pts.P == 14)]
    lat =[latency(r.case, int(r.dmrs), int(r.P), r.mapping,
                   "cnn" if r.csi.startswith("cnn") else r.csi, int(r.future_dmrs))
           for r in pts.itertuples()]
    pts["D_max"] = [x[0] for x in lat]
    pts["D_mean"] = [x[1] for x in lat]
    return pts


def pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Mejor SNR alcanzable con latencia <= D (solo puntos que llegan al 10 %)."""
    df = df.dropna(subset=["snr10"]).sort_values(["D_max", "snr10"])
    out, best = [], np.inf
    for r in df.itertuples():
        if r.snr10 < best:
            best = r.snr10
            out.append((r.D_max, best))
    return pd.DataFrame(out, columns=["D", "snr"])


def main():
    pts = load_points()
    pts.to_csv(ROOT / "results" / "snr_vs_latency.csv", index=False)

    # tabla: mejor configuración por estimador y presupuesto (DMRS pos3 para los reales)
    rows = []
    for (c, v), g in pts.groupby(["case", "speed_kmh"]):
        for csi in FAMILY:
            gg = g[(g.csi == csi) & ((g.dmrs == 3) | (csi == "perfect"))].dropna(subset=["snr10"])
            for B in BUDGETS:
                ok = gg[gg.D_max <= B]
                if len(ok):
                    r = ok.loc[ok.snr10.idxmin()]
                    cfgtxt = f"{'NR' if r.mapping == 'freq_first' else 'intercalado'}, P={int(r.P)}" + \
                             ("" if csi in ("perfect", "ls") else
                              (f", g={int(r.future_dmrs)}" if csi.startswith("cnn") else f", f={int(r.future_dmrs)}")) + \
                             f", D={int(r.D_max)}"
                    rows.append(dict(caso=c, v=int(v), estimador=FAMILY[csi], D_presupuesto=B,
                                     snr10=round(r.snr10, 2), config=cfgtxt))
                else:
                    rows.append(dict(caso=c, v=int(v), estimador=FAMILY[csi], D_presupuesto=B,
                                     snr10=np.nan, config="ninguna configuración llega al 10 %"))
    best = pd.DataFrame(rows)
    (ROOT / "results" / "snr_vs_latency_best.md").write_text(best.to_markdown(index=False))

    # figura
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, axes = plt.subplots(len(CASES_FIG), len(SPEEDS), figsize=(12, 10.5), sharex=True)
    for i, c in enumerate(CASES_FIG):
        for j, v in enumerate(SPEEDS):
            ax = axes[i, j]
            g = pts[(pts.case == c) & (pts.speed_kmh == v)]
            g = g[(g.dmrs == 3) | (g.csi == "perfect")]
            ok = g.dropna(subset=["snr10"])
            ymin, ymax = (ok.snr10.min() - 0.8, ok.snr10.max() + 1.2) if len(ok) else (0, 1)
            for B in BUDGETS:
                ax.axvline(B, color="#9a9a9a", lw=0.8, ls=(0, (3, 3)), zorder=0)
            ends = []
            for csi in FIG_FAMILIES:
                gc = g[g.csi == csi]
                fr = pareto(gc)
                if len(fr):
                    xs = list(fr.D) + [40]
                    ys = list(fr.snr)
                    ax.step(xs, ys + [ys[-1]], where="post", color=COLOR[csi], lw=2, zorder=2)
                    ends.append([ys[-1], ys[-1], FAMILY[csi], COLOR[csi]])
                for m in MAPS:
                    gm = gc[gc.mapping == m].dropna(subset=["snr10"])
                    ax.scatter(gm.D_max, gm.snr10, s=34, marker=MARKER[m], color=COLOR[csi],
                               edgecolor="white", linewidth=1.2, zorder=3)
            ax.set_xlim(0, 40)
            ax.set_ylim(ymin, ymax)
            # etiquetas directas al final de cada escalón, separadas para que no se pisen
            gap = 0.075 * (ymax - ymin)
            ends.sort(key=lambda e: e[0])
            for k in range(1, len(ends)):
                ends[k][1] = max(ends[k][1], ends[k - 1][1] + gap)
            shift = max(0.0, (ends[-1][1] - (ymax - 0.02 * (ymax - ymin)))) if ends else 0.0
            for e in ends:
                e[1] -= shift
            for y0, y1, txt, col in ends:
                ax.annotate(txt, xy=(40, y0), xytext=(43, y1), textcoords="data", va="center",
                            fontsize=7.5, color=INK, annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=0))
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{c.replace('_', ' ')}, {v} km/h", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("SNR para BLER de CB = 10 % (dB)")
            if i == len(CASES_FIG) - 1:
                ax.set_xlabel("Latencia D (símbolos OFDM)")
    handles = [plt.Line2D([], [], color=COLOR[k], lw=2, label=FAMILY[k]) for k in FIG_FAMILIES]
    handles += [plt.Line2D([], [], ls="", marker=MARKER[m], color="#6b6b6b", markeredgecolor="white",
                           markersize=7, label=MAPS[m]) for m in MAPS]
    fig.legend(handles=handles, loc="upper center", ncol=8, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "CDL-C, 100 ns, 7 GHz, SCS 30 kHz, 1 antena. Estimadores reales con DMRS pos3; "
             "escalón = mejor SNR con latencia <= D.\nLas configuraciones que no llegan al 10 % no se dibujan. "
             "Líneas discontinuas: D = 7, 14, 28. CNN solo en 20 MHz; LS solo en la tabla.", ha="center", fontsize=7.5, color="#4a4a4a")
    fig.tight_layout(rect=(0, 0.03, 0.95, 0.97))
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "snr_vs_latency.png", dpi=150)
    print(best[best.v.isin([350, 500])].to_string(index=False))


if __name__ == "__main__":
    main()
