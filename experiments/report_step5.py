"""Tabla del paso 5 (estimadores clásicos) a partir de results/step5_ls.csv.

Salidas:
  results/step5_summary.csv / .md  SNR para BLER de CB = 10 % (NaN si no se
                                   alcanza) y BLER de CB en la SNR más alta
                                   simulada, por velocidad, caso, DMRS, P,
                                   estimador, DMRS futuros y mapeo.
Uso:  python experiments/report_step5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from cbi.sim import snr_at_bler  # noqa: E402
from _runs import DEFAULTS  # noqa: E402


def main():
    d = pd.read_csv(ROOT / "results" / "step5_ls.csv")
    for k, v in DEFAULTS.items():
        d[k] = d[k].fillna(v) if k in d else v
    d = d[(d.channel == "CDL-C") & (d.delay_spread_ns == 100.0)   # canal de referencia
          & (d.doppler_scale == 1.0)]                             # y Doppler exacto
    keys = ["speed_kmh", "case", "dmrs", "P", "csi", "future_dmrs"]
    rows = []
    for k, g in d.groupby(keys + ["mapping"]):
        g = g.sort_values("snr_db")
        rows.append(dict(zip(keys + ["mapping"], k),
                         snr10=snr_at_bler(g.snr_db.values, g.cb_bler.values, 0.1),
                         bler_at_max_snr=g.cb_bler.iloc[-1], max_snr=g.snr_db.iloc[-1]))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "step5_summary.csv", index=False)
    piv = t.pivot_table(index=keys, columns="mapping",
                        values=["snr10", "bler_at_max_snr"]).round(3)
    (ROOT / "results" / "step5_summary.md").write_text(piv.to_markdown())
    print(piv.to_string())


if __name__ == "__main__":
    main()
