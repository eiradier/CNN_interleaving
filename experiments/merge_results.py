"""Une los CSV parciales de los trabajos en paralelo (results/parts/) con los
canónicos (results/step3_perfect_csi.csv y results/step5_ls.csv).

Si un mismo caso aparece varias veces se queda la última simulación.

Uso:  python experiments/merge_results.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from _runs import DEFAULTS  # noqa: E402

KEYS = {
    "step3_perfect_csi": ["case", "speed_kmh", "P", "channel", "delay_spread_ns", "n_rx",
                          "mapping", "snr_db"],
    "step5_ls": ["case", "speed_kmh", "P", "dmrs", "channel", "delay_spread_ns", "csi",
                 "future_dmrs", "doppler_scale", "mapping", "snr_db"],
    "step7_bler_cnn": ["case", "speed_kmh", "P", "dmrs", "channel", "delay_spread_ns", "cnn_model",
                       "cnn_g", "mapping", "snr_db"],
}


def main():
    parts = ROOT / "results" / "parts"
    for name, keys in KEYS.items():
        canon = ROOT / "results" / f"{name}.csv"
        files = ([canon] if canon.exists() else []) + sorted(parts.glob(f"{name}__*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        for k, v in DEFAULTS.items():
            d[k] = d[k].fillna(v) if k in d else v
        keys = [k for k in keys if k in d]
        n0 = len(d)
        d = d.drop_duplicates(subset=keys, keep="last")
        d.to_csv(canon, index=False)
        print(f"{canon.name}: {len(files)} ficheros, {n0} filas -> {len(d)} sin duplicados")


if __name__ == "__main__":
    main()
