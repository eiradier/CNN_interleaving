"""Utilidades comunes de los scripts de barrido: casos ya simulados y escritura."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULTS = {"future_dmrs": 1, "guard_slots": 0, "delay_spread_ns": 100.0, "doppler_scale": 1.0}


def load_done(*paths) -> pd.DataFrame | None:
    """Une los CSV existentes (canónico + parcial del trabajo) para saber qué está hecho."""
    dfs = [pd.read_csv(p) for p in paths if p is not None and Path(p).exists()]
    if not dfs:
        return None
    d = pd.concat(dfs, ignore_index=True)
    return fill_defaults(d)


def fill_defaults(d: pd.DataFrame) -> pd.DataFrame:
    """Columnas añadidas después (valor por defecto) y delay spread redondeado
    (100e-9 * 1e9 = 100.00000000000001 rompía las comparaciones)."""
    for k, v in DEFAULTS.items():
        d[k] = d[k].fillna(v) if k in d else v
    d["delay_spread_ns"] = d["delay_spread_ns"].astype(float).round(3)
    return d


def is_done(done: pd.DataFrame | None, key: dict) -> bool:
    if done is None:
        return False
    m = pd.Series(True, index=done.index)
    for k, v in key.items():
        if k not in done:
            return False
        m &= done[k] == v
    return bool(m.any())


def append(out: Path, df: pd.DataFrame) -> None:
    """Añade filas a ``out`` reescribiendo el fichero completo (columnas unidas)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(out) if out.exists() else None
    new = df if old is None else pd.concat([old, df], ignore_index=True)
    new.to_csv(out, index=False)
