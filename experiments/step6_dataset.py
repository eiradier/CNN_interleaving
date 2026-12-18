"""Paso 6: generación del dataset de la CNN (un modelo por ancho de banda y DMRS).

Cada ejemplo es una trama de ``n_slots`` slots generada con la cadena completa
(datos 16QAM, DMRS, OFDM, canal en el tiempo con ICI) más ruido:
  * x: LS en los símbolos DMRS, interpolado en frecuencia, en DCT [2, nD, M]
  * y: canal medio de cada símbolo, en DCT [2, S, M]
La retención de orden cero de la entrada se hace al cargar (cbi/dataset.py),
así se guardan solo las filas DMRS. Se guarda en float16.

Entrenamiento/validación: canal CDL-A/C/D al azar por lote, velocidad uniforme
en [vmin, vmax] por trama (la sortea Sionna), SNR uniforme en [snr_min, snr_max]
por trama, delay spread 100 ns (o, con --ds_set, uno al azar por lote de esa lista).
Test (--split test): CDL-C, velocidades y SNR fijas (rejilla).

Uso (un trozo por proceso):
  python experiments/step6_dataset.py --dmrs 3 --split train --frames 1250 --shard 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbi.chain import Link, set_seeds  # noqa: E402
from cbi.channel import make_model  # noqa: E402
from cbi.config import load_config  # noqa: E402
from cbi.dataset import dct_basis, ls_freq, to_dct  # noqa: E402

DATA = Path.home() / "cbi_data"
MODELS = ["CDL-A", "CDL-C", "CDL-D"]


def make_link(model, dmrs, n_prb, n_slots, speed=None, vrange=None, ds_ns=100.0):
    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=n_prb, mcs_index=13, channel_model=model,
                      delay_spread_s=ds_ns * 1e-9, speed_kmh=speed or 0.0, n_slots=n_slots, dmrs_additional_position=dmrs,
                      channel_chunk=4)
    lk = Link(cfg)
    if vrange is not None:
        lk.channel.model = make_model(cfg, speed_range_kmh=vrange)
    return lk


def frames(lk, B, snr_db: np.ndarray, M):
    """Genera B tramas; devuelve x [B, 2, nD, M] y y [B, 2, S, M] (float16)."""
    fr = lk.run_frame(B)
    no = torch.as_tensor(10 ** (-snr_db / 10), dtype=torch.float32)[:, None, None, None]
    w = torch.complex(torch.randn_like(fr.y.real), torch.randn_like(fr.y.real)) * torch.sqrt(no / 2)
    y = fr.y + w
    K = y.shape[-1]
    Bd = dct_basis(K, M)
    hd = to_dct(ls_freq(y, lk.dmrs, lk.grid.dmrs_symbol_mask)[:, 0], Bd)   # [B, nD, M]
    hl = to_dct(fr.h[:, 0], Bd)                                            # [B, S, M]
    f16 = lambda z: torch.stack([z.real, z.imag], 1).to(torch.float16).numpy()
    return f16(hd), f16(hl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmrs", type=int, required=True)
    ap.add_argument("--n_prb", type=int, default=51)
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--frames", type=int, default=1000, help="tramas (por punto de la rejilla en test)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_slots", type=int, default=4)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--vmin", type=float, default=50.0)
    ap.add_argument("--vmax", type=float, default=1000.0)
    ap.add_argument("--snr_min", type=float, default=-5.0)
    ap.add_argument("--snr_max", type=float, default=30.0)
    ap.add_argument("--ds_set", type=float, nargs="+", default=[100.0],
                    help="delay spreads (ns) entre los que se sortea uno por lote (train/val)")
    ap.add_argument("--tag", default="", help="sufijo del directorio del dataset")
    ap.add_argument("--test_speeds", type=float, nargs="+", default=[120, 350, 500, 1000])
    ap.add_argument("--test_snrs", type=float, nargs="+", default=[0, 5, 10, 15, 20, 25, 30])
    args = ap.parse_args()

    seed = {"train": 10_000, "val": 20_000, "test": 30_000}[args.split] + 100 * args.dmrs + args.shard
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    bw = f"{round(args.n_prb * 12 * 30e3 / 1e6 / 0.918)}MHz" if args.n_prb != 51 else "20MHz"
    out_dir = DATA / f"{bw}_dmrs{args.dmrs}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.split}_{args.shard:02d}.npz"
    t0 = time.time()
    X, Y, SNR, MOD, SPD, DS = [], [], [], [], [], []
    if args.split in ("train", "val"):
        links = {(m, d): make_link(m, args.dmrs, args.n_prb, args.n_slots, vrange=(args.vmin, args.vmax),
                                   ds_ns=d)
                 for m in MODELS for d in args.ds_set}
        n = 0
        while n < args.frames:
            B = min(args.batch, args.frames - n)
            mi = int(rng.integers(len(MODELS)))
            ds = float(args.ds_set[int(rng.integers(len(args.ds_set)))])
            snr = rng.uniform(args.snr_min, args.snr_max, B)
            x, y = frames(links[(MODELS[mi], ds)], B, snr, args.M)
            X.append(x); Y.append(y); SNR.append(snr); MOD.append(np.full(B, mi)); SPD.append(np.full(B, np.nan))
            DS.append(np.full(B, ds))
            n += B
    else:
        for v in args.test_speeds:
            lk = make_link("CDL-C", args.dmrs, args.n_prb, args.n_slots, speed=v)
            for s in args.test_snrs:
                n = 0
                while n < args.frames:
                    B = min(args.batch, args.frames - n)
                    snr = np.full(B, s)
                    x, y = frames(lk, B, snr, args.M)
                    X.append(x); Y.append(y); SNR.append(snr); MOD.append(np.full(B, 1)); SPD.append(np.full(B, v))
                    DS.append(np.full(B, 100.0))
                    n += B
    lk0 = make_link("CDL-C", args.dmrs, args.n_prb, args.n_slots)
    np.savez(out, x=np.concatenate(X), y=np.concatenate(Y), snr_db=np.concatenate(SNR).astype(np.float32),
             model=np.concatenate(MOD).astype(np.int8), speed_kmh=np.concatenate(SPD).astype(np.float32),
             delay_spread_ns=np.concatenate(DS).astype(np.float32),
             dmrs_mask=lk0.grid.dmrs_symbol_mask, K=lk0.grid.n_sc, M=args.M, seed=seed)
    print(f"{out.name}: {sum(len(a) for a in X)} tramas en {time.time() - t0:.0f} s, "
          f"{out.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
