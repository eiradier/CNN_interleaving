"""Entrenamiento de la SRCNN (Tabla IV) sobre el dataset del paso 6.

Cada iteración sortea tramas y, en cada una, una ventana de L_img símbolos que
empieza en o después del primer DMRS. Pérdida: MSE sobre toda la ventana
(entrada y etiqueta en DCT, escaladas por la desviación típica de la
etiqueta). Todo el dataset se carga en la GPU en float16.

Salidas: ~/cbi_data/models/<dataset>_L<L_img>.pt y la curva de pérdida en
results/step7_train_<dataset>_L<L_img>.csv.

Uso: python experiments/step7_train_srcnn.py --data 20MHz_dmrs3 --L_img 14
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbi.cnn import add_extras, build_model, extra_planes, hold_from_dmrs_rows, save_model  # noqa: E402
from cbi.dataset import hold_index  # noqa: E402

DATA = Path.home() / "cbi_data"


def load_split(name, split, dev):
    files = sorted((DATA / name).glob(f"{split}_*.npz"))
    if not files:
        raise FileNotFoundError(f"sin ficheros {split} en {DATA / name}")
    xs, ys, ss = [], [], []
    for f in files:
        d = np.load(f)
        xs.append(d["x"]); ys.append(d["y"]); ss.append(d["snr_db"])
        mask = d["dmrs_mask"]; M = int(d["M"])
    x = torch.as_tensor(np.concatenate(xs), device=dev)
    y = torch.as_tensor(np.concatenate(ys), device=dev)
    snr = torch.as_tensor(np.concatenate(ss), device=dev)
    return x, y, snr, mask, M


def batch(x, y, snr, src, first, L, n, gen, scale, planes=None):
    N, S = y.shape[0], y.shape[2]
    fi = torch.randint(0, N, (n,), device=x.device, generator=gen)
    t0 = torch.randint(first, S - L + 1, (n,), device=x.device, generator=gen)
    xi = hold_from_dmrs_rows(x[fi].float(), src) / scale               # [n, 2, S, M]
    if planes is not None:
        xi = add_extras(xi, planes, snr[fi])                           # [n, 5, S, M]
    yi = y[fi].float() / scale
    ar = t0[:, None] + torch.arange(L, device=x.device)[None, :]         # [n, L]
    gx = ar[:, None, :, None].expand(-1, xi.shape[1], -1, xi.shape[-1])
    gy = ar[:, None, :, None].expand(-1, 2, -1, xi.shape[-1])
    return torch.gather(xi, 2, gx), torch.gather(yi, 2, gy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--L_img", type=int, default=14)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--residual", action="store_true", help="la red predice la corrección sobre la entrada")
    ap.add_argument("--loss", choices=["mse", "nmse"], default="mse",
                    help="nmse: error normalizado por la energía de cada ejemplo (no domina la SNR baja)")
    ap.add_argument("--tag", default="", help="sufijo del nombre del modelo")
    ap.add_argument("--arch", choices=["srcnn", "resnet", "unet"], default="srcnn")
    ap.add_argument("--extras", action="store_true",
                    help="canales extra: indicador DMRS, antigüedad del DMRS y SNR")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    xtr, ytr, str_, mask, M = load_split(args.data, "train", dev)
    xva, yva, sva, _, _ = load_split(args.data, "val", dev)
    src = torch.as_tensor(hold_index(mask), device=dev)
    planes = extra_planes(mask).to(dev) if args.extras else None
    first = int(np.where(mask)[0][0])
    scale = float(ytr.float().std())
    print(f"train {tuple(xtr.shape)} / {tuple(ytr.shape)}, val {xva.shape[0]} tramas, escala {scale:.3f}")

    model = build_model(args.arch, args.extras, residual=args.residual).to(dev)
    print(f"{args.arch}, extras={args.extras}, {sum(p.numel() for p in model.parameters())} parámetros")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gtr = torch.Generator(device=dev).manual_seed(args.seed)
    gva = torch.Generator(device=dev).manual_seed(12345)
    xv, yv = batch(xva, yva, sva, src, first, args.L_img, 4096, gva, scale, planes)  # validación fija
    log, t0 = [], time.time()
    for it in range(1, args.steps + 1):
        xb, yb = batch(xtr, ytr, str_, src, first, args.L_img, args.batch, gtr, scale, planes)
        err = (model(xb) - yb) ** 2
        if args.loss == "nmse":
            loss = torch.mean(err.sum((1, 2, 3)) / (yb ** 2).sum((1, 2, 3)).clamp(min=1e-6))
        else:
            loss = torch.mean(err)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if it % 500 == 0 or it == 1:
            model.eval()
            with torch.no_grad():
                pv = torch.cat([model(xv[i:i + 1024]) for i in range(0, len(xv), 1024)])
                nmse = float(((pv - yv) ** 2).sum() / (yv ** 2).sum())
                nmse_in = float(((xv[:, :2] - yv) ** 2).sum() / (yv ** 2).sum())
            model.train()
            log.append(dict(step=it, train_mse=float(loss), val_nmse_db=10 * np.log10(nmse),
                            input_nmse_db=10 * np.log10(nmse_in), s=time.time() - t0))
            print(f"{it:6d}  train {float(loss):.4f}  val NMSE {10*np.log10(nmse):6.2f} dB "
                  f"(entrada {10*np.log10(nmse_in):6.2f} dB)  {time.time()-t0:5.0f} s", flush=True)
    out = DATA / "models"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.data}_L{args.L_img}{args.tag}"
    path = out / f"{name}.pt"
    save_model(path, model, dict(L_img=args.L_img, M=M, scale=scale, data=args.data,
                                 steps=args.steps, dmrs_mask=mask, loss=args.loss,
                                 arch_name=args.arch, extras_flag=args.extras))
    pd.DataFrame(log).to_csv(ROOT / "results" / f"step7_train_{name}.csv", index=False)
    print("guardado", path)


if __name__ == "__main__":
    main()
