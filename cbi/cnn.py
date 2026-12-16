"""CNN de estimación de canal (pasos 6-7): SRCNN y estimador para la cadena.

Supuestos (no hay código de referencia de la Tabla IV; decisión del usuario:
"suposiciones razonables"):
  * SRCNN de 3 capas con kernels 2D 9x9, 5x5, 5x5 sobre el plano
    (símbolo OFDM, coeficiente DCT), 64 y 32 filtros (los del SRCNN original),
    ReLU, padding "same". Campo receptivo temporal R = 17 -> h = 8.
  * Entrada [2, L_img, M]: LS en DMRS interpolado en frecuencia con retención de
    orden cero en tiempo (cbi/dataset.py); salida: canal medio de cada símbolo.
  * Entrada y salida escaladas por un factor global ``scale`` (desviación típica
    de la etiqueta en entrenamiento), guardado con el modelo.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .dataset import dct_basis, from_dct, hold_index, ls_freq, to_dct


class SRCNN(nn.Module):
    """``residual=True``: la red predice la corrección sobre la entrada (y = x + f(x))."""

    def __init__(self, kernels=(9, 5, 5), channels=(64, 32), in_ch=2, residual=False):
        super().__init__()
        k1, k2, k3 = kernels
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c1, k1, padding=k1 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, k2, padding=k2 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(c2, in_ch, k3, padding=k3 // 2))
        self.kernels = kernels
        self.residual = residual

    @property
    def receptive_field(self) -> int:
        return 1 + sum(k - 1 for k in self.kernels)

    def forward(self, x):
        return x + self.net(x) if self.residual else self.net(x)


def hold_from_dmrs_rows(x_dmrs: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """x_dmrs [N, 2, nD, M], src [S] (índice de DMRS por símbolo, -1 = ninguno)
    -> [N, 2, S, M] con retención de orden cero (ceros antes del primer DMRS)."""
    idx = src.clamp(min=0)
    out = x_dmrs[:, :, idx, :]
    out[:, :, src < 0, :] = 0
    return out


def save_model(path, model: SRCNN, meta: dict):
    torch.save({"state": model.state_dict(), "kernels": model.kernels, "residual": model.residual,
                "channels": (model.net[0].out_channels, model.net[2].out_channels), **meta}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SRCNN(tuple(ck["kernels"]), tuple(ck["channels"]), residual=ck.get("residual", False)).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


class CNNEstimator:
    """Estimador de canal para la cadena: cada símbolo l se estima con la ventana
    [l - pos + 1, l - pos + L_img] (pos de 1 a L_img), así que ve exactamente
    g = L_img - pos símbolos futuros. Si la ventana se sale de la trama se
    desplaza hacia dentro; los símbolos afectados se marcan en ``valid`` (no
    respetan la latencia nominal y no deben contarse)."""

    def __init__(self, link, model_path: str, pos: int, device: str | None = None):
        self.link = link
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ck = load_model(model_path, self.device)
        self.L, self.M, self.scale = int(ck["L_img"]), int(ck["M"]), float(ck["scale"])
        if not 1 <= pos <= self.L:
            raise ValueError("pos en 1..L_img")
        self.pos = pos
        g = link.grid
        self.mask = g.dmrs_symbol_mask
        self.src = torch.as_tensor(hold_index(self.mask), device=self.device)
        self.B = dct_basis(g.n_sc, self.M, device=self.device)
        S = g.n_symbols
        first = int(np.where(self.mask)[0][0])
        starts = np.arange(S) - (pos - 1)
        self.starts = np.clip(starts, first, S - self.L)
        self.valid = starts == self.starts

    @property
    def g(self) -> int:
        return self.L - self.pos

    @torch.no_grad()
    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        """y [B, rx, S, K] -> H_est [B, rx, S, K]."""
        Bt, R, S, K = y.shape
        hd = ls_freq(y.to(self.device), self.link.dmrs.to(self.device), self.mask)   # [B, R, nD, K]
        c = to_dct(hd, self.B)                                                        # [B, R, nD, M]
        x = torch.stack([c.real, c.imag], 2).reshape(Bt * R, 2, -1, self.M)
        x = hold_from_dmrs_rows(x, self.src) / self.scale                            # [BR, 2, S, M]
        uniq = np.unique(self.starts)
        win = torch.stack([x[:, :, s:s + self.L, :] for s in uniq], 1)               # [BR, W, 2, L, M]
        out = self.model(win.reshape(-1, 2, self.L, self.M)).reshape(win.shape) * self.scale
        col = {s: i for i, s in enumerate(uniq)}
        est = torch.empty(Bt * R, 2, S, self.M, device=self.device)
        for l in range(S):
            s = self.starts[l]
            est[:, :, l, :] = out[:, col[s], :, l - s, :]
        H = from_dct(torch.complex(est[:, 0], est[:, 1]), self.B)                    # [BR, S, K]
        return H.reshape(Bt, R, S, K).to(y.device, y.dtype)
