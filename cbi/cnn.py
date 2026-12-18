"""CNN de estimación de canal (pasos 6-7): redes y estimador para la cadena.

Supuestos (no hay código de referencia de la Tabla IV; decisión del usuario:
"suposiciones razonables"):
  * SRCNN de 3 capas con kernels 2D 9x9, 5x5, 5x5 sobre el plano
    (símbolo OFDM, coeficiente DCT), 64 y 32 filtros (los del SRCNN original),
    ReLU, padding "same". Campo receptivo temporal R = 17 -> h = 8.
  * ResNet dilatada: bloques residuales con dos convoluciones 3x3 dilatadas
    (dilataciones 1, 2, 4, 8 en tiempo y frecuencia), salida residual.
  * Entrada [C, L_img, M]: LS en DMRS interpolado en frecuencia con retención de
    orden cero en tiempo (2 canales, real e imaginaria). Con ``extras``, tres
    canales más: indicador de símbolo DMRS, antigüedad del DMRS retenido
    (símbolos / 14) y SNR (dB / 30, supuesta conocida, como en el LMMSE ideal).
  * Salida: canal medio de cada símbolo [2, L_img, M].
  * Entrada y salida escaladas por un factor global ``scale``.

La latencia la fija el corte de la ventana (g = L_img - pos), no la red: las
convoluciones con padding "same" no ven nada fuera de la ventana.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .dataset import dct_basis, from_dct, hold_index, ls_freq, to_dct

N_EXTRA = 3


class SRCNN(nn.Module):
    """``residual=True``: la red predice la corrección sobre la entrada (y = x + f(x))."""

    def __init__(self, kernels=(9, 5, 5), channels=(64, 32), in_ch=2, residual=False):
        super().__init__()
        k1, k2, k3 = kernels
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c1, k1, padding=k1 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, k2, padding=k2 // 2), nn.ReLU(inplace=True),
            nn.Conv2d(c2, 2, k3, padding=k3 // 2))
        self.kernels = kernels
        self.residual = residual

    @property
    def receptive_field(self) -> int:
        return 1 + sum(k - 1 for k in self.kernels)

    def forward(self, x):
        y = self.net(x)
        return x[:, :2] + y if self.residual else y


class _ResBlock(nn.Module):
    def __init__(self, ch, d):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=d, dilation=d)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=d, dilation=d)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.c2(self.act(self.c1(x)))


class DilatedResNet(nn.Module):
    def __init__(self, in_ch=2, ch=64, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.blocks = nn.Sequential(*[_ResBlock(ch, d) for d in dilations])
        self.out = nn.Conv2d(ch, 2, 3, padding=1)
        self.dilations = tuple(dilations)
        self.residual = True

    @property
    def receptive_field(self) -> int:
        return 1 + 2 + 2 + sum(4 * d for d in self.dilations)

    def forward(self, x):
        return x[:, :2] + self.out(self.blocks(torch.relu(self.inp(x))))


def _conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net que solo reduce la resolución en el eje DCT (stride (1, 2)): con
    ventanas de 14 símbolos, reducir en tiempo perdería la resolución temporal
    que importa. Niveles: M -> M/2 -> M/4 -> M/8. Salida residual."""

    def __init__(self, in_ch=2, base=32, levels=3):
        super().__init__()
        ch = [base * 2 ** i for i in range(levels + 1)]
        self.enc = nn.ModuleList([_conv_block(in_ch, ch[0])] +
                                 [_conv_block(ch[i], ch[i + 1]) for i in range(levels)])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i], (1, 2), stride=(1, 2)) for i in range(levels)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], (1, 2), stride=(1, 2))
                                 for i in range(levels)])
        self.dec = nn.ModuleList([_conv_block(2 * ch[i], ch[i]) for i in range(levels)])
        self.out = nn.Conv2d(ch[0], 2, 1)
        self.base, self.levels = base, levels
        self.residual = True

    def forward(self, x):
        skips = []
        h = self.enc[0](x)
        for i in range(self.levels):
            skips.append(h)
            h = self.enc[i + 1](self.down[i](h))
        for i in reversed(range(self.levels)):
            h = self.dec[i](torch.cat([self.up[i](h), skips[i]], 1))
        return x[:, :2] + self.out(h)


def build_model(arch: str, extras: bool, residual: bool = False, **kw):
    in_ch = 2 + (N_EXTRA if extras else 0)
    if arch == "srcnn":
        return SRCNN(in_ch=in_ch, residual=residual, **kw)
    if arch == "resnet":
        return DilatedResNet(in_ch=in_ch, **kw)
    if arch == "unet":
        return UNet(in_ch=in_ch, **kw)
    raise ValueError(arch)


def hold_from_dmrs_rows(x_dmrs: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """x_dmrs [N, 2, nD, M], src [S] (índice de DMRS por símbolo, -1 = ninguno)
    -> [N, 2, S, M] con retención de orden cero (ceros antes del primer DMRS)."""
    idx = src.clamp(min=0)
    out = x_dmrs[:, :, idx, :]
    out[:, :, src < 0, :] = 0
    return out


def extra_planes(dmrs_mask: np.ndarray) -> torch.Tensor:
    """[2, S]: indicador de DMRS y antigüedad (símbolos desde el DMRS retenido)/14."""
    d = np.where(dmrs_mask)[0]
    S = len(dmrs_mask)
    age = np.full(S, 2.0)
    for l in range(S):
        prev = d[d <= l]
        if len(prev):
            age[l] = (l - prev[-1]) / 14.0
    return torch.as_tensor(np.stack([dmrs_mask.astype(np.float32), age]), dtype=torch.float32)


def add_extras(x: torch.Tensor, planes: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """x [N, 2, S, M], planes [2, S], snr_db [N] -> [N, 5, S, M]."""
    N, _, S, M = x.shape
    p = planes.to(x.device)[None, :, :, None].expand(N, -1, -1, M)
    s = (snr_db.to(x.device, x.dtype) / 30.0)[:, None, None, None].expand(N, 1, S, M)
    return torch.cat([x, p, s], 1)


def save_model(path, model, meta: dict):
    info = {"residual": model.residual}
    if isinstance(model, SRCNN):
        info.update(arch="srcnn", kernels=model.kernels, in_ch=model.net[0].in_channels,
                    channels=(model.net[0].out_channels, model.net[2].out_channels))
    elif isinstance(model, DilatedResNet):
        info.update(arch="resnet", ch=model.inp.out_channels, dilations=model.dilations,
                    in_ch=model.inp.in_channels)
    else:
        info.update(arch="unet", base=model.base, levels=model.levels,
                    in_ch=model.enc[0][0].in_channels)
    torch.save({"state": model.state_dict(), **info, **meta}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    in_ch = ck.get("in_ch", 2)
    arch = ck.get("arch", "srcnn")
    if arch == "srcnn":
        m = SRCNN(tuple(ck["kernels"]), tuple(ck["channels"]), in_ch=in_ch,
                  residual=ck.get("residual", False))
    elif arch == "resnet":
        m = DilatedResNet(in_ch=in_ch, ch=ck["ch"], dilations=tuple(ck["dilations"]))
    else:
        m = UNet(in_ch=in_ch, base=ck["base"], levels=ck["levels"])
    m = m.to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    ck["extras"] = in_ch > 2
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
        self.extras = bool(ck["extras"])
        if not 1 <= pos <= self.L:
            raise ValueError("pos en 1..L_img")
        self.pos = pos
        g = link.grid
        self.mask = g.dmrs_symbol_mask
        self.src = torch.as_tensor(hold_index(self.mask), device=self.device)
        self.planes = extra_planes(self.mask)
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
    def __call__(self, y: torch.Tensor, snr_db: float | torch.Tensor | None = None) -> torch.Tensor:
        """y [B, rx, S, K] -> H_est [B, rx, S, K]. ``snr_db`` es obligatoria si
        el modelo usa los canales extra."""
        Bt, R, S, K = y.shape
        hd = ls_freq(y.to(self.device), self.link.dmrs.to(self.device), self.mask)   # [B, R, nD, K]
        c = to_dct(hd, self.B)                                                        # [B, R, nD, M]
        x = torch.stack([c.real, c.imag], 2).reshape(Bt * R, 2, -1, self.M)
        x = hold_from_dmrs_rows(x, self.src) / self.scale                            # [BR, 2, S, M]
        if self.extras:
            if snr_db is None:
                raise ValueError("este modelo necesita snr_db")
            s = torch.as_tensor(snr_db, dtype=torch.float32).reshape(-1)
            s = s.expand(Bt).repeat_interleave(R) if s.numel() in (1, Bt) else s
            x = add_extras(x, self.planes, s)
        uniq = np.unique(self.starts)
        win = torch.stack([x[:, :, s:s + self.L, :] for s in uniq], 1)               # [BR, W, C, L, M]
        C = win.shape[2]
        out = self.model(win.reshape(-1, C, self.L, self.M)).reshape(Bt * R, len(uniq), 2, self.L, self.M)
        out = out * self.scale
        col = {s: i for i, s in enumerate(uniq)}
        est = torch.empty(Bt * R, 2, S, self.M, device=self.device)
        for l in range(S):
            s = self.starts[l]
            est[:, :, l, :] = out[:, col[s], :, l - s, :]
        H = from_dct(torch.complex(est[:, 0], est[:, 1]), self.B)                    # [BR, S, K]
        return H.reshape(Bt, R, S, K).to(y.device, y.dtype)
