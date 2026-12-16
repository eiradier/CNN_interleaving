"""Tests del dataset de la CNN (paso 6)."""
import numpy as np
import torch

from cbi.chain import Link, set_seeds
from cbi.config import SimConfig
from cbi.dataset import dct_basis, from_dct, hold_fill, hold_index, ls_freq, to_dct
from cbi.estimation import ls_estimate


def test_hold_fill_never_uses_future():
    m = np.zeros(28, bool); m[[2, 5, 8, 11, 16, 19, 22, 25]] = True
    src = hold_index(m)
    d = np.where(m)[0]
    for l in range(28):
        if src[l] >= 0:
            assert d[src[l]] <= l                         # el DMRS usado es pasado o el propio símbolo
            assert not any((d > d[src[l]]) & (d <= l))    # y es el último disponible
        else:
            assert l < d[0]
    h = torch.arange(len(d), dtype=torch.float32)[:, None].repeat(1, 3)
    out, first = hold_fill(h, m)
    assert first == 2 and torch.all(out[:2] == 0) and torch.all(out[6:8, 0] == 1)


def test_dct_roundtrip_and_orthonormal():
    B = dct_basis(612, 612)
    assert torch.allclose(B.T @ B, torch.eye(612), atol=1e-4)
    H = torch.randn(3, 612, dtype=torch.complex64)
    assert torch.allclose(from_dct(to_dct(H, B), B), H, atol=1e-4)


def test_dct_truncation_floor_cdl():
    """Con 64 coeficientes, el error de truncar el canal real es < -40 dB."""
    set_seeds(3)
    for model in ("CDL-A", "CDL-C", "CDL-D"):
        L = Link(SimConfig(channel_model=model, speed_kmh=500, n_slots=1, dmrs_additional_position=3))
        H = L.run_frame(4).h
        B = dct_basis(H.shape[-1], 64)
        e = (from_dct(to_dct(H, B), B) - H).abs().pow(2).mean() / H.abs().pow(2).mean()
        assert 10 * torch.log10(e) < -40, model


def test_ls_freq_matches_ls_estimate_on_dmrs_symbols():
    set_seeds(4)
    L = Link(SimConfig(channel_model="CDL-C", speed_kmh=120, n_slots=2, dmrs_additional_position=1))
    fr = L.run_frame(2)
    d = np.where(L.grid.dmrs_symbol_mask)[0]
    a = ls_freq(fr.y, L.dmrs, L.grid.dmrs_symbol_mask)
    b = ls_estimate(fr.y, L.dmrs, L.grid.dmrs_symbol_mask)[..., d, :]
    assert torch.allclose(a, b, atol=1e-5)
