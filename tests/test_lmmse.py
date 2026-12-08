"""Tests del estimador LMMSE (referencia clásica fuerte)."""
import numpy as np
import pytest
import torch

from cbi.chain import Link, set_seeds
from cbi.config import SimConfig
from cbi.estimation import ls_estimate
from cbi.lmmse import LMMSEEstimator


def _nmse(h, ref):
    return float(10 * torch.log10((h - ref).abs().pow(2).mean() / ref.abs().pow(2).mean()))


def _frame(v, dmrs, seed=5, model="CDL-C"):
    set_seeds(seed)
    L = Link(SimConfig(channel_model=model, speed_kmh=v, time_varying=v > 0, n_slots=3,
                       guard_slots=1, dmrs_additional_position=dmrs, mcs_index=13))
    return L, L.run_frame(6)


def test_stats_do_not_change_random_sequence():
    """Calcular las estadísticas ideales no altera las realizaciones de canal."""
    cfg = SimConfig(channel_model="CDL-C", speed_kmh=120, n_slots=1)
    set_seeds(1)
    L = Link(cfg)
    a = [L.channel.taps(1)[0] for _ in range(2)]
    set_seeds(1)
    L = Link(cfg)
    b1 = L.channel.taps(1)[0]
    LMMSEEstimator(L, "genie")
    b2 = L.channel.taps(1)[0]
    assert torch.equal(a[0], b1) and torch.equal(a[1], b2)


@pytest.mark.parametrize("v,dmrs", [(0, 1), (120, 1), (120, 3), (500, 3)])
@pytest.mark.parametrize("snr", [10, 20])
def test_genie_lmmse_not_worse_than_ls(v, dmrs, snr):
    L, fr = _frame(v, dmrs)
    no = 10 ** (-snr / 10)
    y = fr.y + torch.complex(torch.randn_like(fr.y.real), torch.randn_like(fr.y.real)) * np.sqrt(no / 2)
    s2 = no + float(fr.ici_var.mean())
    ref = fr.h[..., :28, :]
    e_ls = _nmse(ls_estimate(y, L.dmrs, L.grid.dmrs_symbol_mask)[..., :28, :], ref)
    e_lm = _nmse(LMMSEEstimator(L, "genie")(y, s2)[..., :28, :], ref)
    assert e_lm <= e_ls + 0.3, (e_lm, e_ls)


def test_lmmse_exact_flat_static_high_snr():
    set_seeds(2)
    L = Link(SimConfig(channel_model="TDL-A", delay_spread_s=1e-10, time_varying=False,
                       n_slots=2, dmrs_additional_position=1))
    fr = L.run_frame(2)
    h = LMMSEEstimator(L, "genie")(fr.y, 1e-6)
    assert _nmse(h, fr.h) < -40


@pytest.mark.parametrize("n_future", [1, 2])
def test_lmmse_uses_only_allowed_future_dmrs(n_future):
    """La estimación del símbolo l no depende de DMRS posteriores a los
    n_future siguientes (la latencia es la del modelo con g_piloto)."""
    L, fr = _frame(120, 1)
    E = LMMSEEstimator(L, "genie", n_future=n_future)
    h0 = E(fr.y, 0.01)
    d = E.d_syms
    for l in (3, 12, 20):
        later = d[d > l][n_future:]
        if not len(later):
            continue
        y2 = fr.y.clone()
        y2[..., later, :] += 10.0                      # perturbar DMRS no permitidos
        assert torch.allclose(E(y2, 0.01)[..., l, :], h0[..., l, :])
        allowed = d[d > l][:n_future]
        y3 = fr.y.clone()
        y3[..., allowed, :] += 10.0                    # los permitidos sí influyen
        assert not torch.allclose(E(y3, 0.01)[..., l, :], h0[..., l, :])


def test_robust_stats_shapes_and_normalization():
    L, _ = _frame(500, 3)
    E = LMMSEEstimator(L, "robust")
    assert E.Rf.shape == (L.grid.n_sc, L.grid.n_sc)
    assert abs(complex(E.rho[0]) - 1) < 1e-6 and abs(E.power - 1) < 1e-6
