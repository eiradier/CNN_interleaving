"""Tests del paso 5 (estimador LS de referencia)."""
import numpy as np
import pytest
import torch

from cbi.chain import Link, set_seeds
from cbi.config import SimConfig
from cbi.estimation import ls_estimate, time_interp_weights
from cbi.latency import max_pilot_wait


def test_time_interp_weights():
    m = np.zeros(28, bool); m[[2, 11, 16, 25]] = True
    p, q, w = time_interp_weights(m)
    assert (p[5], q[5]) == (2, 11) and w[5] == pytest.approx(3 / 9)
    assert (p[13], q[13]) == (11, 16) and w[13] == pytest.approx(2 / 5)
    assert (p[0], q[0], w[0]) == (2, 2, 0)          # antes del primer DMRS: mantener
    assert (p[27], q[27], w[27]) == (25, 25, 0)     # después del último: mantener


def test_ls_exact_on_flat_static_noiseless():
    set_seeds(1)
    L = Link(SimConfig(channel_model="TDL-A", delay_spread_s=1e-10, time_varying=False,
                       n_slots=2, csi="ls"))
    fr = L.run_frame(2)
    h = ls_estimate(fr.y, L.dmrs, L.grid.dmrs_symbol_mask)
    err = (h - fr.h).abs().pow(2).mean() / fr.h.abs().pow(2).mean()
    assert err < 1e-4


@pytest.mark.parametrize("dmrs", [0, 1, 3])
def test_ls_mse_high_snr_static(dmrs):
    """Canal selectivo estático: sólo error de interpolación en frecuencia (pequeño)."""
    set_seeds(2)
    L = Link(SimConfig(channel_model="CDL-C", time_varying=False, n_slots=2, csi="ls",
                       dmrs_additional_position=dmrs))
    fr = L.run_frame(4)
    h = ls_estimate(fr.y, L.dmrs, L.grid.dmrs_symbol_mask)
    err = (h - fr.h).abs().pow(2).mean() / fr.h.abs().pow(2).mean()
    assert err < 3e-3


def test_more_dmrs_better_at_high_speed():
    set_seeds(3)
    mse = {}
    for dmrs in (0, 1, 3):
        L = Link(SimConfig(channel_model="CDL-C", speed_kmh=500, n_slots=3, csi="ls",
                           dmrs_additional_position=dmrs))
        fr = L.run_frame(4)
        h = ls_estimate(fr.y, L.dmrs, L.grid.dmrs_symbol_mask)[..., :28, :]
        mse[dmrs] = float((h - fr.h[..., :28, :]).abs().pow(2).mean())
    assert mse[3] < mse[1] < mse[0], mse


def test_max_pilot_wait_by_pattern():
    assert max_pilot_wait([2]) == 13
    assert max_pilot_wait([2, 11]) == 8
    assert max_pilot_wait([2, 5, 8, 11]) == 4
