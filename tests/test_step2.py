"""Tests del paso 2 (modelo de latencia)."""
import pytest

from cbi.latency import (block_mode, future_horizon, latency_model, pilot_wait,
                         receptive_field, sliding)


@pytest.mark.parametrize("L_img,L_C,max_w,mean_w", [
    (14, 14, 0, 0), (7, 14, 0, 0), (14, 7, 7, 3.5),
    (14, 10, 12, 6), (10, 14, 8, 4), (14, 2, 12, 6)])
def test_block_mode(L_img, L_C, max_w, mean_w):
    b = block_mode(L_img, L_C)
    assert b.max_wait == max_w and b.mean_wait == pytest.approx(mean_w)


def test_table_iv_network():
    R = receptive_field([9, 5, 5])
    assert R == 17 and future_horizon(R) == 8


@pytest.mark.parametrize("pos,g,Pmax", [(14, 0, 10), (11, 3, 7), (7, 7, 3), (6, 8, 2)])
def test_table_iv_sliding(pos, g, Pmax):
    s = sliding(L_C=2, L_img=14, pos=pos, P=2, h=8)
    assert s.D0 == 10 and s.g == g and s.P_max_no_cost == Pmax
    assert sliding(2, 14, pos, Pmax, 8).no_cost
    assert not sliding(2, 14, pos, Pmax + 1, 8).no_cost


def test_pilot_wait():
    assert [pilot_wait(s, [2, 11]) for s in (0, 2, 3, 10, 11, 12, 13)] == [2, 0, 8, 1, 0, 4, 3]
    assert pilot_wait(3, [2]) == 13
    assert pilot_wait(9, [2, 5, 8, 11]) == 2


def test_pilot_constraint_raises_g():
    r = latency_model(L_C=2, L_img=14, pos=14, P=2, h=8, dmrs_symbols=[2, 11], symbol=3)
    assert r["g"] == 8 and r["g_pilot"] == 8 and r["D"] == 10


def test_block_mode_in_interface():
    r = latency_model(10, 14, 14, 10, 8, mode="block")
    assert r["block_max_wait"] == 12 and r["block_mean_wait"] == 6


# ------------------------------------------------- latencia medida en la cadena
import numpy as np

from cbi.chain import Link
from cbi.config import SimConfig
from cbi.latency import sliding
from cbi.latency_measure import measured_latency


def _link(**kw):
    base = dict(n_prb=51, mcs_index=20, n_slots=2, channel_model="awgn",
                dmrs_additional_position=0)
    base.update(kw)
    return Link(SimConfig(**base))


def test_measured_latency_freq_first_equals_span_plus_g():
    """Sin interleaving: D = (símbolos que ocupa el CB) + g = L_C + g."""
    for g in (0, 3, 8):
        df = measured_latency(_link(mapping="freq_first"), g)
        assert (df.D == df.span + g).all()


@pytest.mark.parametrize("P", [7, 10, 14, 28])
@pytest.mark.parametrize("mapping", ["time_first", "time_first_fi", "random"])
@pytest.mark.parametrize("mcs,n_prb", [(20, 51), (13, 51), (13, 273)])
def test_measured_latency_interleaved_le_P_plus_g(P, mapping, mcs, n_prb):
    """Modo cb_groups: cada CB es decodificable en D <= P_eff + g <= P + g, y
    el CB que ocupa el último símbolo de su ventana alcanza D = P_eff + g."""
    for g in (0, 4):
        link = _link(mapping=mapping, interleaver_depth=P, mcs_index=mcs, n_prb=n_prb)
        df = measured_latency(link, g)
        assert (df.P_eff <= P).all() or (df.P_eff == df.span).all()
        assert (df.D <= df.P_eff + g).all()
        for t, grp in df.groupby("t_ready"):
            assert grp.D.max() == grp.P_eff.iloc[0] + g


def test_symbol_windows_can_split_codeblocks():
    """Modo symbols con P no múltiplo de L_C: algún CB supera P + g (motivo
    de usar cb_groups por defecto)."""
    link = _link(mapping="time_first", interleaver_depth=7, interleaver_window="symbols")
    df = measured_latency(link, 0)
    assert df.D.max() > 7


@pytest.mark.parametrize("pos,g,Pmax", [(14, 0, 10), (11, 3, 7), (7, 7, 3), (6, 8, 2)])
def test_measured_matches_model_table_iv(pos, g, Pmax):
    """Tabla IV (L_C = 2, h = 8, D0 = 10). CB de ~2 símbolos: 100 MHz, 64QAM
    (16 CB/slot, ~0,8 símbolos por CB -> grupos de CB). Con P = P_max sin
    coste del modelo, la latencia medida no supera D0 = 10."""
    m = sliding(2, 14, pos, 2, 8)
    assert (m.g, m.P_max_no_cost) == (g, Pmax)
    lk = _link(mapping="time_first", interleaver_depth=Pmax, n_prb=273, mcs_index=20)
    d = measured_latency(lk, m.g)
    ff = measured_latency(_link(mapping="freq_first", n_prb=273, mcs_index=20), 0)
    # Un CB partido por un símbolo DMRS ocupa más tiempo que su L_C nominal:
    # su latencia sin interleaving ya es span + g. El interleaving no añade nada:
    ok = d.D <= np.maximum(m.D0, ff.span + m.g)
    assert ok.all()
    # y en los CB sin DMRS en medio se cumple exactamente el modelo
    assert (d.D[ff.span <= 2] <= m.D0).all()
