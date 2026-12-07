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
