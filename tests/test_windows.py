"""Ventanas de intercalado frente a los slots de guarda (corrección de dic. 2026).

Antes, las ventanas cb_groups se formaban desde el principio de la trama y,
con P = 28 y la CNN (guarda inicial) o con P = 21, una ventana podía mezclar
CB de un slot de guarda con CB de los slots que cuentan.
"""
import numpy as np
import pytest

from cbi.chain import Link
from cbi.config import load_config
from cbi.latency_measure import _window_of_re
from cbi.mapping import build_order, cb_group_windows, n_count_slots
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _link(P, lead, guard, mcs=13, mapping="time_first_fi"):
    nc = n_count_slots(P)
    cfg = load_config(ROOT / "config" / "base.yaml", n_prb=51, mcs_index=mcs, interleaver_depth=P,
                      n_slots=nc + lead + guard, lead_guard_slots=lead, guard_slots=guard,
                      mapping=mapping, channel_model="awgn", device="cpu")
    return Link(cfg)


def test_n_count_slots():
    assert [n_count_slots(p) for p in (7, 14, 21, 28, None)] == [2, 2, 3, 2, 2]


@pytest.mark.parametrize("mcs", [13, 22])
@pytest.mark.parametrize("P", [7, 14, 21, 28])
@pytest.mark.parametrize("lead,guard", [(0, 0), (0, 1), (1, 1)])
def test_no_window_mixes_guard_and_counted(P, lead, guard, mcs):
    lk = _link(P, lead, guard, mcs)
    ncb = lk.grid.tb_params["num_cb"]
    n_slots = lk.cfg.n_slots
    win = _window_of_re(lk)
    slot_of_cb = np.repeat(np.arange(n_slots), ncb)
    counted = (slot_of_cb >= lead) & (slot_of_cb < n_slots - guard)
    for w in np.unique(win):
        cbs = [r for r in range(len(lk.cb_edges) - 1) if win[lk.cb_edges[r]] == w]
        assert len(set(counted[cbs])) == 1, f"ventana {w} mezcla guarda y slots que cuentan"
        ext = lk.re_l[win == w].max() - lk.re_l[win == w].min() + 1
        assert len(cbs) == 1 or ext <= P
    # la permutación no saca ningún RE de su ventana
    sym = lk.re_l[lk.order]
    for r in range(len(lk.cb_edges) - 1):
        a, b = lk.cb_edges[r], lk.cb_edges[r + 1]
        w = win[a]
        lo, hi = lk.re_l[win == w].min(), lk.re_l[win == w].max()
        assert sym[a:b].min() >= lo and sym[a:b].max() <= hi


@pytest.mark.parametrize("P,lead,guard", [(14, 0, 1), (28, 0, 1), (7, 1, 1), (14, 1, 1),
                                          (14, 0, 0), (28, 0, 0)])
@pytest.mark.parametrize("mcs", [13, 22])
def test_unchanged_where_previous_results_are_valid(P, lead, guard, mcs):
    """Los casos ya simulados que se dan por buenos no cambian con la corrección."""
    lk = _link(P, lead, guard, mcs)
    old = build_order(lk.re_l, lk.re_k, "time_first_fi", P, cb_edges=lk.cb_edges)
    assert np.array_equal(old, lk.order)


def test_cnn_p28_used_to_mix_lead_slot():
    lk = _link(28, 1, 1)
    old_win = cb_group_windows(lk.re_l, lk.cb_edges, 28)[0]
    ncb = lk.grid.tb_params["num_cb"]
    assert old_win[lk.cb_edges[0]] == old_win[lk.cb_edges[ncb]]       # el fallo de antes
    new_win = _window_of_re(lk)
    assert new_win[lk.cb_edges[0]] != new_win[lk.cb_edges[ncb]]
