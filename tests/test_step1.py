"""Tests del paso 1 (cadena sin CNN). Ejecutar: pytest -q tests/test_step1.py"""
import numpy as np
import pytest
import torch

from cbi.chain import Link, set_seeds
from cbi.codec import DlschCodec
from cbi.config import SimConfig
from cbi.mapping import VARIANTS, build_order, demap_symbols, map_symbols
from cbi.nr import PdschGrid, cp_lengths


# ----------------------------------------------------------------- mapeo
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("depth", [None, 7, 10, 14, 28])
@pytest.mark.parametrize("dmrs", [0, 1, 3])
def test_mapping_roundtrip_identity(variant, depth, dmrs):
    g = PdschGrid(SimConfig(n_slots=3, dmrs_additional_position=dmrs))
    l, k = g.data_re
    order = build_order(l, k, variant, depth, seed=3, n_freq_groups=4, window_mode="symbols")
    x = np.random.default_rng(0).standard_normal(len(l))
    assert np.array_equal(demap_symbols(map_symbols(x, order), order), x)
    xt = torch.as_tensor(x)
    assert torch.equal(demap_symbols(map_symbols(xt, order), order), xt)


@pytest.mark.parametrize("variant", ["time_first", "time_first_fi", "random"])
@pytest.mark.parametrize("depth", [7, 10, 14])
def test_mapping_stays_in_window(variant, depth):
    """Ningún símbolo sale de la ventana de P símbolos en la que lo pondría FF."""
    g = PdschGrid(SimConfig(n_slots=2))
    l, k = g.data_re
    order = build_order(l, k, variant, depth, seed=1, n_freq_groups=3, window_mode="symbols")
    assert np.array_equal(l[order] // depth, l // depth)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("depth", [None, 5, 7, 14, 28])
def test_mapping_cb_groups_roundtrip_and_windows(variant, depth):
    """Modo cb_groups: identidad y cada CB queda dentro de su ventana."""
    from cbi.mapping import cb_group_windows
    L = Link(SimConfig(n_prb=51, mcs_index=20, n_slots=2, mapping=variant,
                       interleaver_depth=depth))
    x = np.arange(L.grid.n_data_re, dtype=float)
    assert np.array_equal(demap_symbols(map_symbols(x, L.order), L.order), x)
    win, _ = cb_group_windows(L.re_l, L.cb_edges, depth)
    assert np.array_equal(win[L.order], win)          # nadie sale de su ventana
    for r in range(len(L.cb_edges) - 1):              # un CB, una ventana
        assert len(np.unique(win[L.cb_edges[r]:L.cb_edges[r + 1]])) == 1


def test_time_first_order():
    g = PdschGrid(SimConfig(n_slots=1))
    l, k = g.data_re
    order = build_order(l, k, "time_first", None, window_mode="symbols")
    # los primeros símbolos van a la subportadora 0 en todos los símbolos de datos
    data_syms = [s for s in range(14) if s not in (2, 11)]
    assert list(l[order[:12]]) == data_syms and set(k[order[:12]]) == {0}
    assert k[order[12]] == 1


def test_freq_first_matches_ts38211_via_sionna():
    """Frequency-first = orden de TS 38.211 §7.3.1.5 / §6.3.1.6. Referencia
    independiente: ResourceGridMapper de Sionna con la misma DMRS (PUSCH sin
    transform precoding mapea igual: primero k, luego l)."""
    from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter
    from sionna.phy.ofdm import ResourceGridMapper
    for add_pos in (0, 1, 3):
        c = PUSCHConfig()
        c.carrier.n_size_grid = 51
        c.carrier.subcarrier_spacing = 30
        c.dmrs.additional_position = add_pos
        c.dmrs.num_cdm_groups_without_data = 2
        rg = PUSCHTransmitter(c, output_domain="freq").resource_grid
        n = int(rg.num_data_symbols)
        vals = (torch.arange(n) + 1).to(torch.complex64).reshape(1, 1, 1, n)
        ref = ResourceGridMapper(rg)(vals)[0, 0, 0].real.numpy()
        data_mask_ref = np.asarray(rg.pilot_pattern.mask)[0, 0] == 0

        g = PdschGrid(SimConfig(n_prb=51, dmrs_additional_position=add_pos))
        l, k = g.data_re
        assert len(l) == n
        mine = np.zeros((14, g.n_sc))
        mine[l, k] = map_symbols(np.arange(n) + 1.0, build_order(l, k, "freq_first", window_mode="symbols"))
        assert np.array_equal(mine != 0, data_mask_ref)
        assert np.array_equal(mine[data_mask_ref], ref[data_mask_ref])


# ----------------------------------------------------- parámetros NR
@pytest.mark.parametrize("n_prb,mcs,tbs,ncb", [
    (51, 4, 4352, 1), (51, 13, 14088, 2), (51, 20, 24576, 3),
    (273, 4, 23568, 3), (273, 13, 75792, 9), (273, 20, 131176, 16)])
def test_tbs_and_segmentation(n_prb, mcs, tbs, ncb):
    """TBS y nº de CB (2 símbolos DMRS sin datos). Los dos primeros casos están
    calculados a mano con TS 38.214 §5.1.3.2 / TS 38.212 §5.2.2."""
    p = PdschGrid(SimConfig(n_prb=n_prb, mcs_index=mcs)).tb_params
    assert (p["tbs"], p["num_cb"]) == (tbs, ncb)


def test_cp_lengths_slot_duration():
    for fft in (1024, 4096):
        cp = cp_lengths(fft, 1, 2)
        assert (14 * fft + cp[:14].sum()) == fft * 15  # 0,5 ms a fft*30 kHz
        assert cp[0] > cp[1] and cp[14] == cp[0]


def test_dmrs_power_and_positions():
    g = PdschGrid(SimConfig(dmrs_additional_position=1))
    d = g.dmrs_values()
    assert set(np.where(np.abs(d).sum(1) > 0)[0]) == {2, 11}
    assert np.allclose(np.abs(d[2, 0::2]) ** 2, 2.0) and np.all(d[2, 1::2] == 0)


# ------------------------------------------------------------ codec
@pytest.mark.parametrize("n_prb,mcs", [(51, 13), (51, 20)])
def test_codec_bit_exact_vs_sionna_tbencoder(n_prb, mcs):
    from sionna.phy.nr import TBEncoder
    g = PdschGrid(SimConfig(n_prb=n_prb, mcs_index=mcs))
    p = g.tb_params
    mine = DlschCodec(p["tbs"], p["cb_size"], p["num_cb"], p["cw_lengths"], p["qm"],
                      p["target_rate"], 1, 1)
    assert not mine.repetition
    ref = TBEncoder(p["tbs"], p["num_coded_bits"], p["target_rate"], p["qm"],
                    n_rnti=1, n_id=1, channel_type="PDSCH")
    u = torch.randint(0, 2, (3, p["tbs"])).float()
    assert torch.equal(mine.encode(u), ref(u))


@pytest.mark.parametrize("n_prb,mcs,dmrs", [(51, 4, 1), (51, 13, 1), (51, 4, 3)])
def test_codec_noiseless_decoding(n_prb, mcs, dmrs):
    """(51, 4, pos3): TBS <= 3824 -> BG2 con buffer completo (rate < 1/5 con fillers)."""
    p = PdschGrid(SimConfig(n_prb=n_prb, mcs_index=mcs, dmrs_additional_position=dmrs)).tb_params
    c = DlschCodec(p["tbs"], p["cb_size"], p["num_cb"], p["cw_lengths"], p["qm"],
                   p["target_rate"])
    u = torch.randint(0, 2, (2, p["tbs"])).float()
    llr = 20.0 * (2 * c.encode(u) - 1)       # LLR = log p(1)/p(0)
    assert torch.equal(c.decode_cbs(llr), c.cb_info(u))
    if (mcs, dmrs) == (4, 1):
        assert c.repetition and c.bg == "bg1"  # QPSK R=0,30 necesita repetición
    if dmrs == 3:
        assert c.bg == "bg2"


# ------------------------------------------------------------ canal
def test_mean_symbol_channel_static_has_no_ici():
    """Con canal estático, Y = H X salvo un residuo despreciable (sin ICI)."""
    set_seeds(5)
    for model in ("TDL-C", "CDL-C"):
        L = Link(SimConfig(channel_model=model, time_varying=False, n_slots=1))
        fr = L.run_frame(2)
        p_sig = (fr.h.abs() ** 2).mean()
        assert (fr.ici_var.mean() / p_sig) < 1e-4


def test_ici_grows_with_speed():
    set_seeds(6)
    ici = []
    for v in (120, 500, 1000):
        L = Link(SimConfig(channel_model="TDL-A", speed_kmh=v, n_slots=1))
        ici.append(float(L.run_frame(8).ici_var.mean()))
    assert ici[0] < ici[1] < ici[2]
    # Jakes, aproximación de primer orden: P_ICI ~ (pi fD T)^2 / 6 (1000 km/h: ~ -11 dB)
    fdT = 1000 / 3.6 * 7e9 / 3e8 / 30e3
    assert 0.3 < ici[2] / ((np.pi * fdT) ** 2 / 6) < 3


# ------------------------------------------------------------ BLER
def test_fast_decoder_matches_sionna_decoder():
    """El BP numba (con parada anticipada) decide igual que el BP de Sionna."""
    from sionna.phy.mapping import Demapper, Mapper
    torch.manual_seed(3)
    p = PdschGrid(SimConfig(n_prb=51, mcs_index=13)).tb_params
    args = (p["tbs"], p["cb_size"], p["num_cb"], p["cw_lengths"], p["qm"], p["target_rate"])
    fast, ref = DlschCodec(*args, decoder="fast"), DlschCodec(*args, decoder="sionna")
    u = torch.randint(0, 2, (60, p["tbs"])).float()
    x = Mapper("qam", p["qm"])(fast.encode(u))
    no = 10 ** (-6.0 / 10)
    y = x + torch.complex(torch.randn_like(x.real), torch.randn_like(x.real)) * np.sqrt(no / 2)
    llr = Demapper("app", "qam", p["qm"])(y, no)
    truth = fast.cb_info(u)
    ef = (fast.decode_cbs(llr) != truth).any(-1)
    er = (ref.decode_cbs(llr) != truth).any(-1)
    assert 0 < int(er.sum()) < er.numel()      # punto en la caída de la curva
    assert torch.equal(ef, er)


def _bler(cfg, snr, n_frames, batch=50):
    L = Link(cfg)
    err = tot = 0
    for _ in range(n_frames // batch):
        e = L.receive(L.run_frame(batch), snr)
        err += int(e.sum()); tot += e.numel()
    return err / tot, tot


def _sionna_reference_bler(p, snr, n, batch=100):
    """Referencia independiente: TBEncoder/TBDecoder + QAM + AWGN de Sionna,
    sin rejilla ni OFDM. Devuelve el BLER de TB."""
    from sionna.phy.mapping import Demapper, Mapper
    from sionna.phy.nr import TBDecoder, TBEncoder
    enc = TBEncoder(p["tbs"], p["num_coded_bits"], p["target_rate"], p["qm"],
                    n_rnti=1, n_id=1, channel_type="PDSCH")
    dec = TBDecoder(enc, num_bp_iter=20)
    mp, dm = Mapper("qam", p["qm"]), Demapper("app", "qam", p["qm"])
    no = 10 ** (-snr / 10)
    err = 0
    for _ in range(n // batch):
        u = torch.randint(0, 2, (batch, p["tbs"])).float()
        x = mp(enc(u))
        w = torch.complex(torch.randn_like(x.real), torch.randn_like(x.real)) * np.sqrt(no / 2)
        _, crc = dec(dm(x + w, no))
        err += int((~crc).sum())
    return err / n


def test_awgn_bler_matches_sionna_reference():
    set_seeds(11)
    cfg = SimConfig(n_prb=51, mcs_index=13, channel_model="awgn", n_slots=1)
    p = PdschGrid(cfg).tb_params
    n = 500
    for snr in (5.9, 6.1):
        L = Link(cfg)
        tb_err = 0
        for _ in range(n // 100):
            tb_err += int(L.receive(L.run_frame(100), snr).any(-1).sum())
        mine = tb_err / n
        ref = _sionna_reference_bler(p, snr, n)
        sd = np.sqrt(max(ref * (1 - ref), 0.01) * 2 / n)
        assert abs(mine - ref) < 4 * sd, (snr, mine, ref)


@pytest.mark.parametrize("channel", ["awgn", "flat_static"])
def test_static_channel_bler_equal_for_mappings(channel):
    """Canal estático y plano: el BLER no depende del mapeo (dentro de 4 sigma)."""
    kw = dict(n_prb=51, mcs_index=13, n_slots=2, interleaver_depth=14)
    if channel == "flat_static":
        kw.update(channel_model="TDL-A", delay_spread_s=1e-10, time_varying=False)
        snr = 12.0
    else:
        kw.update(channel_model="awgn")
        snr = 6.0
    res = {}
    for m in ("freq_first", "time_first", "time_first_fi", "random"):
        set_seeds(21)
        res[m] = _bler(SimConfig(mapping=m, **kw), snr, 400)
    b = np.array([v[0] for v in res.values()])
    n = res["freq_first"][1]
    sd = np.sqrt(max(b.mean() * (1 - b.mean()), 0.01) * 2 / n)
    assert 0.02 < b.mean() < 0.98, res          # punto informativo
    assert (b.max() - b.min()) < 4 * sd, res


def test_path_channel_matches_sionna_taps_and_bruteforce():
    """El canal por trayectos coincide con cir_to_time_channel + ApplyTimeChannel
    de Sionna (que converge a él al ampliar la sinc) y con la convolución exacta."""
    from sionna.phy.channel import (ApplyTimeChannel, cir_to_time_channel,
                                    time_lag_discrete_time_channel)
    set_seeds(2)
    cfg = SimConfig(channel_model="CDL-C", speed_kmh=1000, n_slots=1)
    L = Link(cfg)
    g, ch = L.grid, L.channel
    _, _, x = L.transmit(1)
    xf = torch.zeros(1, g.n_symbols, g.fft_size, dtype=x.dtype)
    xf[..., g.first_sc:g.first_sc + g.n_sc] = x
    xt = L.mod(xf)
    ns = g.num_time_samples
    lmin, lmax = time_lag_discrete_time_channel(ch.fs, 13 * cfg.delay_spread_s)
    lmin, lmax = lmin - 200, lmax + 200
    ltot = lmax - lmin + 1
    a, tau = ch.model(1, ns + ltot, ch.fs)
    h = cir_to_time_channel(ch.fs, a[..., :ns + ltot - 1], tau, lmin, lmax)
    y_ref = ApplyTimeChannel(ns, ltot)(xt[:, None, None, :], h)[0, 0, 0, -lmin:-lmin + ns]
    real = (a[:, 0, :, 0, 0, :, -lmin:-lmin + ns], tau[:, 0, 0])
    y = ch.propagate(xt, real)[0, 0]
    sl = slice(2000, ns - 2000)
    rel = ((y[sl] - y_ref[sl]).abs() ** 2).mean() / (y[sl].abs() ** 2).mean()
    assert 10 * torch.log10(rel) < -50
    # convolución exacta (sinc completa) en algunas muestras
    an, tn, xn = real[0][0, 0].numpy(), real[1][0].numpy(), xt[0].numpy().astype(complex)
    m = np.arange(ns)
    for n in (500, 7000, 14000):
        ref = sum(an[p, n] * np.sum(xn * np.sinc(n - m - tn[p] * ch.fs)) for p in range(len(tn)))
        assert abs(ref - y[n].item()) < 1e-2 * max(abs(ref), 1e-3)   # float32
