"""Tests del estimador CNN (pasos 6-7)."""
import numpy as np
import pytest
import torch

from cbi.chain import Link, set_seeds
from cbi.cnn import SRCNN, CNNEstimator, DilatedResNet, build_model, save_model
from cbi.config import SimConfig


def test_srcnn_table_iv_receptive_field():
    m = SRCNN()
    assert m.receptive_field == 17
    x = torch.randn(2, 2, 14, 64)
    assert m(x).shape == x.shape            # padding "same"


def test_resnet_shapes_and_extras():
    m = build_model("resnet", extras=True)
    x = torch.randn(2, 5, 14, 64)
    assert m(x).shape == (2, 2, 14, 64)
    assert isinstance(m, DilatedResNet) and m.receptive_field > 28   # ve toda la ventana


@pytest.mark.parametrize("arch,extras", [("srcnn", False), ("resnet", True)])
@pytest.mark.parametrize("g", [0, 3, 8])
@pytest.mark.parametrize("dmrs", [1, 3])
def test_cnn_estimator_uses_only_g_future_symbols(tmp_path, arch, extras, g, dmrs):
    """La estimación del símbolo l no cambia si se alteran símbolos > l + g,
    y sí puede cambiar si se altera un símbolo DMRS dentro de [l, l + g]."""
    torch.manual_seed(0)
    set_seeds(1)
    L = Link(SimConfig(channel_model="CDL-C", speed_kmh=350, n_slots=4, dmrs_additional_position=dmrs))
    path = tmp_path / "m.pt"
    save_model(path, build_model(arch, extras), dict(L_img=14, M=64, scale=1.0))
    E = CNNEstimator(L, path, pos=14 - g, device="cpu")
    assert E.g == g
    fr = L.run_frame(1)
    h0 = E(fr.y, snr_db=10.0)
    d = np.where(L.grid.dmrs_symbol_mask)[0]
    for l in (20, 27, 33):
        assert E.valid[l]
        y2 = fr.y.clone()
        y2[..., l + g + 1:, :] += 5.0
        assert torch.allclose(E(y2, snr_db=10.0)[..., l, :], h0[..., l, :], atol=1e-5)
        inside = d[(d >= l) & (d <= l + g)]
        if len(inside):
            y3 = fr.y.clone()
            y3[..., inside[-1], :] += 5.0
            assert not torch.allclose(E(y3, snr_db=10.0)[..., l, :], h0[..., l, :], atol=1e-5)
