"""Codificación de canal DL-SCH (TS 38.212 §7.2) con decodificación por code block.

Reutiliza de Sionna: CRC (TB y CB), codificador/decodificador LDPC 5G, el
intercalador de bits de §5.4.2.2 y el scrambler PDSCH (§7.3.1.1 de 38.211).

Diferencia con ``sionna.phy.nr.TBEncoder``: Sionna no admite repetición en
el rate matching (E_r mayor que el circular buffer N_cb), que TS 38.212
§5.4.2.1 sí permite y que aparece con QPSK R=0,30 (BG1, E_r/N_cb ~ 1,09).
Aquí el circular buffer (rv0, sin LBRM) se lee de forma cíclica hasta E_r
bits; en recepción los LLR repetidos se suman. En los casos sin repetición
la salida es idéntica bit a bit a la de ``TBEncoder`` (test).
"""
from __future__ import annotations

import numpy as np
import torch

from sionna.phy.fec.crc import CRCEncoder
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.fec.scrambling import Descrambler, TB5GScrambler

from .ldpc_fast import FastLDPC5GDecoder


def select_bg(tbs: int, target_rate: float) -> str:
    """Base graph LDPC, TS 38.212 §7.2.2 (A = TBS, R = tasa objetivo del MCS)."""
    if tbs <= 292 or (tbs <= 3824 and target_rate <= 0.67) or target_rate <= 0.25:
        return "bg2"
    return "bg1"


class _BufferEncoder(LDPC5GEncoder):
    """LDPC5GEncoder sin la comprobación de tasa mínima: con n = N_cb sin
    fillers devuelve el circular buffer completo (rv0)."""

    def _sel_basegraph(self, k, r, bg_=None):
        return bg_


class DlschCodec:
    def __init__(self, tbs: int, cb_size: int, num_cb: int, cw_lengths: list[int],
                 qm: int, target_rate: float, n_rnti: int = 1, n_id: int = 1,
                 ldpc_iterations: int = 20, device: str = "cpu", decoder: str = "fast"):
        self.tbs, self.cb_size, self.num_cb, self.qm = tbs, cb_size, num_cb, qm
        self.E = np.asarray(cw_lengths, dtype=np.int64)
        assert len(self.E) == num_cb
        self.bg = select_bg(tbs, target_rate)
        self.tb_crc = CRCEncoder("CRC24A" if tbs > 3824 else "CRC16", k=tbs, device=device)
        self.cb_crc_len = 24 if num_cb > 1 else 0
        k_cb_info = cb_size - self.cb_crc_len
        self.cb_crc = CRCEncoder("CRC24B", k=k_cb_info, device=device) if num_cb > 1 else None
        # longitud del circular buffer comprimido (sin 2Z perforados ni fillers)
        # Sionna exige r >= 1/3 (BG1) o 1/5 (BG2) en el constructor; con fillers
        # el buffer completo queda justo por debajo. Se construye con n = 3k y
        # luego se fija la salida al buffer completo (el codificador calcula
        # siempre la palabra entera y sólo recorta a n).
        self.enc = _BufferEncoder(cb_size, 3 * cb_size, bg=self.bg, num_bits_per_symbol=None,
                                  device=device)
        self.n_buf = int(self.enc.n_cb_comp)
        self.enc._n = self.n_buf
        self.enc._coderate = cb_size / self.n_buf
        if decoder == "sionna":
            self.dec = LDPC5GDecoder(self.enc, num_iter=ldpc_iterations, hard_out=True,
                                     return_infobits=True, device=device)
        elif decoder == "fast":   # mismo BP flooding, numba + parada anticipada
            self.dec = FastLDPC5GDecoder(self.enc, ldpc_iterations, n_tx=int(self.E.max()))
        else:
            raise ValueError(decoder)
        self.scr = TB5GScrambler(n_rnti=n_rnti, n_id=n_id, binary=True, channel_type="PDSCH",
                                 codeword_index=0, device=device)
        self.descr = Descrambler(self.scr, binary=False, device=device)
        self.repetition = bool((self.E > self.n_buf).any())
        # índices de lectura del buffer + intercalador de bits, por CB
        self.read_idx = []
        for e in self.E:
            interl, _ = self.enc.generate_out_int(int(e), qm)
            self.read_idx.append(torch.as_tensor((np.arange(e) % self.n_buf)[interl],
                                                 device=device))
        self.edges = np.concatenate([[0], np.cumsum(self.E)])
        self.n_coded = int(self.E.sum())

    # ------------------------------------------------------------------
    def cb_info(self, u: torch.Tensor) -> torch.Tensor:
        """u [N, TBS] -> bits de entrada al LDPC por CB [N, C, K_cb]."""
        x = self.tb_crc(u).reshape(u.shape[0], self.num_cb, -1)
        return self.cb_crc(x) if self.cb_crc is not None else x

    def encode(self, u: torch.Tensor) -> torch.Tensor:
        """u [N, TBS] -> bits codificados y aleatorizados [N, G]."""
        buf = self.enc(self.cb_info(u))                      # [N, C, n_buf]
        e = torch.cat([buf[:, r, self.read_idx[r]] for r in range(self.num_cb)], -1)
        return self.scr(e[:, None, :])[:, 0]

    def decode_cbs(self, llr: torch.Tensor) -> torch.Tensor:
        """LLR [N, G] (convenio Sionna: log p(1)/p(0)) -> bits por CB [N, C, K_cb]."""
        x = self.descr(llr[:, None, :])[:, 0]
        bufs = []
        for r in range(self.num_cb):
            seg = x[:, self.edges[r]:self.edges[r + 1]]
            b = torch.zeros(x.shape[0], self.n_buf, dtype=x.dtype, device=x.device)
            b.index_add_(1, self.read_idx[r], seg)            # suma LLR repetidos
            bufs.append(b)
        return self.dec(torch.stack(bufs, 1)).to(llr.device)
