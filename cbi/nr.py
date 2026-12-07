"""Parámetros NR del PDSCH emulado: TBS, code blocks, rejilla, DMRS y CP.

Referencias: TS 38.211 §5.3.1 (CP), §7.4.1.1 (DMRS PDSCH), TS 38.214
§5.1.3 (MCS/TBS) y TS 38.212 §5.2.2 (segmentación en code blocks).
TBS y segmentación se delegan en Sionna (``calculate_tb_size``), que sigue
TS 38.214 §5.1.3.2; los tests comprueban casos calculados a mano.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from sionna.phy.nr import calculate_tb_size, decode_mcs_index, generate_prng_seq

from .config import SimConfig

N_SYMB_SLOT = 14


def dmrs_symbols(additional_position: int, type_a_position: int = 2) -> list[int]:
    """Símbolos DMRS para mapeo tipo A y duración 14 (TS 38.211 Tabla 7.4.1.1.2-3)."""
    l0 = type_a_position
    table = {0: [l0], 1: [l0, 11], 2: [l0, 7, 11], 3: [l0, 5, 8, 11]}
    return table[additional_position]


def cp_lengths(fft_size: int, mu: int, n_slots: int) -> np.ndarray:
    """Longitud del CP normal por símbolo (TS 38.211 §5.3.1), en muestras.

    N_CP = 144*k*2^-mu, más 16*k en l = 0 y l = 7*2^mu de cada medio subframe.
    Con mu = 1 el medio subframe es un slot: el símbolo 0 de cada slot es largo.
    """
    scale = fft_size / 2048
    normal = int(round(144 * scale))
    long_ = int(round((144 + 16 * 2**mu) * scale))
    sym_per_half_sf = 7 * 2**mu
    cps = []
    for s in range(n_slots):
        for l in range(N_SYMB_SLOT):
            g = s * N_SYMB_SLOT + l
            cps.append(long_ if g % sym_per_half_sf == 0 else normal)
    return np.array(cps, dtype=np.int64)


@dataclass
class PdschGrid:
    """Rejilla de una trama de ``n_slots`` slots con un TB por slot."""
    cfg: SimConfig

    # ----------------------------------------------------------- numerología
    @property
    def mu(self) -> int:
        return int(round(np.log2(self.cfg.subcarrier_spacing_hz / 15e3)))

    @property
    def n_sc(self) -> int:
        return 12 * self.cfg.n_prb

    @cached_property
    def fft_size(self) -> int:
        if self.cfg.fft_size is not None:
            return self.cfg.fft_size
        n = 128
        while n * 0.8 < self.n_sc:   # ocupación máxima ~80 %
            n *= 2
        return n

    @property
    def sample_rate(self) -> float:
        return self.fft_size * self.cfg.subcarrier_spacing_hz

    @property
    def n_symbols(self) -> int:
        return N_SYMB_SLOT * self.cfg.n_slots

    @cached_property
    def cp(self) -> np.ndarray:
        return cp_lengths(self.fft_size, self.mu, self.cfg.n_slots)

    @property
    def num_time_samples(self) -> int:
        return int(self.n_symbols * self.fft_size + self.cp.sum())

    @cached_property
    def symbol_start(self) -> np.ndarray:
        """Índice de muestra donde empieza la parte útil (tras el CP) de cada símbolo."""
        starts = np.cumsum(np.concatenate([[0], self.cp[:-1] + self.fft_size]))
        return starts + self.cp

    @property
    def first_sc(self) -> int:
        """Índice (en la rejilla centrada de tamaño fft) de la primera subportadora ocupada."""
        return (self.fft_size - self.n_sc) // 2

    # ----------------------------------------------------------------- DMRS
    @cached_property
    def dmrs_syms_slot(self) -> list[int]:
        return dmrs_symbols(self.cfg.dmrs_additional_position, self.cfg.dmrs_type_a_position)

    @cached_property
    def dmrs_symbol_mask(self) -> np.ndarray:
        """[n_symbols] True si el símbolo (global) lleva DMRS."""
        m = np.zeros(self.n_symbols, bool)
        for s in range(self.cfg.n_slots):
            m[s * N_SYMB_SLOT + np.array(self.dmrs_syms_slot)] = True
        return m

    @cached_property
    def dmrs_sc(self) -> np.ndarray:
        """Subportadoras DMRS tipo 1, puerto 1000 (Delta = 0): k = 4n + 2k'."""
        return np.arange(0, self.n_sc, 2)

    def dmrs_values(self) -> np.ndarray:
        """[n_symbols, n_sc] valores DMRS (0 fuera de la DMRS), con beta = sqrt(2).

        Secuencia de TS 38.211 §7.4.1.1.1 con n_SCID = 0 y lambda = 0:
        c_init = (2^17 (N_symb n_s + l + 1)(2 N_ID + 1) + 2 N_ID) mod 2^31.
        Se supone que el BWP empieza en el CRB 0.
        """
        grid = np.zeros((self.n_symbols, self.n_sc), np.complex64)
        n_id = self.cfg.n_id
        slots_per_frame = 10 * 2**self.mu
        n_pairs = len(self.dmrs_sc)
        for g in np.where(self.dmrs_symbol_mask)[0]:
            n_s = (g // N_SYMB_SLOT) % slots_per_frame
            l = g % N_SYMB_SLOT
            c_init = (2**17 * (N_SYMB_SLOT * n_s + l + 1) * (2 * n_id + 1) + 2 * n_id) % 2**31
            c = np.asarray(generate_prng_seq(2 * n_pairs, c_init)).astype(np.float64)
            r = ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2)
            grid[g, self.dmrs_sc] = np.sqrt(2) * r
        return grid

    # --------------------------------------------------------- RE de datos
    @cached_property
    def data_re(self) -> tuple[np.ndarray, np.ndarray]:
        """(l, k) de los RE de datos de la trama en orden canónico frequency-first
        (TS 38.211 §7.3.1.5: primero k creciente, luego l creciente).

        Con 2 grupos CDM sin datos, los símbolos DMRS no llevan datos.
        """
        ls, ks = [], []
        for g in range(self.n_symbols):
            if self.dmrs_symbol_mask[g]:
                continue
            ls.append(np.full(self.n_sc, g))
            ks.append(np.arange(self.n_sc))
        return np.concatenate(ls), np.concatenate(ks)

    @property
    def n_data_re(self) -> int:
        return len(self.data_re[0])

    @property
    def n_data_re_slot(self) -> int:
        return self.n_data_re // self.cfg.n_slots

    # --------------------------------------------------------------- MCS/TB
    @cached_property
    def mcs(self) -> tuple[int, float]:
        m, r = decode_mcs_index(self.cfg.mcs_index, table_index=self.cfg.mcs_table,
                                is_pusch=False)
        return int(m), float(r)

    @cached_property
    def tb_params(self) -> dict:
        """TBS y segmentación de un TB (un slot), TS 38.214 §5.1.3.2 / 38.212 §5.2.2."""
        qm, r = self.mcs
        n_dmrs_re_prb = 12 * len(self.dmrs_syms_slot)   # RE DMRS sin datos por PRB
        out = calculate_tb_size(modulation_order=qm, target_coderate=r,
                                num_prbs=self.cfg.n_prb, num_ofdm_symbols=N_SYMB_SLOT,
                                num_dmrs_per_prb=n_dmrs_re_prb)
        tbs, cbs, ncb, tbcrc, cbcrc, cwl = [np.asarray(o).reshape(-1) for o in out]
        ncb = int(ncb[0])
        cw = [int(x) for x in cwl[:ncb]]
        assert sum(cw) == self.n_data_re_slot * qm, "E_r no cubre los RE de datos del slot"
        return dict(tbs=int(tbs[0]), cb_size=int(cbs[0]), num_cb=ncb,
                    tb_crc=int(tbcrc[0]), cb_crc=int(cbcrc[0]), cw_lengths=cw,
                    num_coded_bits=self.n_data_re_slot * qm, qm=qm, target_rate=r)

    def cb_span_symbols(self) -> float:
        """L_C aproximado: símbolos de datos que ocupa un CB con frequency-first."""
        n_data_sym = N_SYMB_SLOT - len(self.dmrs_syms_slot)
        return n_data_sym / self.tb_params["num_cb"]
