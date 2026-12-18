"""Configuración única de la simulación (dataclass + carga desde YAML).

Todos los scripts parten de ``SimConfig`` y, opcionalmente, de un YAML que
sobrescribe campos (``load_config``). Nada se configura fuera de aquí.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class SimConfig:
    # --- Reproducibilidad ---
    seed: int = 1234

    # --- Portadora y numerología ---
    carrier_frequency_hz: float = 7e9
    subcarrier_spacing_hz: float = 30e3
    n_prb: int = 51                       # 51 (20 MHz) o 273 (100 MHz) a 30 kHz
    fft_size: Optional[int] = None        # None -> potencia de 2 >= 12*n_prb/0.8 (1024 / 4096)

    # --- PDSCH ---
    mcs_index: int = 4                    # Tabla MCS 1 (64QAM) de TS 38.214
    mcs_table: int = 1
    n_rnti: int = 1
    n_id: int = 1                         # scrambling ID de datos y de DMRS
    dmrs_additional_position: int = 1     # 0: solo front-loaded {2}; 1: {2,11}; 3: {2,5,8,11}
    dmrs_type_a_position: int = 2
    # Tipo 1, una capa, puerto 1000, 2 grupos CDM sin datos -> los símbolos DMRS
    # no llevan datos y la DMRS va con +3 dB (TS 38.214 Tabla 4.1-1).
    n_rx: int = 1

    # --- Trama simulada ---
    n_slots: int = 1                      # slots por trama (cada slot lleva un TB)
    guard_slots: int = 0                  # últimos slots de la trama que no cuentan en el BLER
                                          # (con LS: dan el DMRS siguiente para interpolar)
    lead_guard_slots: int = 0             # primeros slots que no cuentan (con CNN: dan el pasado
                                          # que necesita la ventana)

    # --- Mapeo de símbolos a RE de datos ---
    mapping: str = "freq_first"           # freq_first | time_first | time_first_fi | random
    interleaver_depth: Optional[int] = None  # P en símbolos OFDM; None -> toda la trama
    mapping_seed: int = 7
    interleaver_window: str = "cb_groups"  # cb_groups (CB enteros por ventana) | symbols

    # --- Canal ---
    channel_model: str = "awgn"           # awgn | TDL-A | TDL-C | CDL-A | CDL-C | CDL-D
    delay_spread_s: float = 100e-9
    speed_kmh: float = 0.0
    time_varying: bool = True             # False -> canal estático (Doppler 0, misma realización)
    channel_chunk: int = 4                # tramas por llamada al generador de canal (memoria)

    # --- Receptor ---
    csi: str = "perfect"                  # perfect | ls | lmmse (estadísticas ideales) | lmmse_robust | cnn
    lmmse_future_dmrs: int = 1            # DMRS futuros que usa el LMMSE (1 = misma latencia que LS)
    lmmse_doppler_scale: float = 1.0      # LMMSE robusto: Doppler supuesto = escala x Doppler real
    cnn_model: str = ""                   # nombre en ~/cbi_data/models (sin .pt) o ruta
    cnn_g: int = 0                        # símbolos futuros que ve la CNN (pos = L_img - g)
    demapping_method: str = "app"
    ldpc_iterations: int = 20
    ldpc_decoder: str = "fast"            # fast (BP numba, CPU) | sionna (BP de Sionna, mejor en GPU)

    # --- Monte Carlo ---
    snr_db: List[float] = field(default_factory=lambda: [0.0, 1.0, 2.0])
    batch_size: int = 32                  # tramas por lote
    max_batches: int = 50
    target_cb_errors: int = 200
    device: str = "cpu"

    # ------------------------------------------------------------------
    def __post_init__(self):
        # Sionna crea sus tensores en su dispositivo por defecto (cuda:0 si hay
        # GPU), no en el de la configuración. Se alinean para que toda la cadena
        # use ``device`` (si no, en máquinas con GPU falla la conversión a numpy).
        import sionna.phy
        if sionna.phy.config.device != self.device:
            sionna.phy.config.device = self.device

    def replace(self, **kw) -> "SimConfig":
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_config(path: Optional[str | Path] = None, **overrides) -> SimConfig:
    """Carga ``SimConfig`` con los valores del YAML ``path`` y ``overrides``."""
    data = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update(overrides)
    known = {f.name for f in dataclasses.fields(SimConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Campos desconocidos en la configuración: {sorted(unknown)}")
    # PyYAML (YAML 1.1) lee '7.0e9' como cadena: convertir según el tipo del campo
    types = {f.name: f.type for f in dataclasses.fields(SimConfig)}
    for k, v in data.items():
        if isinstance(v, str) and types[k] in ("float", "Optional[float]"):
            data[k] = float(v)
    return SimConfig(**data)
