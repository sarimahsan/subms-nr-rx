"""5G NR OFDM SIMO simulation configuration and Sionna builders."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class SimConfig:
    """Default 5G NR 30 kHz SCS, 14-symbol, 128-subcarrier, QPSK 1x2 SIMO uplink config."""

    # Channel
    carrier_frequency: float = 3.5e9
    delay_spread: float = 100e-9
    cdl_model: str = "C"
    speed: float = 10.0
    ebno_db_min: float = -5.0
    ebno_db_max: float = 10.0

    # OFDM waveform
    subcarrier_spacing: float = 30e3
    fft_size: int = 128
    num_ofdm_symbols: int = 14
    dc_null: bool = True
    num_guard_carriers: Tuple[int, int] = (5, 6)
    pilot_pattern: str = "kronecker"
    pilot_ofdm_symbol_indices: Tuple[int, ...] = (2, 11)
    pilot_seed: int = 42
    cyclic_prefix_length: int = 0

    # Modulation & coding
    num_bits_per_symbol: int = 2  # QPSK
    coderate: float = 0.5

    # Model & training defaults
    num_conv_channels: int = 128
    num_training_iterations: int = 30000
    training_batch_size: int = 128

    # Evaluation SNR grid
    ebno_db_eval_start: float = -5.0
    ebno_db_eval_stop: float = 10.0
    ebno_db_eval_step: float = 0.5

    @property
    def eval_ebno_dbs(self) -> np.ndarray:
        return np.arange(
            self.ebno_db_eval_start,
            self.ebno_db_eval_stop + 1e-9,
            self.ebno_db_eval_step,
        )


def build_sionna_components(cfg: SimConfig = SimConfig()):
    """Instantiate Sionna StreamManagement, ResourceGrid, antennas, and codeword sizes (k, n).

    Fixes Sionna's RNG to ``cfg.pilot_seed`` while constructing ``ResourceGrid`` so that
    ``KroneckerPilotPattern`` generates identical QPSK pilot symbols across training,
    ``extract_pilot_feats``, and evaluation (matching ``sionna.phy.config.seed = 42``),
    without perturbing the caller's RNG state.
    """
    import random

    import sionna.phy
    from sionna.phy.channel.tr38901 import Antenna, AntennaArray
    from sionna.phy.mimo import StreamManagement
    from sionna.phy.ofdm import ResourceGrid

    # Save caller RNG states before temporarily seeding Sionna for deterministic pilots
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    sionna_cfg = sionna.phy.config
    s_py_state = sionna_cfg.py_rng.getstate() if hasattr(sionna_cfg, "py_rng") else None
    s_np_state = (
        sionna_cfg.np_rng.bit_generator.state
        if hasattr(sionna_cfg, "np_rng") and hasattr(sionna_cfg.np_rng, "bit_generator")
        else None
    )
    s_torch_state = (
        sionna_cfg.torch_rng.get_state()
        if hasattr(sionna_cfg, "torch_rng") and hasattr(sionna_cfg.torch_rng, "get_state")
        else None
    )

    try:
        sionna_cfg.seed = cfg.pilot_seed
        stream_manager = StreamManagement(np.array([[1]]), 1)
        resource_grid = ResourceGrid(
            num_ofdm_symbols=cfg.num_ofdm_symbols,
            fft_size=cfg.fft_size,
            subcarrier_spacing=cfg.subcarrier_spacing,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=cfg.cyclic_prefix_length,
            dc_null=cfg.dc_null,
            pilot_pattern=cfg.pilot_pattern,
            pilot_ofdm_symbol_indices=list(cfg.pilot_ofdm_symbol_indices),
            num_guard_carriers=list(cfg.num_guard_carriers),
        )
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if s_py_state is not None:
            sionna_cfg.py_rng.setstate(s_py_state)
        if s_np_state is not None:
            sionna_cfg.np_rng.bit_generator.state = s_np_state
        if s_torch_state is not None:
            sionna_cfg.torch_rng.set_state(s_torch_state)
    n = int(resource_grid.num_data_symbols * cfg.num_bits_per_symbol)
    k = int(n * cfg.coderate)

    ut_antenna = Antenna(
        polarization="single",
        polarization_type="V",
        antenna_pattern="38.901",
        carrier_frequency=cfg.carrier_frequency,
    )
    bs_array = AntennaArray(
        num_rows=1,
        num_cols=1,
        polarization="dual",
        polarization_type="VH",
        antenna_pattern="38.901",
        carrier_frequency=cfg.carrier_frequency,
    )
    return {
        "stream_manager": stream_manager,
        "resource_grid": resource_grid,
        "ut_antenna": ut_antenna,
        "bs_array": bs_array,
        "k": k,
        "n": n,
    }


def build_e2e_system(
    system: str,
    cfg: SimConfig = SimConfig(),
    training: bool = False,
    rx_module: torch.nn.Module | None = None,
    ldpc_num_iter: int = 20,
    ldpc_cn_update: str = "boxplus-phi",
    device: torch.device | str | None = None,
    comps: dict | None = None,
):
    """Build a Sionna E2ESystem Block for baselines or neural receivers."""
    from sionna.phy import Block
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.ofdm import (
        LMMSEEqualizer,
        LSChannelEstimator,
        RemoveNulledSubcarriers,
        ResourceGridDemapper,
        ResourceGridMapper,
    )
    from sionna.phy.utils import ebnodb2no, expand_to_rank, insert_dims

    from nn_6g.models.frozen_triton import NeuralReceiver

    if comps is None:
        comps = build_sionna_components(cfg)
    resource_grid = comps["resource_grid"]
    stream_manager = comps["stream_manager"]
    ut_antenna = comps["ut_antenna"]
    bs_array = comps["bs_array"]
    k, n = comps["k"], comps["n"]
    target_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    class E2ESystem(Block):
        def __init__(self):
            super().__init__()
            self._system = system
            self._training = training
            self._cfg = cfg
            self._k = k
            self._n = n
            self._resource_grid = resource_grid
            self._stream_manager = stream_manager
            self._ut_antenna = ut_antenna
            self._bs_array = bs_array

            self._binary_source = BinarySource()
            if not training:
                self._encoder = LDPC5GEncoder(k, n)
            self._mapper = Mapper("qam", cfg.num_bits_per_symbol)
            self._rg_mapper = ResourceGridMapper(resource_grid)

            cdl = CDL(
                cfg.cdl_model,
                cfg.delay_spread,
                cfg.carrier_frequency,
                ut_antenna,
                bs_array,
                "uplink",
                min_speed=cfg.speed,
            )
            self._channel = OFDMChannel(
                cdl, resource_grid, normalize_channel=True, return_channel=True
            )

            if "baseline" in system:
                if system == "baseline-perfect-csi":
                    self._removed_null_subc = RemoveNulledSubcarriers(resource_grid)
                elif system == "baseline-ls-estimation":
                    self._ls_est = LSChannelEstimator(resource_grid, interpolation_type="nn")
                self._lmmse_equ = LMMSEEqualizer(resource_grid, stream_manager)
                self._demapper = Demapper("app", "qam", cfg.num_bits_per_symbol)
            elif system == "neural-receiver":
                if rx_module is not None:
                    self._neural_receiver = rx_module.to(target_device)
                else:
                    self._neural_receiver = NeuralReceiver(
                        cfg.num_conv_channels,
                        cfg.num_bits_per_symbol,
                        num_ofdm_symbols=cfg.num_ofdm_symbols,
                        fft_size=cfg.fft_size,
                    ).to(target_device)
                self._rg_demapper = ResourceGridDemapper(resource_grid, stream_manager)
            else:
                raise ValueError(f"Unknown system: {system}")

            if not training:
                self._decoder = LDPC5GDecoder(
                    self._encoder,
                    hard_out=True,
                    cn_update=ldpc_cn_update,
                    num_iter=ldpc_num_iter,
                )

        def forward(self, batch_size: int, ebno_db: torch.Tensor):
            ebno_db = ebno_db.expand(batch_size)
            no = ebnodb2no(ebno_db, cfg.num_bits_per_symbol, cfg.coderate)

            if self._training:
                c = self._binary_source([batch_size, 1, 1, n])
            else:
                b = self._binary_source([batch_size, 1, 1, k])
                c = self._encoder(b)

            x = self._mapper(c)
            x_rg = self._rg_mapper(x)

            no_ = expand_to_rank(no, x_rg.ndim)
            y, h = self._channel(x_rg, no_)

            if "baseline" in self._system:
                if self._system == "baseline-perfect-csi":
                    h_hat = self._removed_null_subc(h)
                    err_var = 0.0
                else:
                    h_hat, err_var = self._ls_est(y, no)
                x_hat, no_eff = self._lmmse_equ(y, h_hat, err_var, no)
                no_eff_ = expand_to_rank(no_eff, x_hat.ndim)
                llr = self._demapper(x_hat, no_eff_)
            else:
                y = y.squeeze(1)
                llr = self._neural_receiver(y, no)
                llr = insert_dims(llr, 2, 1)
                llr = self._rg_demapper(llr)
                llr = llr.reshape(batch_size, 1, 1, n)

            if self._training:
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    llr, c.float(), reduction="none"
                ).mean()
                return 1.0 - bce / math.log(2.0)
            b_hat = self._decoder(llr)
            return b, b_hat

    return E2ESystem()
