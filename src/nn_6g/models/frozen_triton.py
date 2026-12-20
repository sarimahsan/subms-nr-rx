"""Track A: Stock Sionna NeuralReceiver + frozen-weight FP16 NHWC & Triton-fused variants."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_6g.kernels.triton_ln import (
    FusedAddTritonLNReLU,
    TritonLNReLU,
    prep_input_nhwc_op,
)


class ResidualBlock(nn.Module):
    """Stock Sionna pre-activation residual block with full-tensor [C, H, W] LayerNorm."""

    def __init__(self, num_conv_channels: int, num_ofdm_symbols: int = 14, fft_size: int = 128):
        super().__init__()
        self._layer_norm_1 = nn.LayerNorm([num_conv_channels, num_ofdm_symbols, fft_size])
        self._conv_1 = nn.Conv2d(num_conv_channels, num_conv_channels, kernel_size=3, padding=1)
        self._layer_norm_2 = nn.LayerNorm([num_conv_channels, num_ofdm_symbols, fft_size])
        self._conv_2 = nn.Conv2d(num_conv_channels, num_conv_channels, kernel_size=3, padding=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        z = F.relu(self._layer_norm_1(inputs))
        z = self._conv_1(z)
        z = F.relu(self._layer_norm_2(z))
        z = self._conv_2(z)
        return z + inputs


class NeuralReceiver(nn.Module):
    """Stock Sionna residual convolutional neural receiver (1x2 SIMO, 5 input channels)."""

    def __init__(
        self,
        num_conv_channels: int = 128,
        num_bits_per_symbol: int = 2,
        num_ofdm_symbols: int = 14,
        fft_size: int = 128,
    ):
        super().__init__()
        self._input_conv = nn.Conv2d(5, num_conv_channels, kernel_size=3, padding=1)
        self._res_block_1 = ResidualBlock(num_conv_channels, num_ofdm_symbols, fft_size)
        self._res_block_2 = ResidualBlock(num_conv_channels, num_ofdm_symbols, fft_size)
        self._res_block_3 = ResidualBlock(num_conv_channels, num_ofdm_symbols, fft_size)
        self._res_block_4 = ResidualBlock(num_conv_channels, num_ofdm_symbols, fft_size)
        self._output_conv = nn.Conv2d(num_conv_channels, num_bits_per_symbol, kernel_size=3, padding=1)

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        no_grid = torch.log10(no).reshape(-1, 1, 1, 1).expand(y.shape[0], 1, y.shape[2], y.shape[3])
        z = torch.cat(
            [y.real[:, 0:1], y.real[:, 1:2], y.imag[:, 0:1], y.imag[:, 1:2], no_grid],
            dim=1,
        )
        z = self._input_conv(z)
        z = self._res_block_1(z)
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        return self._output_conv(z).permute(0, 2, 3, 1)


class NeuralReceiverFP16(NeuralReceiver):
    """Pure FP16 NHWC variant of stock NeuralReceiver (keeps log10(no) in FP32)."""

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        z = prep_input_nhwc_op(y, no)
        z = self._input_conv(z)
        z = self._res_block_1(z)
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        return self._output_conv(z).permute(0, 2, 3, 1)


class FastResidualBlock(nn.Module):
    """Drop-in replacement for ResidualBlock using 2-pass Triton LayerNorm+ReLU."""

    def __init__(self, block: ResidualBlock):
        super().__init__()
        self.ln_relu_1 = TritonLNReLU(block._layer_norm_1)
        self.conv_1 = copy.deepcopy(block._conv_1)
        self.ln_relu_2 = TritonLNReLU(block._layer_norm_2)
        self.conv_2 = copy.deepcopy(block._conv_2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        z = self.conv_1(self.ln_relu_1(inputs))
        z = self.conv_2(self.ln_relu_2(z))
        return z + inputs


class NeuralReceiverFused(nn.Module):
    """Track A full fused frozen-weight receiver: InputPrep + ResidualAdd-LN-ReLU + FP16 NHWC."""

    def __init__(self, base: NeuralReceiver):
        super().__init__()
        base = copy.deepcopy(base).eval()
        self.input_conv = base._input_conv
        blocks = [base._res_block_1, base._res_block_2, base._res_block_3, base._res_block_4]

        # Block 1 has no preceding residual add
        self.b1_ln1 = TritonLNReLU(blocks[0]._layer_norm_1)
        self.b1_c1 = blocks[0]._conv_1
        self.b1_ln2 = TritonLNReLU(blocks[0]._layer_norm_2)
        self.b1_c2 = blocks[0]._conv_2

        # Blocks 2-4 fuse the previous block's residual add into ln1 Pass 1
        self.fused_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "add_ln1": FusedAddTritonLNReLU(blk._layer_norm_1),
                        "c1": blk._conv_1,
                        "ln2": TritonLNReLU(blk._layer_norm_2),
                        "c2": blk._conv_2,
                    }
                )
                for blk in blocks[1:]
            ]
        )
        self.output_conv = base._output_conv

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        z = prep_input_nhwc_op(y, no)
        res = self.input_conv(z)

        # Residual Block 1
        z = self.b1_c1(self.b1_ln1(res))
        z = self.b1_c2(self.b1_ln2(z))

        # Residual Blocks 2, 3, 4 (with fused residual add + LN1 + ReLU)
        for blk in self.fused_blocks:
            res, act = blk["add_ln1"](z, res)
            z = blk["c1"](act)
            z = blk["c2"](blk["ln2"](z))

        z = z + res
        return self.output_conv(z).permute(0, 2, 3, 1)
