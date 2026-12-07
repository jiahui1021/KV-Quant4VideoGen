from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Iterator, Tuple

import torch

EPS = 1e-8


def _reshape_blocks(x: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, int]:
    # x shape: [B, L, H, D]
    b, l, h, d = x.shape
    pad_len = (block_size - (l % block_size)) % block_size
    if pad_len:
        pad = torch.zeros((b, pad_len, h, d), device=x.device, dtype=x.dtype)
        x = torch.cat([x, pad], dim=1)
    nb = x.shape[1] // block_size
    # ``reshape``: callers may pass a permuted view (LongCat's cache layout).
    return x.reshape(b, nb, block_size, h, d), pad_len


def _unshape_blocks(xb: torch.Tensor, pad_len: int, orig_len: int) -> torch.Tensor:
    x = xb.reshape(xb.shape[0], xb.shape[1] * xb.shape[2], xb.shape[3], xb.shape[4])
    if pad_len:
        x = x[:, :orig_len]
    return x


def reshape_channel_groups(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Split a ``[B, L, H, D]`` tensor into per-token channel groups."""
    b, l, h, d = x.shape
    return x.reshape(b, l, h, d // group_size, group_size)


#: Every baseline stores its quantization parameters the same way: a BF16
#: scale and a BF16 zero per group of 64 values, half a bit per value, the
#: group the paper's own accounting uses.  A row's compression ratio then reflects its
#: quantizer rather than how it happens to encode its parameters.  FP8 is
#: deliberately not used: the A100s these runs target have no FP8 support.
SCALE_STORAGE_DTYPE = torch.bfloat16
ZERO_STORAGE_DTYPE = torch.bfloat16
SCALE_STORAGE_BYTES = 2
ZERO_STORAGE_BYTES = 2

#: Channels (or tokens) per scale in the shared comparison setting.
COMPARISON_GROUP_SIZE = 64


def round_scale_to_storage(scale: torch.Tensor) -> torch.Tensor:
    """Round a scale to the precision the cache stores it at.

    The codes are computed with the rounded scale, not the exact one: dividing
    by a scale the cache cannot hold would bias every value in the group by the
    rounding error.
    """
    return scale.to(SCALE_STORAGE_DTYPE).to(scale.dtype)


def quantize_asym_min_offset(
    x: torch.Tensor,
    bits: int,
    reduce_dims: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KIVI's asymmetric quantization: a BF16 scale and group minimum.

    Stores the minimum itself rather than an integer zero point, so a group
    whose values never reach zero keeps its own range instead of widening down
    to it.  Reconstruction is ``q * scale + minimum``.
    """
    qmax = (1 << bits) - 1
    # FP16 flushes EPS=1e-8 to 0 and overflows spans > 65504; upcast only FP16.
    work = x.float() if x.dtype == torch.float16 else x
    x_min = work.amin(dim=reduce_dims, keepdim=True)
    x_max = work.amax(dim=reduce_dims, keepdim=True)
    scale = ((x_max - x_min) / qmax).clamp_min(EPS)
    scale = round_scale_to_storage(scale)
    minimum = x_min.to(SCALE_STORAGE_DTYPE)
    q = torch.round((work - minimum.to(work.dtype)) / scale).clamp(0, qmax).to(torch.int8)
    return q, scale.to(SCALE_STORAGE_DTYPE), minimum


def dequantize_asym_min_offset(
    q: torch.Tensor,
    scale: torch.Tensor,
    minimum: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    out = q.to(dtype, copy=True)
    out.mul_(scale.to(dtype))
    out.add_(minimum.to(dtype))
    return out


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform over the last dimension.

    QuaRot runs its transform as ``hadamard_transform(x.float(), scale=1/sqrt(d))``
    and casts the result back (``fake_quant/rotation_utils.py``), so the
    butterfly accumulates in float32 here rather than in the cache dtype.
    """
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError("Last dimension must be a positive power of two for Hadamard transform.")
    x_dtype = x.dtype
    # QuaRot's ``.float()`` is always an upcast because it only ever sees
    # fp16/bf16.  Promote instead, so a float64 caller is not silently
    # rounded down to float32 by the butterfly.
    y = x.to(torch.promote_types(x_dtype, torch.float32))
    work_shape = y.shape
    prefix = work_shape[:-1]
    h = 1
    while h < n:
        y = y.reshape(*prefix, n // (h * 2), h * 2)
        a = y[..., :h]
        b = y[..., h:]
        y = torch.cat((a + b, a - b), dim=-1)
        h <<= 1
    return (y.reshape(*work_shape) / math.sqrt(n)).to(x_dtype)


# --- QuaRot reference quantizer ------------------------------------------
#
# Ported from spcl/QuaRot ``fake_quant/quant_utils.py``.  QuaRot only ever
# quantizes activations per token, so ``find_params`` reduces over the last
# dimension of an already-reshaped tensor and the caller decides whether a
# row is one token or one (token, head) pair.


def quarot_minq_maxq(bits: int, sym: bool) -> Tuple[int, int]:
    if sym:
        maxq = 2 ** (bits - 1) - 1
        return -maxq - 1, maxq
    return 0, 2 ** bits - 1


def quarot_find_params(
    x: torch.Tensor,
    bits: int,
    sym: bool,
    clip_ratio: float = 1.0,
    widen_to_zero: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """QuaRot ``ActQuantizer`` range search over the last dimension.

    ``widen_to_zero=True`` is ``find_params`` with ``groupsize=-1``, whose
    range always includes zero.  ``False`` is
    ``find_params_per_token_groupwise``, the branch ``v_proj``'s output
    quantizer takes with ``--v_groupsize head_dim``.  Returns
    ``(scale, zero)``; ``zero`` is the rounded integer zero point for the
    asymmetric branch and all zeros for the symmetric one.
    """
    _, maxq = quarot_minq_maxq(bits, sym)
    work = x.float()
    xmin = work.amin(dim=-1, keepdim=True)
    xmax = work.amax(dim=-1, keepdim=True)
    if widen_to_zero:
        xmin = xmin.clamp_max(0.0)
        xmax = xmax.clamp_min(0.0)
    xmin = xmin * clip_ratio
    xmax = xmax * clip_ratio
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        scale = torch.where(xmax == 0, 1.0, xmax / maxq)
        return scale, torch.zeros_like(scale)
    zero_degenerate = (xmin == 0) & (xmax == 0)
    const_nonzero = (xmin == xmax) & ~zero_degenerate
    xmin = torch.where(zero_degenerate, -1.0, xmin)
    xmax = torch.where(zero_degenerate, 1.0, xmax)
    # Constant non-zero groups (when widen_to_zero=False) would produce scale=0 -> NaN.
    xmin = torch.where(const_nonzero & (xmin > 0), 0.0, xmin)
    xmax = torch.where(const_nonzero & (xmax < 0), 0.0, xmax)
    scale = (xmax - xmin) / maxq
    zero = torch.round(-xmin / scale)
    return scale, zero


def quarot_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
    sym: bool,
) -> torch.Tensor:
    """QuaRot ``sym_quant``/``asym_quant``; returns the integer codes."""
    minq, maxq = quarot_minq_maxq(bits, sym)
    work = torch.round(x.float() / scale)
    if not sym:
        work = work + zero
    return work.clamp(minq, maxq).to(torch.int8)


def quarot_dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    sym: bool,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """QuaRot ``sym_dequant``/``asym_dequant``."""
    values = q.to(torch.float32, copy=True)
    if not sym and zero is not None:
        values.sub_(zero.to(torch.float32))
    values.mul_(scale.to(torch.float32))
    return values.to(dtype)


class TimingResult:
    """A timer whose CUDA result can be resolved after generation completes."""

    def __init__(
        self,
        device: torch.device | str | None = None,
        enabled: bool = True,
    ) -> None:
        self.device = torch.device(device) if device is not None else None
        self._enabled = bool(enabled)
        self._use_cuda_events = (
            self._enabled
            and self.device is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )
        self._start_event = None
        self._end_event = None
        self._start_cpu = None
        self._elapsed_s: float | None = None

    @property
    def is_cuda(self) -> bool:
        return self._use_cuda_events

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start(self) -> None:
        if not self._enabled:
            return
        if self._use_cuda_events:
            with torch.cuda.device(self.device):
                self._start_event = torch.cuda.Event(enable_timing=True)
                self._end_event = torch.cuda.Event(enable_timing=True)
                self._start_event.record()
        else:
            self._start_cpu = time.perf_counter()

    def stop(self) -> None:
        if not self._enabled:
            return
        if self._use_cuda_events:
            with torch.cuda.device(self.device):
                self._end_event.record()
        else:
            self._elapsed_s = time.perf_counter() - self._start_cpu

    def resolve(self, synchronize: bool = False) -> float:
        if not self._enabled:
            return 0.0
        if self._elapsed_s is not None:
            return self._elapsed_s
        if not self._use_cuda_events:
            raise RuntimeError("Timer was stopped without a CPU timestamp.")
        if synchronize:
            self._end_event.synchronize()
        self._elapsed_s = self._start_event.elapsed_time(self._end_event) / 1000.0
        return self._elapsed_s


@contextmanager
def timed(
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Iterator[TimingResult]:
    """Measure work without synchronizing CUDA on every call.

    CUDA event results are intentionally left unresolved. The caller should
    resolve them after one generation-level ``torch.cuda.synchronize()``.
    """
    timer = TimingResult(device, enabled=enabled)
    timer.start()
    try:
        yield timer
    finally:
        timer.stop()
