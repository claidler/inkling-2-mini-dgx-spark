# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for the inkling-2-mini-dgx-spark recipe (2026-11-29):
#   - Lossless 12-bit BF16 weight packing (INKLING2_GEMV12=1, adapted from
#     hashd1ve/inkling-2-mini-2x-dgx-spark, Apache-2.0): packs BF16 weights into
#     1.5 bytes/weight (sign+mantissa byte + 4-bit exponent window code + exact
#     escapes) and reconstructs identical BF16 operands in registers before tl.dot
#     (bit-identical to BF16 _gemv_kernel, ~1.15-1.32x faster cold DRAM on GB10).
#   - Bit-identical SM12x BF16 fallback tiles (sxuff/inkling-2-mini-spark) and
#     M<=32 extension (INKLING2_GEMV_WIDE_M32=1) to avoid cuBLAS slowdowns at C=3-4.
"""Low-M BF16 tensor-core projections for SM120/SM121."""

import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

MAX_M = 16
MAX_M_WIDE = 32 if os.environ.get("INKLING2_GEMV_WIDE_M32", "1") != "0" else 16
_BN, _BK = 32, 256
_WIDE_N = 4096 if os.environ.get("INKLING2_GEMV_TILE", "1") != "0" else 1 << 62

_GEMV12 = os.environ.get("INKLING2_GEMV12", "1") != "0"
_GEMV12_BN = int(os.environ.get("INKLING2_GEMV12_BN", "8"))
_GEMV12_WARPS = int(os.environ.get("INKLING2_GEMV12_WARPS", "4"))
_GEMV12_MIN_N = int(os.environ.get("INKLING2_GEMV12_MIN_N", "1024"))
_packed12: dict = {}


@triton.jit
def _gemv_kernel(
    X,
    W,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _gemv12_kernel(
    X,
    WA,
    WB,
    EC,
    CONF,
    EO,
    EL,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SA,
    SB,
    SY,
    EB,
    NKB,
    HAS_BIAS: tl.constexpr,
    ESC: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    conf = tl.load(CONF + pid)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        t = pid * NKB + k0 // BK
        # Planes are padded to multiples of BN and BK: maskless loads.
        # Load as 16-bit words (2 / 4 consecutive k weights) to preserve MMA kWidth=2 order.
        pa = tl.load(
            WA
            + cols[:, None].to(tl.int64) * SA
            + (k0 // 2 + tl.arange(0, BK // 2))[None, :]
        ).to(tl.uint16)
        pb = tl.load(
            WB
            + cols[:, None].to(tl.int64) * SB
            + (k0 // 4 + tl.arange(0, BK // 4))[None, :]
        ).to(tl.uint16)
        a = tl.interleave(pa & 0xFF, pa >> 8)
        c = tl.interleave(
            tl.interleave(pb & 15, (pb >> 8) & 15),
            tl.interleave((pb >> 4) & 15, pb >> 12),
        )
        expo = c + EB
        if ESC:
            ec = tl.load(EC + t.to(tl.int64) * BN + tl.arange(0, BN)).to(tl.uint16)
            expo = tl.where(c == 0, ec[:, None], expo)
        bits = (((a & 0x80) << 8) | (expo << 7) | (a & 0x7F)).to(tl.uint16)
        if ESC:
            if (conf >> (k0 // BK)) & 1:
                pos = tl.arange(0, BN)[:, None] * BK + tl.arange(0, BK)[None, :]
                eo = tl.load(EO + t)
                for j in range(eo & 0xFF):
                    v = tl.load(EL + (eo >> 8) + j)
                    bits = tl.where(
                        pos == (v >> 16), (v & 0xFFFF).to(tl.uint16), bits
                    )
        w = tl.trans(bits.to(tl.bfloat16, bitcast=True))
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _s16(v: torch.Tensor) -> torch.Tensor:
    return ((v ^ 0x8000) - 0x8000).to(torch.int16)


def pack12(weight: torch.Tensor):
    """Losslessly pack a BF16 (N, K) weight matrix into 12-bit planes + exact escapes."""
    n, k = weight.shape
    if k % _BK or k > 31 * _BK or n < _GEMV12_MIN_N:
        return None
    dev = weight.device
    bits = weight.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    hist = torch.bincount(exp.flatten(), minlength=256).cumsum(0)
    win = hist[14:] - torch.cat([hist.new_zeros(1), hist[:-15]])
    base = int(win.argmax())
    code = exp - base + 1
    esc = (code < 1) | (code > 15)
    code[esc] = 0
    bn = _GEMV12_BN
    np_ = (n + bn - 1) // bn * bn
    nkb, npid = k // _BK, np_ // bn
    a = torch.zeros((np_, k), dtype=torch.int32, device=dev)
    a[:n] = ((bits >> 8) & 0x80) | (bits & 0x7F)
    plane_a = _s16(a[:, 0::2] | (a[:, 1::2] << 8)).contiguous()
    del a
    cc = torch.zeros((np_, k), dtype=torch.int32, device=dev)
    cc[:n] = code
    plane_b = _s16(
        cc[:, 0::4] | (cc[:, 1::4] << 4) | (cc[:, 2::4] << 8) | (cc[:, 3::4] << 12)
    ).contiguous()
    del cc, code
    r, c = esc.nonzero(as_tuple=True)
    e = exp[r, c]
    run = r * nkb + c // _BK
    lo = torch.full((np_ * nkb,), 255, dtype=torch.int32, device=dev).scatter_reduce(
        0, run, e, "amin"
    )
    hi = torch.zeros(np_ * nkb, dtype=torch.int32, device=dev).scatter_reduce(
        0, run, e, "amax"
    )
    ec = hi.view(npid, bn, nkb).transpose(1, 2).contiguous().to(torch.uint8)
    bad = lo[run] != hi[run]
    r, c = r[bad], c[bad]
    tile = (r // bn) * nkb + c // _BK
    order = torch.argsort(tile, stable=True)
    r, c, tile = r[order], c[order], tile[order]
    counts = torch.bincount(tile, minlength=npid * nkb)
    if int(counts.max()) > 255 or r.numel() >= 1 << 23:
        return None
    eo = (((counts.cumsum(0) - counts) << 8) | counts).to(torch.int32)
    el = ((((r % bn) * _BK + c % _BK) << 16) | bits[r, c]).to(torch.int32)
    if el.numel() == 0:
        el = el.new_zeros(1)
    conf = (
        (counts.view(npid, nkb) > 0).to(torch.int32)
        << torch.arange(nkb, device=dev, dtype=torch.int32)
    ).sum(1)
    return plane_a, plane_b, ec, conf.to(torch.int32), eo, el.contiguous(), base - 1, nkb


def _eligible_gemv12(weight: torch.Tensor) -> bool:
    return (
        _GEMV12
        and weight.ndim == 2
        and weight.shape[0] >= _GEMV12_MIN_N
        and weight.shape[1] % _BK == 0
        and 0 < weight.shape[1] <= 31 * _BK
    )


def _get_packed12(weight: torch.Tensor):
    key = (weight.data_ptr(), weight.shape, weight.stride(0))
    hit = _packed12.get(key)
    if hit is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # Keep a reference to weight so its address cannot be reused while cached.
        hit = _packed12[key] = (pack12(weight), weight)
    return hit[0]


def sm12x_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = weight.shape[0]
    wide_ok = n >= _WIDE_N or _eligible_gemv12(weight)
    max_m = MAX_M_WIDE if wide_ok else MAX_M
    assert m <= max_m
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m and _eligible_gemv12(weight):
        packed = _get_packed12(weight)
        if packed is not None:
            plane_a, plane_b, ec, conf, eo, el, eb, nkb = packed
            mp = 16 if m <= 16 else 32
            _gemv12_kernel[(triton.cdiv(n, _GEMV12_BN),)](
                x2,
                plane_a,
                plane_b,
                ec,
                conf,
                eo,
                el,
                bias,
                out,
                m,
                n,
                k,
                x2.stride(0),
                plane_a.stride(0),
                plane_b.stride(0),
                out.stride(0),
                eb,
                nkb,
                HAS_BIAS=bias is not None,
                ESC=True,
                BN=_GEMV12_BN,
                BK=_BK,
                MP=mp,
                num_warps=_GEMV12_WARPS,
            )
            return out.view(*lead, n)
    if m:
        if m > 16:
            mp = 32
            if m <= 24:
                bn, bk, stages, warps = 32, 256, 3, 4
            else:
                bn, bk, stages, warps = 64, 256, 3, 8
        elif n >= 65536 and _WIDE_N <= 65536:
            mp, bn, bk, stages, warps = 16, 32, 512, 3, 4
        elif n >= _WIDE_N:
            mp, bn, bk, stages, warps = 16, 16, 512, 3, 4
        elif n <= 1024 and _WIDE_N <= 4096:
            mp, bn, bk, stages, warps = 16, 16, 256, 2, 4
        else:
            mp, bn, bk, stages, warps = (
                16,
                _BN,
                _BK,
                (2 if _WIDE_N <= 4096 else 3),
                4,
            )
        _gemv_kernel[(triton.cdiv(n, bn),)](
            x2,
            weight,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            BN=bn,
            BK=bk,
            MP=mp,
            num_warps=warps,
            num_stages=stages,
        )
    return out.view(*lead, n)


def use_sm12x_bf16_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> bool:
    wide_ok = weight.ndim == 2 and (
        weight.shape[0] >= _WIDE_N or _eligible_gemv12(weight)
    )
    max_m = MAX_M_WIDE if wide_ok else MAX_M
    return (
        x.is_cuda
        and weight.device == x.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim >= 2
        and weight.ndim == 2
        and x.shape[-1] == weight.shape[1]
        and x.stride(-1) == weight.stride(-1) == 1
        and 0 < x.numel() // x.shape[-1] <= max_m
        and (
            bias is None
            or (
                bias.dtype == torch.bfloat16
                and bias.device == x.device
                and bias.stride(0) == 1
            )
        )
        and current_platform.is_device_capability_family(120)
    )
