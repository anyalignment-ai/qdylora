"""Hardware-adaptive quantized GEMM operands: NVFP4 (Blackwell SM100), FP8 (Hopper SM90+), and BF16 fallback.

* ``nvfp4``: two E2M1 nibbles per byte, one E4M3 block scale per 16 elements in cuBLASLt's ``SWIZZLE_32_4_4``
  tiled layout (128 rows x 4 blocks per tile), and one host fp32 tensor scale whose product ``qmm`` returns so
  the caller folds ``alpha`` directly into the subsequent in-place LoRA ``addmm_`` at zero extra pass cost.
* ``fp8``: one E4M3 byte per element and one fp32 decode scale per row (``amax / 448``) via ``torch._scaled_mm``.
* ``auto``: selects ``nvfp4`` on Blackwell (B200/B300), ``fp8`` on Hopper (H100/H200), or ``bf16`` elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

AUTO, FP8, NVFP4, BF16 = "auto", "fp8", "nvfp4", "bf16"
PRECISIONS = (BF16, FP8, NVFP4)
CONFIG_PRECISIONS = (AUTO, BF16, FP8, NVFP4)
E4M3_MAX, E2M1_MAX = 448.0, 6.0
NVFP4_BLOCK = 16
TILE_ROWS, TILE_BLOCKS = 128, 4
NIBBLE_LOW_FIRST = True
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass
class QMat:
    fmt: str  # "fp8" | "nvfp4"
    data: torch.Tensor  # uint8: fp8 [R, K], nvfp4 [R, K // 2]
    scale: torch.Tensor  # fp8: [R] fp32 decode scales; nvfp4: uint8 E4M3 codes, tiled 1-D layout
    gscale: float | None  # nvfp4: whole-tensor decode scale
    rows: int
    cols: int

    def nbytes(self) -> int:
        return int(self.data.numel() + self.scale.numel() * self.scale.element_size())


def e4m3_encode(v: torch.Tensor) -> torch.Tensor:
    """Nearest E4M3 code (uint8) of each fp32 value, ties to even, saturating at +-448."""
    a = v.abs().float().clamp(max=E4M3_MAX)
    u = a.contiguous().view(torch.int32)
    r = (u + 0x7FFFF + ((u >> 20) & 1)) & ~0xFFFFF
    normal = (((r >> 23) - 120) << 3) | ((r >> 20) & 7)
    y = a * 512.0
    f = y.floor()
    fi = f.to(torch.int32)
    up = ((y - f) > 0.5) | (((y - f) == 0.5) & ((fi & 1) == 1))
    code = torch.where(a < 2.0**-6, fi + up.to(torch.int32), normal)
    return (code | ((v < 0).to(torch.int32) << 7)).to(torch.uint8)


def e4m3_decode(code: torch.Tensor) -> torch.Tensor:
    c = code.to(torch.int32)
    e, m = (c >> 3) & 15, (c & 7).float()
    mag = torch.where(e == 0, m * 2.0**-9, torch.ldexp(8.0 + m, e - 10))
    return torch.where((c >> 7) == 1, -mag, mag)


def tile_length(rows: int, blocks: int) -> int:
    return int(-(-rows // TILE_ROWS) * -(-blocks // TILE_BLOCKS) * TILE_ROWS * TILE_BLOCKS)


def tile_offsets(rows: int, blocks: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, int]:
    """Flat position of block scale ``(row, block)`` in ``SWIZZLE_32_4_4`` layout, and total buffer length."""
    n_bt = -(-blocks // TILE_BLOCKS)
    r = torch.arange(rows, device=device)[:, None]
    b = torch.arange(blocks, device=device)[None, :]
    tile = (r // TILE_ROWS) * n_bt + b // TILE_BLOCKS
    off = tile * (TILE_ROWS * TILE_BLOCKS) + (r % 32) * 16 + ((r % TILE_ROWS) // 32) * 4 + b % TILE_BLOCKS
    return off, -(-rows // TILE_ROWS) * n_bt * TILE_ROWS * TILE_BLOCKS


def quantize_fp8(x: torch.Tensor) -> QMat:
    if x.ndim != 2:
        raise ValueError("quantize_fp8 expects a 2D matrix")
    xf = x.float()
    amax = xf.abs().amax(dim=1)
    dec = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax))
    return QMat(FP8, e4m3_encode(xf * (1.0 / dec)[:, None]), dec, None, x.shape[0], x.shape[1])


def nvfp4_gscale(amax: float) -> float:
    g = float(torch.tensor(amax, dtype=torch.float32) / (E2M1_MAX * E4M3_MAX))
    return g if g > 0 else 1.0


def quantize_nvfp4(x: torch.Tensor, gscale: float | None = None) -> QMat:
    if x.ndim != 2 or x.shape[1] % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 requires row length divisible by {NVFP4_BLOCK}, got {tuple(x.shape)}")
    rows, cols = x.shape
    blk = x.float().reshape(rows, cols // NVFP4_BLOCK, NVFP4_BLOCK)
    bmax = blk.abs().amax(dim=-1)
    g = torch.tensor(
        nvfp4_gscale(float(bmax.amax())) if gscale is None else gscale, dtype=torch.float32, device=x.device
    )
    code = e4m3_encode(((bmax / E2M1_MAX) / g).clamp(max=E4M3_MAX))
    denom = e4m3_decode(code) * g
    y = blk * torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))[..., None]
    a = y.abs().clamp(max=E2M1_MAX)
    idx = torch.where(
        a < 2.0,
        torch.floor(a * 2.0 + 0.5),
        torch.where(a < 4.0, torch.floor(a + 0.5) + 2.0, torch.floor(a * 0.5 + 0.5) + 4.0),
    ).to(torch.uint8)
    nib = (idx | ((y < 0).to(torch.uint8) << 3)).reshape(rows, cols // 2, 2)
    lo, hi = (nib[..., 0], nib[..., 1]) if NIBBLE_LOW_FIRST else (nib[..., 1], nib[..., 0])
    off, length = tile_offsets(rows, cols // NVFP4_BLOCK, x.device)
    scale = torch.zeros(length, dtype=torch.uint8, device=x.device)
    scale[off.reshape(-1)] = code.reshape(-1)
    return QMat(NVFP4, (lo | (hi << 4)).contiguous(), scale, float(g), rows, cols)


def quantize_ref(x: torch.Tensor, fmt: str, gscale: float | None = None) -> QMat:
    if fmt == FP8:
        return quantize_fp8(x)
    if fmt == NVFP4:
        return quantize_nvfp4(x, gscale)
    raise ValueError(f"unknown quantized format {fmt!r}")


def dequantize(q: QMat) -> torch.Tensor:
    if q.fmt == FP8:
        return e4m3_decode(q.data) * q.scale[:, None]
    lo, hi = q.data & 15, q.data >> 4
    nib = torch.stack((lo, hi) if NIBBLE_LOW_FIRST else (hi, lo), dim=-1).reshape(q.rows, q.cols).long()
    lut = torch.tensor(_E2M1_VALUES, device=q.data.device)
    mag = lut[nib & 7]
    val = torch.where((nib >> 3) == 1, -mag, mag)
    off, _ = tile_offsets(q.rows, q.cols // NVFP4_BLOCK, q.data.device)
    assert q.gscale is not None
    scale = e4m3_decode(q.scale[off]) * q.gscale
    return (val.reshape(q.rows, -1, NVFP4_BLOCK) * scale[..., None]).reshape(q.rows, q.cols)


def hardware_supports(fmt: str, device: torch.device | str) -> bool:
    """True when ``device`` natively accelerates ``fmt`` scaled GEMMs (SM90+ for FP8, SM100+ for NVFP4)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major = torch.cuda.get_device_capability(dev)[0]
    if fmt == FP8:
        return major >= 9 and hasattr(torch, "_scaled_mm")
    if fmt == NVFP4:
        return major >= 10 and hasattr(torch.nn.functional, "scaled_mm") and hasattr(torch, "float4_e2m1fn_x2")
    return fmt == BF16


def resolve_precision(precision: str, device: torch.device | str) -> str:
    """Resolve ``'auto'`` to the fastest hardware-supported base GEMM precision on ``device``."""
    if precision != AUTO:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {CONFIG_PRECISIONS}, got {precision!r}")
        return precision
    if hardware_supports(NVFP4, device):
        return NVFP4
    if hardware_supports(FP8, device):
        return FP8
    return BF16


def qmm(a: QMat, b: QMat, *, hardware: bool, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, float]:
    """Compute ``(y, alpha)`` such that ``alpha * y == a @ b.T``."""
    if a.fmt != b.fmt or a.cols != b.cols:
        raise ValueError(f"operands disagree: {a.fmt} [{a.rows}, {a.cols}] vs {b.fmt} [{b.rows}, {b.cols}]")
    if not hardware:
        return (dequantize(a).to(dtype) @ dequantize(b).to(dtype).t()).to(dtype), 1.0
    if a.fmt == FP8:
        f8 = torch.float8_e4m3fn
        y = torch._scaled_mm(a.data.view(f8), b.data.view(f8).t(), a.scale[:, None], b.scale[None, :], out_dtype=dtype)
        return y, 1.0
    fn = torch.nn.functional
    f4, f8 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
    y = fn.scaled_mm(
        a.data.view(f4),
        b.data.view(f4).t(),
        a.scale.view(f8),
        fn.ScalingType.BlockWise1x16,
        b.scale.view(f8),
        fn.ScalingType.BlockWise1x16,
        swizzle_a=fn.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=fn.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=dtype,
    )
    assert a.gscale is not None and b.gscale is not None
    return y, float(a.gscale) * float(b.gscale)
