"""Device-side byte layout decode for the layer-streamed DeepSeek reference."""

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from tools.artifact.geometry import TILE_ROWS, iq_lane_tiles_geometry
from tools.artifact.ggml_layouts import chunk_bit_inverse


@dataclass(frozen=True)
class _ChunkPlan:
    source_bytes: torch.Tensor
    patch_bytes: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    masks: torch.Tensor


@cache
def _chunk_plan(format_name: str) -> _ChunkPlan:
    inverse = chunk_bit_inverse(format_name).reshape(-1, 8)
    source = (inverse[:, 0] // 8).tolist()
    patch_bytes, patches = [], []
    for dst, bits in enumerate(inverse):
        if np.array_equal(bits, 8 * source[dst] + np.arange(8)):
            continue
        # Bits sharing a source byte and rotation form one masked contribution.
        fragments: dict[tuple[int, int], int] = {}
        for out_bit, bit in enumerate(bits.tolist()):
            key = (bit // 8, (out_bit - bit % 8) % 8)
            fragments[key] = fragments.get(key, 0) | (1 << out_bit)
        patch_bytes.append(dst)
        patches.append([(byte, rotate, mask) for (byte, rotate), mask in fragments.items()])

    width = max(map(len, patches), default=0)
    left, masks = [], []
    for part in range(width):
        for patch in patches:
            byte, rotate, mask = patch[part] if part < len(patch) else (0, 0, 0)
            source.append(byte)
            left.append(rotate)
            masks.append(mask)
    shape = (width, len(patches))
    return _ChunkPlan(
        torch.tensor(source, dtype=torch.long, device="cpu"),
        torch.tensor(patch_bytes, dtype=torch.long, device="cpu"),
        torch.tensor(left, dtype=torch.uint8, device="cpu").reshape(shape),
        torch.tensor([(-rotate) % 8 for rotate in left], dtype=torch.uint8, device="cpu").reshape(
            shape
        ),
        torch.tensor(masks, dtype=torch.uint8, device="cpu").reshape(shape),
    )


def _restore_patches(decoded: torch.Tensor, gathered: torch.Tensor, plan: _ChunkPlan) -> None:
    device = decoded.device
    left = plan.left.to(device, non_blocking=True)
    right = plan.right.to(device, non_blocking=True)
    masks = plan.masks.to(device, non_blocking=True)
    parts = gathered.view(len(gathered), *left.shape)

    def contribution(part):
        src = parts[:, part]
        bits = src << left[part]
        return bits.bitwise_or_(src >> right[part]).bitwise_and_(masks[part])

    patch = contribution(0)
    for part in range(1, len(left)):
        patch.bitwise_or_(contribution(part))
    decoded.index_copy_(1, plan.patch_bytes.to(device, non_blocking=True), patch)


def decode_bank(planes: torch.Tensor, format_name: str, rows: int, k: int) -> torch.Tensor:
    """Decode uint8 ``[records, plane_bytes]`` to ``[records, rows, K/256, block_bytes]``.

    All byte-sized work and the output stay on the input device. The host plan supplies one
    byte gather for the whole bank. Byte-aligned formats need only that gather; the others
    append source bytes for the non-aligned patches, not a tensor of individual bits.
    """
    if planes.ndim != 2 or planes.dtype != torch.uint8:
        raise TypeError("planes must be a uint8 [records, plane_bytes] tensor")
    geo = iq_lane_tiles_geometry(format_name, (planes.shape[0], rows, k))
    if planes.shape[1] != geo.plane_bytes:
        raise ValueError(f"planes have {planes.shape[1]} bytes, expected {geo.plane_bytes}")
    plan = _chunk_plan(format_name)
    device = planes.device
    chunks = planes.reshape(-1, geo.chunk_bytes)
    gathered = chunks.index_select(1, plan.source_bytes.to(device, non_blocking=True))
    decoded = gathered[:, : geo.chunk_bytes]
    if plan.patch_bytes.numel():
        _restore_patches(decoded, gathered[:, geo.chunk_bytes :], plan)
    return (
        decoded.view(geo.experts, geo.tiles, geo.k_blocks, TILE_ROWS, geo.block_bytes)
        .transpose(2, 3)
        .reshape(geo.experts, rows, geo.k_blocks, geo.block_bytes)
    )
