"""Affine byte views of live storage, shared by bindings, model mappings and kernel backends (CUDA receiver only).

The apply kernel knows only affine byte coordinates. Admission factors an inference backend's
permutations into those coordinates. It never transforms a delta, requantizes a weight, or
allocates a weight image. A segment selects a rectangle of one canonical projection; its
destinations have the same flattened byte order, and may cover several independent images.
Padding is deliberately outside every destination.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch


class _DtypeMismatch(ValueError):
    """A logical or physical dtype mismatch, collected by layout admission."""


@dataclass(frozen=True)
class DestinationSegment:
    # Coordinates are canonical ELEMENTS, not bytes. Only the returned views
    # use byte coordinates, so BF16 source selections retain their element size.
    # Destinations are byte views; a raw-mask binding has no segments.
    slices: tuple[tuple[int, int], ...]
    destinations: tuple[torch.Tensor, ...]
    source_shape: tuple[int, ...] | None = None


def _byte_view(tensor):
    # A strided outer dimension is fine, but dtype reinterpretation requires
    # contiguous elements within each row. Never silently clone a destination.
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    if tensor.stride(-1) != 1:
        raise ValueError("delta destination requires a contiguous innermost dimension")
    return tensor.detach().view(torch.uint8)


def _storage_key(tensor):
    """The identity of a tensor's storage allocation, equal for every view of it; the one storage comparison."""
    return tensor.device, tensor.untyped_storage().data_ptr()


def _check_served(image, allowed, role):
    if image.dtype not in allowed:
        raise _DtypeMismatch(f"{role} served={image.dtype}, allowed_served={[str(dtype) for dtype in allowed]}")


def _same_image(a, b):
    return (
        _storage_key(a) == _storage_key(b)
        and a.storage_offset() * a.element_size() == b.storage_offset() * b.element_size()
        and a.numel() * a.element_size() == b.numel() * b.element_size()
    )


def _unique_images(images):
    if len(images) == 1:
        return images
    unique = []
    for image in images:
        if not any(_same_image(image, current) for current in unique):
            unique.append(image)
    return unique


def _row_pieces(rows):
    """One full-128-row piece and at most seven power-of-two tail pieces."""
    start = 0
    for unit in (128, 64, 32, 16, 8, 4, 2, 1):
        count = (rows - start) // unit
        if count:
            yield start, start + count * unit, unit
            start += count * unit


@lru_cache(maxsize=1024)
def _column_pieces(cols, element_size, column_block, column_stride, block_stride):
    byte_cols = cols * element_size
    full = byte_cols // column_block * column_block
    columns = [(0, full)] if full else []
    if full < byte_cols:
        columns.append((full, byte_cols))
    result = []
    for c0, c1 in columns:
        if (c1 - c0) % column_block == 0:
            cshape = ((c1 - c0) // column_block, column_block)
            cstrides = (block_stride, column_stride)
        else:
            cshape, cstrides = (c1 - c0,), (column_stride,)
        result.append(((c0 // element_size, c1 // element_size), c0 // column_block * block_stride, cshape, cstrides))
    return tuple(result)


@lru_cache(maxsize=512)
def _row_piece_templates(rows):
    templates = []
    for r0, r1, unit in _row_pieces(rows):
        bits = tuple(1 << bit for bit in reversed(range(unit.bit_length() - 1)))
        shape = ((r1 - r0) // unit, *(2 for _ in bits))
        templates.append((r0, r1, unit, bits, shape))
    return tuple(templates)


def _factored_segments(
    images,
    rows,
    cols,
    element_size,
    row_offset,
    column_block,
    column_stride,
    block_stride,
):
    """Factor fixed row-bit permutations into affine axes, excluding padding.

    A 128-row bulk plus binary tail pieces gives at most eight row rectangles.
    Columns need at most a full-block rectangle and one tail. No tensor data,
    index tensor, or weight-sized intermediate is constructed.
    """
    columns = _column_pieces(cols, element_size, column_block, column_stride, block_stride)
    views_and_offsets = tuple(
        (view, view.storage_offset()) for view in (_byte_view(image) for image in _unique_images(images))
    )
    result = []
    for r0, r1, unit, bits, shape in _row_piece_templates(rows):
        origin = row_offset(r0)
        strides = (
            row_offset(r0 + unit) - origin,
            *(row_offset(r0 + bit) - origin for bit in bits),
        )
        for col_slice, col_offset, cshape, cstrides in columns:
            full_shape = (*shape, *cshape)
            full_strides = (*strides, *cstrides)
            offset = origin + col_offset
            destinations = tuple(
                view.as_strided(full_shape, full_strides, base_offset + offset)
                for view, base_offset in views_and_offsets
            )
            result.append(DestinationSegment(((r0, r1), col_slice), destinations))
    return tuple(result)
