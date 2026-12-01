# Copyright 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The expert matmuls of MaxText's routed MoE as FlyDSL MXFP8 grouped GEMMs.

Inputs are `[rows, K]` activations stacked by local expert, MaxText's `[G, K, N]` expert weights (contracting dim
first, which is the layout the ops take) and `[G + 1]` row offsets. Every op carries its own `custom_vjp`, pads K and N
to the kernel's tile size itself, and returns zeros in the rows past the last group.

A weight may also be the result of :func:`gather_mxfp8_weight`, the MXFP8 FSDP all-gather; the gathered variants of
the ops read it without quantizing again.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax_flydsl.ops.grouped_gemm_mxfp8 import (
    GatheredMXFP8Weight,
    gather_mxfp8_weight as _gather_mxfp8_weight,
    grouped_gemm_mxfp8,
    grouped_gemm_mxfp8_gate_up,
    grouped_gemm_mxfp8_gate_up_gathered,
    grouped_gemm_mxfp8_gathered,
    grouped_gemm_mxfp8_glu,
    grouped_gemm_mxfp8_glu_gathered,
    pack_glu_columns,
)


def group_offsets_from_sizes(group_sizes: jax.Array) -> jax.Array:
  """Per-expert row counts `[G]` -> the `[G + 1]` offsets the grouped GEMMs read."""
  return jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(group_sizes.astype(jnp.int32))])


def gather_mxfp8_weight(w: jax.Array, axis_name, shard_dim: int):
  """All-gather a `[G, K, N]` expert weight sharded on `shard_dim` as MXFP8, inside `shard_map`."""
  return _gather_mxfp8_weight(w.astype(jnp.bfloat16), axis_name, shard_dim)


def _gathered(w) -> bool:
  return isinstance(w, GatheredMXFP8Weight)


def experts(x: jax.Array, w, group_offsets: jax.Array) -> jax.Array:
  """`x @ w[g]` for the rows of each expert g: `[rows, K]` -> `[rows, N]`."""
  if _gathered(w):
    return grouped_gemm_mxfp8_gathered(x, w, group_offsets)
  return grouped_gemm_mxfp8(x, w.astype(x.dtype), group_offsets)


def gate_up(x: jax.Array, w0, w1, group_offsets: jax.Array) -> tuple[jax.Array, jax.Array]:
  """The gate and up projections, with `x` quantized once for both."""
  if _gathered(w0):
    return grouped_gemm_mxfp8_gate_up_gathered(x, w0, w1, group_offsets)
  return grouped_gemm_mxfp8_gate_up(x, w0.astype(x.dtype), w1.astype(x.dtype), group_offsets)


def glu(x: jax.Array, w_packed, group_offsets: jax.Array, clamp_limit: float | None) -> jax.Array:
  """`silu(gate) * up` from one GEMM on the packed `[G, K, 2I]` weight (see `pack_glu_columns`): `[rows, I]`."""
  if _gathered(w_packed):
    return grouped_gemm_mxfp8_glu_gathered(x, w_packed, group_offsets, clamp_limit)
  return grouped_gemm_mxfp8_glu(x, w_packed.astype(x.dtype), group_offsets, clamp_limit)


__all__ = [
    "experts",
    "gate_up",
    "gather_mxfp8_weight",
    "glu",
    "group_offsets_from_sizes",
    "pack_glu_columns",
]
