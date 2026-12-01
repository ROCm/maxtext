# SPDX-License-Identifier: Apache-2.0
"""`_expert_bias_rows` matches a plain gather in value and gradient."""

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.layers.moe import _expert_bias_rows


def _reference(bias, group_sizes, rows):
  ends = jnp.cumsum(group_sizes.astype(jnp.int32))
  expert = jnp.searchsorted(ends, jnp.arange(rows, dtype=jnp.int32), side="right")
  return bias.at[expert].get(mode="fill", fill_value=0)


def test_value_and_grad_match_gather():
  key_b, key_g = jax.random.split(jax.random.PRNGKey(0))
  bias = jax.random.normal(key_b, (4, 160), jnp.float32).astype(jnp.bfloat16)
  group_sizes = jnp.array([5, 0, 7, 3], jnp.int32)
  rows = 20  # 15 grouped rows and a 5-row tail
  cot = jax.random.normal(key_g, (rows, 160), jnp.float32).astype(jnp.bfloat16)

  def loss(fn, b):
    return jnp.sum(fn(b, group_sizes, rows).astype(jnp.float32) * cot.astype(jnp.float32))

  np.testing.assert_array_equal(_expert_bias_rows(bias, group_sizes, rows), _reference(bias, group_sizes, rows))
  got = jax.grad(lambda b: loss(_expert_bias_rows, b))(bias)
  # Reference in f32: the bf16 scatter-add rounds after every row, the one-hot GEMM only once at the end.
  want = jax.grad(lambda b: loss(_reference, b))(bias.astype(jnp.float32))
  np.testing.assert_allclose(got.astype(np.float32), want, rtol=1e-2, atol=1e-2)
  assert not np.any(np.asarray(got[1], np.float32)), "an empty expert gets no gradient"
