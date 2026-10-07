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

"""Lets Tokamax's Pallas Triton kernels run on AMD GPUs.

Tokamax reads `device.compute_capability` as an NVIDIA "major.minor" number, but ROCm reports
an architecture name such as "gfx950", so its capability checks raise before any kernel runs.
The kernels themselves compile and run on ROCm through the Pallas Triton backend.
"""

import functools
import types

from absl import flags
import jax


def _is_rocm(device) -> bool:
  return device.platform == "gpu" and str(getattr(device, "compute_capability", "")).startswith("gfx")


class _NumericCapabilityDevice:
  """A device view whose compute capability parses as a number, as Tokamax expects."""

  compute_capability = "8.0"

  def __init__(self, device):
    self._device = device

  def __getattr__(self, name):
    return getattr(self._device, name)


@functools.cache
def enable() -> bool:
  """Patches Tokamax's capability checks on ROCm. Returns whether it applied."""
  if not _is_rocm(jax.devices()[0]):
    return False
  from tokamax._src import gpu_utils, precision  # pylint: disable=import-outside-toplevel

  gpu_utils.has_triton_support = lambda device=None: True
  gpu_utils.has_mosaic_gpu_support = lambda device=None: False
  gpu_utils._compute_capability = lambda device=None: None  # pylint: disable=protected-access

  jax_view = types.ModuleType("jax_view")
  jax_view.__getattr__ = lambda name: getattr(jax, name)
  jax_view.devices = lambda *a, **k: [_NumericCapabilityDevice(d) for d in jax.devices(*a, **k)]
  precision.jax = jax_view

  # Tokamax reads its config through absl, which parses sys.argv on first access when the host
  # program never did, and rejects any flag absl does not know. Keep absl's defaults instead.
  if not flags.FLAGS.is_parsed():
    flags.FLAGS.mark_as_parsed()
  return True
