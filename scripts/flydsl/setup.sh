#!/usr/bin/env bash
# Sets up a fresh node for both recipes of run_moe.sh, from the public image rocm/jax:rocm7.14-jax0.10.0-py3.12.
#
#   docker run -it --network=host --ipc=host --device=/dev/kfd --device=/dev/dri --group-add video \
#     --security-opt seccomp=unconfined -v $HOME:$HOME rocm/jax:rocm7.14-jax0.10.0-py3.12 bash
#   bash <maxtext>/scripts/flydsl/setup.sh <work dir>        # about 25 minutes, most of it the two builds
#
# Installs into the image's Python, and clones and builds into <work dir> (default ~/flydsl-moe):
#   [1] Python packages at the versions of the measured runs (requirements-flydsl.txt): JAX 0.11.1 with its ROCm
#       plugin, Flax, Tokamax, Grain and the rest of what MaxText imports
#   [2] jax-flydsl, with FlyDSL 0.3.2 and a CPU build of PyTorch (FlyDSL imports torch)
#   [3] Primus-Turbo v0.6.0, JAX backend with DeepEP (built from source)
#   [4] Transformer Engine for JAX, ROCm/TransformerEngine commit 9d36d50, for attention=cudnn_flash_te (built from source)
# Then prints the variables to pass to run_moe.sh. Add the RDMA libraries of your network (for example the AMD AINIC
# ionic provider) to the image for multi-node runs; this script does not install them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAXTEXT_DIR="$(cd "${HERE}/../.." && pwd)"
WORK="$(mkdir -p "${1:-$HOME/flydsl-moe}" && cd "${1:-$HOME/flydsl-moe}" && pwd)"
PIP="python3 -m pip"
SP="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
ROCM_DEVEL="${SP}/_rocm_sdk_devel" ROCM_CORE="${SP}/_rocm_sdk_core"
JAX_FLYDSL_REPO="${JAX_FLYDSL_REPO:?set JAX_FLYDSL_REPO to the jax-flydsl git URL}"
JAX_FLYDSL_REF="${JAX_FLYDSL_REF:-aa7f620}"
# The image keeps a JAX source tree in /workspace/jax, its working directory, and Python puts the working directory
# first on the path, so `import jax` there picks up that tree instead of the installed JAX. Work from WORK instead.
cd "${WORK}"
echo "=== setup into ${WORK}, MaxText ${MAXTEXT_DIR}"

# [1] Python packages: the exact set of the measured runs (requirements-flydsl.txt, every package pinned), which
# includes JAX 0.11.1 with its ROCm plugin. MaxText's own requirements.txt asks for newer versions of some packages
# (orbax, for checkpointing) that these runs did not use.
${PIP} install -q -r "${HERE}/requirements-flydsl.txt"

# [2] jax-flydsl (installs FlyDSL from its pyproject range, PyTorch CPU, and itself in editable mode).
[ -d "${WORK}/jax-flydsl" ] || git clone -q "${JAX_FLYDSL_REPO}" "${WORK}/jax-flydsl"
git -C "${WORK}/jax-flydsl" checkout -q "${JAX_FLYDSL_REF}"
${PIP} install -q "flydsl==0.3.2"
bash "${WORK}/jax-flydsl/setup_env.sh"

# [3] Primus-Turbo, JAX backend with DeepEP. The CK grouped GEMMs are not used by either recipe, so the build skips
# CK; the image's ROCm SDK keeps headers under _rocm_sdk_devel/include and ships only a versioned libamdhip64.
PT="${WORK}/Primus-Turbo"
[ -d "${PT}" ] || git clone -q --branch v0.6.0 --depth 1 https://github.com/AMD-AGI/Primus-Turbo.git "${PT}"
git -C "${PT}" submodule update -q --init --depth 1 3rdparty/hipify_torch 3rdparty/hipkittens
mkdir -p "${PT}/3rdparty/composable_kernel" && touch "${PT}/3rdparty/composable_kernel/.placeholder"
git -C "${PT}" apply --check "${HERE}/primus-turbo-ck-off.patch" 2>/dev/null && git -C "${PT}" apply "${HERE}/primus-turbo-ck-off.patch"
${PIP} install -q pybind11
[ -e "${ROCM_CORE}/lib/libamdhip64.so" ] || ln -s "$(ls "${ROCM_CORE}"/lib/libamdhip64.so.* | head -1)" "${ROCM_CORE}/lib/libamdhip64.so"
HIDE="${WORK}/.hide_torch/torch"; mkdir -p "${HIDE}"; echo 'raise ImportError("torch hidden during the Primus-Turbo JAX build")' > "${HIDE}/__init__.py"
( cd "${PT}" && PYTHONPATH="${WORK}/.hide_torch" ROCM_PATH="${ROCM_DEVEL}" CPATH="${ROCM_DEVEL}/include" \
  CPLUS_INCLUDE_PATH="${ROCM_DEVEL}/include" LIBRARY_PATH="${ROCM_DEVEL}/lib" PRIMUS_TURBO_FRAMEWORK=JAX \
  PRIMUS_TURBO_BUILD_CK=0 GPU_ARCHS=gfx950 MAX_JOBS="${MAX_JOBS:-64}" ${PIP} install -q --no-build-isolation --no-deps . )

# [4] Transformer Engine for JAX at the commit of the measured runs.
TE="${WORK}/TransformerEngine"
[ -d "${TE}" ] || git clone -q https://github.com/ROCm/TransformerEngine.git "${TE}"
git -C "${TE}" checkout -q 9d36d50 && git -C "${TE}" submodule update -q --init --recursive
ls "${WORK}"/wheels/transformer_engine-*.whl >/dev/null 2>&1 || ( cd "${TE}" && ROCM_PATH="${ROCM_DEVEL}" ROCM_HOME="${ROCM_DEVEL}" HIP_PATH="${ROCM_DEVEL}" HIP_PLATFORM=amd \
  HIP_CLANG_PATH="${ROCM_DEVEL}/llvm/bin" HIP_DEVICE_LIB_PATH="${ROCM_DEVEL}/llvm/amdgcn/bitcode" \
  CC="${ROCM_DEVEL}/llvm/bin/clang" CXX="${ROCM_DEVEL}/llvm/bin/clang++" HIPCXX="${ROCM_DEVEL}/llvm/bin/clang++" \
  PATH="${ROCM_DEVEL}/bin:${ROCM_DEVEL}/llvm/bin:${PATH}" LD_LIBRARY_PATH="${ROCM_DEVEL}/lib:${ROCM_CORE}/lib:${ROCM_CORE}/lib/rocm_sysdeps/lib" \
  CMAKE_PREFIX_PATH="${ROCM_DEVEL}/lib/cmake" NVTE_FUSED_ATTN_AOTRITON=0 NVTE_FRAMEWORK=jax NVTE_ROCM_ARCH=gfx950 \
  NVTE_USE_ROCM=1 NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 MAX_JOBS="${MAX_JOBS:-64}" \
  ${PIP} wheel -q . --no-build-isolation --no-deps -w "${WORK}/wheels" )
[ -d "${WORK}/te_site/transformer_engine" ] || ${PIP} install -q --no-deps --target "${WORK}/te_site" "${WORK}"/wheels/transformer_engine-*.whl

# Check: every package imports, and the versions are the measured ones.
ROCM_PATH="${ROCM_DEVEL}" PYTHONPATH="${MAXTEXT_DIR}/src:${WORK}/jax-flydsl:${WORK}/te_site" python3 - <<'PY'
import importlib.metadata as m
import jax, flydsl, jax_flydsl, maxtext                      # noqa: F401
from primus_turbo.jax.lax.moe import moe_dispatch, setup     # noqa: F401
import transformer_engine.jax                                # noqa: F401
want = {"jax": "0.11.1", "jaxlib": "0.11.1", "flax": "0.12.10", "tokamax": "0.0.16", "flydsl": "0.3.2"}
got = {k: m.version(k) for k in want}
assert got == want, f"versions differ from the measured runs: {got}"
print("SETUP_OK", got, "devices:", jax.devices())
PY
cat <<MSG

Pass these to run_moe.sh:
  MAXTEXT_DIR=${MAXTEXT_DIR}
  JAX_FLYDSL=${WORK}/jax-flydsl
  TE_SITE=${WORK}/te_site
MSG
