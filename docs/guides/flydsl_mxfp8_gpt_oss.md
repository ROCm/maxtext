# FlyDSL MXFP8 training: GPT-OSS-120B

This branch trains GPT-OSS-120B with the routed experts on [jax-flydsl](https://github.com/ROCm/jax-flydsl)'s MXFP8 grouped
GEMMs. Everything outside the routed experts stays BF16.

## Settings

| Setting | What it does |
|---|---|
| `use_flydsl_moe=true` | MXFP8 FlyDSL grouped GEMMs for the routed experts, DeepEP token exchange inside each node, dropless expert tiers |
| `ragged_buffer_factor=2.0` | Expert buffer size, as a multiple of the evenly balanced load; tokens beyond it run in overflow tiers |
| `flydsl_mxfp8_fsdp_weight_gather=true` | Quantize each GPU's FSDP slice of the expert weights to MXFP8 before the all-gather across nodes |


GPT-OSS keeps Transformer Engine attention (`attention=cudnn_flash_te`) for its sinks and sliding window, and runs gate
and up as separate GEMMs: its clamped GLU and expert biases (`mlp_bias`) do not fit the fused SwiGLU GEMM. The biases are
added outside the kernel. Its hidden size of 2,880 is padded inside the op to the 128-wide tile.

Required alongside them: `sparse_matmul=true megablox=false dtype=bfloat16`, `ici_expert_parallelism` equal to the
GPUs per node (2 to 8), `dcn_expert_parallelism=1` and tensor parallelism 1. The config validator rejects other
combinations with a message naming the setting.

## Set up a node

Start from the public ROCm JAX image and run the setup script once. It installs the exact package versions of the
measured runs and builds the two native dependencies, in about 20 minutes:

```bash
docker run -it --network=host --ipc=host --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined -v $HOME:$HOME rocm/jax:rocm7.14-jax0.10.0-py3.12 bash
git clone -b flydsl-mxfp8/gpt-oss https://github.com/ROCm/maxtext.git ~/maxtext
JAX_FLYDSL_REPO=<jax-flydsl git URL> bash ~/maxtext/scripts/flydsl/setup.sh ~/flydsl-moe
```

| Step | What it installs |
|---|---|
| Python packages | `scripts/flydsl/requirements-flydsl.txt`, every package pinned: JAX 0.11.1 with the ROCm plugin, Flax 0.12.10, Tokamax 0.0.16, and the rest of what MaxText imports |
| jax-flydsl | Cloned at commit aa7f620, with FlyDSL 0.3.2 and a CPU build of PyTorch, which FlyDSL imports |
| Primus-Turbo | v0.6.0, the JAX backend with DeepEP, built from source without the CK grouped GEMMs (`primus-turbo-ck-off.patch`) |
| Transformer Engine | ROCm/TransformerEngine commit 9d36d50, built from source, for `attention=cudnn_flash_te` |

It ends with `SETUP_OK` and the three paths to pass to `run_moe.sh` (`MAXTEXT_DIR`, `JAX_FLYDSL`, `TE_SITE`). For
multi-node runs, also install your network's RDMA libraries in the container (on AMD Pensando Pollara NICs, the AINIC
`ionic` provider). Run everything from outside `/workspace`: the image keeps a JAX source tree there that shadows the
installed JAX.

## Launch

`scripts/flydsl/run_moe.sh` runs both recipes of the comparison with the same settings: `RECIPE=mxfp8` (this
branch) and `RECIPE=bf16` (the Transformer Engine baseline, see below). Run it once on every node:

```bash
RECIPE=mxfp8 MODEL=gptoss NNODES=2 NODE_RANK=<0 or 1> COORDINATOR=<node 0 address> \
MAXTEXT_DIR=$PWD JAX_FLYDSL=~/flydsl-moe/jax-flydsl TE_SITE=~/flydsl-moe/te_site OUTPUT_DIR=<new dir> \
DATASET=c4 C4_FILES='<glob of allenai/c4 en train shards>' TOKENIZER=<tokenizer dir> LAYERS=12 STEPS=750 \
bash scripts/flydsl/run_moe.sh
```

The header of the script lists every variable. `DRY_RUN=1` prints the resolved command and stops.

## The BF16 baseline

`RECIPE=bf16` reproduces the Transformer Engine BF16 baseline of the results below. It needs what this branch and
`setup.sh` do not provide: a MaxText checkout whose Transformer Engine expert path has DeepEP dispatch (the
`jax_aiter_mxfp4_*` settings in `run_moe.sh`), passed as `MAXTEXT_DIR`; and JAX 0.11.2 in a directory passed as `JAX_OVERLAY`. It runs one
process per GPU, as Transformer Engine's grouped GEMM requires.

## Results

Two nodes of eight MI355X GPUs, 750 steps of packed C4, batch 4 sequences of 4,096 tokens per GPU, mean step time over
steps 50 to 749. Measured with the same kernels and settings on the earlier branch `flydsl-mxfp8-opt` at ab8a0e9c0.

| Model | BF16 baseline | FlyDSL MXFP8 | Speedup | Loss difference (per step, steps 50 to 749) |
|---|---:|---:|---:|---:|
| GPT-OSS-120B, 12 of 36 layers | 1.89 s | 1.51 s | 1.25× | −0.005 (within noise) |

Measured without the debug drop check, which these branches do not have.

## Limits

- Not yet run on two nodes from this branch. In a local 8-GPU test it trains with the same loss as the earlier branch,
  but 7 to 12% slower per step; the cause is not yet known.
- One process per node. Expert parallelism must span the GPUs of one node (2 to 8); tensor parallelism is not supported.
- Gate and up run as separate GEMMs (the clamped GLU and expert biases do not fit the fused SwiGLU GEMM). Attention stays
  on Transformer Engine, for its sinks and sliding window.
- Checkpointing was not tested. `requirements-flydsl.txt` pins orbax-checkpoint 0.12.7, older than MaxText's requirement.
- Multi-node runs need the network's RDMA libraries in the container; `setup.sh` does not install them.
