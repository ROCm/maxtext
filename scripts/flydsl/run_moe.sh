#!/usr/bin/env bash
# MoE training in MaxText on AMD Instinct MI355X, two recipes from one script:
#   RECIPE=bf16   BF16 baseline: Transformer Engine grouped-GEMM experts, Primus-Turbo DeepEP dropless dispatch,
#                 one process per GPU.
#   RECIPE=mxfp8  FlyDSL MXFP8 experts through jax-flydsl, Primus-Turbo DeepEP dropless dispatch, MXFP8 weight
#                 all-gather across nodes, one process per node driving its GPUs.
# Both: expert parallelism within a node, FSDP across nodes, the same XLA, RCCL, data and schedule settings.
#
# Run once on every node:
#   RECIPE=mxfp8 MODEL=gptoss NNODES=2 NODE_RANK=<0..1> COORDINATOR=<node 0 address> \
#   MAXTEXT_DIR=<checkout> OUTPUT_DIR=<new dir> DATASET=c4 C4_FILES='<glob>' TOKENIZER=<dir> STEPS=750 LAYERS=12 \
#   bash run_moe.sh
#
# Required:
#   RECIPE        bf16 | mxfp8
#   MODEL         deepseek | gptoss
#   NNODES, NODE_RANK, COORDINATOR (address of node 0, reachable on COORDINATOR_PORT, default 1234)
#   MAXTEXT_DIR   bf16:  a ROCm/maxtext checkout whose Transformer Engine expert path has DeepEP dispatch (the
#                        jax_aiter_mxfp4_* settings below)
#                 mxfp8: ROCm/maxtext branch flydsl-mxfp8/deepseek-v3 or flydsl-mxfp8/gpt-oss
#   OUTPUT_DIR    new directory for logs, metrics and the compilation cache
#   bf16 only:    JAX_OVERLAY, a directory holding JAX 0.11.2 (jax, jaxlib, jax-rocm10-plugin, jax-rocm10-pjrt),
#                 installed with python3 -m pip install --no-deps --target "$JAX_OVERLAY". For deepseek also
#                 TE_OVERRIDE, a directory with the usercustomize.py that sets the TE GEMM workspace size.
#   mxfp8 only:   JAX_FLYDSL, a jax-flydsl checkout (setup.sh clones commit aa7f620); FlyDSL and a PyTorch build installed
# Optional:
#   DATASET synthetic (default) or c4, with C4_FILES (glob of allenai/c4 en train shards) and TOKENIZER
#   BATCH (per GPU, default 4)  STEPS (default 30)  LAYERS (default: full model)  GPUS_PER_NODE (default 8)
#   GATHER on (default) | off: mxfp8 only, the MXFP8 weight all-gather across nodes
#   TE_SITE: a Transformer Engine for JAX install to put on PYTHONPATH (required for bf16; mxfp8 needs it for
#           attention=cudnn_flash_te). scripts/flydsl/setup.sh builds one.
# The network is not set here: export NCCL_NET=IB, NCCL_IB_HCA, NCCL_IB_GID_INDEX and NCCL_SOCKET_IFNAME for your fabric.
set -euo pipefail
: "${RECIPE:?set RECIPE to bf16 or mxfp8}" "${MODEL:?set MODEL to deepseek or gptoss}"
: "${NNODES:?set NNODES}" "${NODE_RANK:?set NODE_RANK}" "${COORDINATOR:?set COORDINATOR}"
: "${MAXTEXT_DIR:?set MAXTEXT_DIR}" "${OUTPUT_DIR:?set OUTPUT_DIR}"
COORDINATOR_PORT="${COORDINATOR_PORT:-1234}" GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
DATASET="${DATASET:-synthetic}" BATCH="${BATCH:-4}" STEPS="${STEPS:-30}" GATHER="${GATHER:-on}"
EXTRA_ARGS=() EXTRA_PYTHONPATH="" NVTE_CK_IS_V3_ATOMIC_FP32=0

case "${MODEL}" in
  deepseek)
    MODEL_NAME=deepseek3-671b LAYERS="${LAYERS:-61}" ADD_BOS=true
    if [[ "${RECIPE}" == bf16 ]]; then
      # The baseline's DeepSeek settings: a larger TE GEMM workspace, and on C4 padded V heads with FP32 atomics.
      export MXFP4_PROJ_TE_GEMM_WORKSPACE_MIB=128
      : "${TE_OVERRIDE:?set TE_OVERRIDE to the TE workspace override directory}"
      test -r "${TE_OVERRIDE}/usercustomize.py"; EXTRA_PYTHONPATH="${TE_OVERRIDE}:"
      [[ "${DATASET}" == c4 ]] && { EXTRA_ARGS+=(cudnn_te_pad_v_head_dim=true); NVTE_CK_IS_V3_ATOMIC_FP32=1; }
    else
      EXTRA_ARGS+=(attention=flydsl_flash use_flydsl_glu_epilogue=true prefuse_moe_weights=true first_num_dense_layers=3
        n_routing_groups=-1 topk_routing_group=-1 routed_bias_update_rate=0.0 float32_gate_logits=false
        norm_topk_prob=false rope_factor=40 max_position_embeddings=163840)
    fi ;;
  gptoss)
    MODEL_NAME=gpt-oss-120b LAYERS="${LAYERS:-36}" ADD_BOS=true
    [[ "${RECIPE}" == mxfp8 ]] && EXTRA_ARGS+=(attention=cudnn_flash_te use_flydsl_glu_epilogue=false prefuse_moe_weights=false) ;;
  *) echo "MODEL must be deepseek or gptoss; got ${MODEL}" >&2; exit 2 ;;
esac

case "${DATASET}" in
  synthetic) DATA_ARGS=(dataset_type=synthetic hf_path=allenai/c4 hf_data_dir=en) ;;
  c4)
    : "${C4_FILES:?set C4_FILES to a glob of C4 train shards}" "${TOKENIZER:?set TOKENIZER to a Hugging Face tokenizer directory}"
    compgen -G "${C4_FILES}" >/dev/null || { echo "no file matches C4_FILES=${C4_FILES}" >&2; exit 2; }
    test -r "${TOKENIZER}/tokenizer.json"
    DATA_ARGS=(dataset_type=hf hf_path=json "hf_train_files=${C4_FILES}" tokenizer_type=huggingface
      "tokenizer_path=${TOKENIZER}" enable_data_shuffling=false "add_bos=${ADD_BOS}" add_eos=true) ;;
  *) echo "DATASET must be synthetic or c4; got ${DATASET}" >&2; exit 2 ;;
esac

case "${RECIPE}" in
  bf16)
    : "${JAX_OVERLAY:?set JAX_OVERLAY to a directory holding JAX 0.11.2}"
    : "${TE_SITE:?set TE_SITE to a Transformer Engine for JAX install (setup.sh builds one)}"
    export PYTHONPATH="${JAX_OVERLAY}:${EXTRA_PYTHONPATH}${TE_SITE}:${MAXTEXT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
    RECIPE_ARGS=(attention=cudnn_flash_te moe_local_expert_backend=default use_te_grouped_gemm=true
      jax_aiter_mxfp4_dedup_dispatch=true jax_aiter_mxfp4_dedup_deepep=true
      jax_aiter_mxfp4_dropless_tiers=true ragged_buffer_factor=2.0 jax_aiter_mxfp4_overflow_buffer_factor=1.0
      jax_aiter_mxfp4_dedup_recompute_tier_switch=true jax_aiter_mxfp4_fresh_a2a_buffers=true
      jax_aiter_mxfp4_dedup_skip_unread_zeroing=true jax_aiter_mxfp4_check_route_capacity=false) ;;
  mxfp8)
    : "${JAX_FLYDSL:?set JAX_FLYDSL to a jax-flydsl checkout}"
    export PYTHONPATH="${MAXTEXT_DIR}/src:${JAX_FLYDSL}${TE_SITE:+:${TE_SITE}}${PYTHONPATH:+:${PYTHONPATH}}"
    RECIPE_ARGS=(use_flydsl_moe=true ragged_buffer_factor=2.0
      "flydsl_mxfp8_fsdp_weight_gather=$([[ ${GATHER} == on ]] && echo true || echo false)") ;;
  *) echo "RECIPE must be bf16 or mxfp8; got ${RECIPE}" >&2; exit 2 ;;
esac

if compgen -G "${OUTPUT_DIR}/rank-*/train.log" >/dev/null && [[ -e "${OUTPUT_DIR}/rank-$((NODE_RANK * GPUS_PER_NODE))/train.log" || -e "${OUTPUT_DIR}/rank-${NODE_RANK}/train.log" ]]; then
  echo "${OUTPUT_DIR} already holds a run; choose a new OUTPUT_DIR" >&2; exit 2
fi
mkdir -p "${OUTPUT_DIR}/jax_cache"

export XLA_FLAGS="--xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl=false \
--xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel=false \
--xla_gpu_disable_async_collectives=RAGGEDALLTOALL,ALLTOALL \
--xla_gpu_allow_ragged_all_to_all_nccl_send_recv_fallback=true \
--xla_gpu_enable_command_buffer= --xla_gpu_command_buffer_update_mode=ALWAYS_UPDATE \
--xla_gpu_all_gather_combine_threshold_bytes=8589934592 \
--xla_gpu_reduce_scatter_combine_threshold_bytes=8589934592 \
--xla_gpu_enable_cub_radix_sort=false --xla_gpu_enable_latency_hiding_scheduler=true \
--xla_gpu_enable_pipelined_all_gather=true --xla_gpu_experimental_parallel_collective_overlap_limit=2 \
--xla_gpu_enable_nccl_comm_splitting=false --xla_gpu_force_compilation_parallelism=8 \
--xla_enable_hlo_sharding_v3=false"
export JAX_PLATFORMS=rocm,cpu
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=xla_gpu_per_fusion_autotune_cache_dir
export JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=false JAX_SHARE_BINARY_BETWEEN_HOSTS=false
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_MEM_FRACTION=.90 XLA_PYTHON_CLIENT_PREALLOCATE=true
export HSA_NO_SCRATCH_RECLAIM=1 HSA_FORCE_FINE_GRAIN_PCIE=1 HIP_FORCE_DEV_KERNARG=1 GPU_MAX_HW_QUEUES=2
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" NCCL_LAUNCH_ORDER_IMPLICIT=0 NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_IB_DISABLE=0 NCCL_IB_MERGE_NICS=0 NCCL_CROSS_NIC=0
export RCCL_DIRECT_REDUCE_SCATTER_DISABLE=1
export NVTE_FRAMEWORK=jax NVTE_ALLOW_NONDETERMINISTIC_ALGO=1 NVTE_FUSED_ATTN=1 NVTE_FUSED_ATTN_CK=1
export NVTE_FUSED_ATTN_AOTRITON=0 NVTE_CK_USES_BWD_V3=1 NVTE_CK_USES_FWD_V3=1
export NVTE_CK_IS_V3_ATOMIC_FP32 NVTE_CK_HOW_V3_BF16_CVT=2

[[ -n "${DRY_RUN:-}" ]] || python3 -c 'import maxtext, sys; sys.exit(0 if maxtext.__file__.startswith(sys.argv[1]) else "MAXTEXT_DIR is not the MaxText on the path")' "${MAXTEXT_DIR}/src/"

TRAIN=(
  python3 -u -m maxtext.trainers.pre_train.train "${MAXTEXT_DIR}/src/maxtext/configs/base.yml"
  "run_name=$(basename "${OUTPUT_DIR}")" "base_output_directory=${OUTPUT_DIR}/maxtext"
  "jax_cache_dir=${OUTPUT_DIR}/jax_cache" skip_jax_distributed_system=false
  jax_distributed_initialization_timeout=1800 hardware=gpu
  enable_checkpointing=false save_checkpoint_on_completion=false async_checkpointing=false
  log_period=1 log_config=false "model_name=${MODEL_NAME}" "base_num_decoder_layers=${LAYERS}"
  "steps=${STEPS}" "per_device_batch_size=${BATCH}" remat_policy=full
  override_model_config=true use_iota_embed=true "${DATA_ARGS[@]}"
  packing=true max_segments_per_seq=32 optimizer_memory_host_offload=false scan_layers=true
  param_scan_axis=1 logits_dot_in_fp32=false dtype=bfloat16 weight_dtype=bfloat16
  max_target_length=4096 learning_rate_schedule_steps=2000
  ici_expert_parallelism="${GPUS_PER_NODE}" ici_fsdp_parallelism=1 ici_data_parallelism=1
  dcn_fsdp_parallelism="${NNODES}" dcn_data_parallelism=1
  shardy=true sparse_matmul=true megablox=false capacity_factor=-1
  "${RECIPE_ARGS[@]}" "${EXTRA_ARGS[@]}"
)
{
  date -u
  echo "host=$(hostname) node=${NODE_RANK}/${NNODES} recipe=${RECIPE} model=${MODEL} dataset=${DATASET} batch=${BATCH} steps=${STEPS}"
  printf 'command='; printf '%q ' "${TRAIN[@]}"; printf '\n'
  env | sort | grep -E '^(XLA_|NCCL_|RCCL_|JAX_|HSA_|HIP_|GPU_|NVTE_|MXFP4_|PYTHONPATH)'
} | tee "${OUTPUT_DIR}/command-node${NODE_RANK}.txt"
[[ -n "${DRY_RUN:-}" ]] && exit 0

cd "${MAXTEXT_DIR}"
if [[ "${RECIPE}" == mxfp8 ]]; then
  # One process per node: jax-flydsl and DeepEP drive the node's GPUs from one process.
  mkdir -p "${OUTPUT_DIR}/rank-${NODE_RANK}"
  unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
  JAX_COORDINATOR_IP="${COORDINATOR}" JAX_COORDINATOR_PORT="${COORDINATOR_PORT}" NNODES="${NNODES}" NODE_RANK="${NODE_RANK}" \
    PYTHONUNBUFFERED=1 "${TRAIN[@]}" "metrics_file=${OUTPUT_DIR}/rank-${NODE_RANK}/metrics.txt" 2>&1 \
    | tee "${OUTPUT_DIR}/rank-${NODE_RANK}/train.log"
  exit "${PIPESTATUS[0]}"
fi

# One process per GPU: TE's grouped GEMM syncs group sizes to the host inside its FFI, which deadlocks when one
# process drives several GPUs. MaxText maps SLURM_STEP_GPUS to the process's local device.
WORLD_SIZE=$((NNODES * GPUS_PER_NODE)) CPUS_PER_RANK=$(($(nproc) / GPUS_PER_NODE))
pids=()
for ((local_rank = 0; local_rank < GPUS_PER_NODE; local_rank++)); do
  rank=$((NODE_RANK * GPUS_PER_NODE + local_rank)); first_cpu=$((local_rank * CPUS_PER_RANK))
  mkdir -p "${OUTPUT_DIR}/rank-${rank}"
  (
    unset CUDA_VISIBLE_DEVICES
    JAX_COORDINATOR_IP="${COORDINATOR}" JAX_COORDINATOR_PORT="${COORDINATOR_PORT}" \
    NNODES="${WORLD_SIZE}" NODE_RANK="${rank}" SLURM_STEP_GPUS="${local_rank}" PYTHONUNBUFFERED=1 \
      taskset -c "${first_cpu}-$((first_cpu + CPUS_PER_RANK - 1))" \
      "${TRAIN[@]}" "metrics_file=${OUTPUT_DIR}/rank-${rank}/metrics.txt" 2>&1 \
      | tee "${OUTPUT_DIR}/rank-${rank}/train.log" | sed -u "s/^/[g${rank}] /"
  ) &
  pids+=("$!")
done
status=0
for ((i = 0; i < GPUS_PER_NODE; i++)); do wait "${pids[i]}" || { echo "global rank $((NODE_RANK * GPUS_PER_NODE + i)) failed" >&2; status=1; }; done
echo "node ${NODE_RANK} exit ${status}; logs in ${OUTPUT_DIR}/rank-*/train.log"
exit "${status}"
