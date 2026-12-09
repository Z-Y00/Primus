#!/bin/bash
# Muse Spark 1-GPU proxy measurements (BF16 and MXFP8), batched: each batch runs several short trainings back to back
# in one container (and, with LOCK set, under one GPU lock). See README.md for the environment.
#
#   CONTAINER=<name>   docker container with this Primus tree, Primus-Turbo and flydsl as in README.md (required)
#   PRIMUS_DIR=<path>  this Primus tree inside the container (required)
#   OUT=<path>         host directory for the logs (default: ./muse_proxy_logs)
#   WS=<path>          workspace for the runs' outputs inside the container (default: $PRIMUS_DIR/output/muse_proxy)
#   LOCK="<cmd> --"    optional wrapper per batch, e.g. LOCK="gpulock run -g 0 --"
#   REPS="1 2"         reps of the ab_* / mbs2 batches (e.g. REPS=1, then WARM=0 REPS=2, to keep each batch short)
#   WARM=1             the ab_* batches start with one compiling run (not measured); WARM=0 skips it
#   WITH_OPBENCH=1     the profiles batch also runs opbench in the same lock (0: not)
#
#   measure_1gpu_proxy.sh <batch>... ; batches: ab_bf16 ab_mxfp8 mbs2 profiles opbench combo  (ab_*: MBS 1, two reps
#   interleaved; opbench: the GEMMs alone at the proxy shapes, bench_ops_1gpu_proxy.py)
set -u
: "${CONTAINER:?set CONTAINER}" "${PRIMUS_DIR:?set PRIMUS_DIR}"
OUT=${OUT:-./muse_proxy_logs}
WS=${WS:-$PRIMUS_DIR/output/muse_proxy}
LOCK=${LOCK:-}
mkdir -p "$OUT"
CFG=examples/megatron/configs/MI455X/muse_spark_816B_A42B
BF16=$CFG-BF16-pretrain-1gpu-proxy.yaml
MXFP8=$CFG-MXFP8-pretrain-1gpu-proxy.yaml
ALL3="--grad_accum_batch_small True --muse_spark_norm_wgrad_accum True --muse_spark_router_bf16x3_gemm True"
EMB="--embedding_rows_grad True"
LLS="--light_log_sync True"
COMBO="TORCHINDUCTOR_COMBO_KERNELS=1"

run() {  # run <tag> <config> <mbs> <iters> <env assignments...> -- <extra args>
  local tag=$1 cfg=$2 m=$3 it=$4; shift 4
  local envs=()
  # through primus-cli's own --env: it builds the training process's environment, so docker exec -e does not reach it
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=(--env "$1"); shift; done
  [ $# -gt 0 ] && shift
  docker exec -w "$PRIMUS_DIR" -e HIP_VISIBLE_DEVICES=0 -e GPUS_PER_NODE=1 -e MBS=$m -e GBS=$((2 * m)) \
    -e TRAIN_ITERS=$it -e PRIMUS_WORKSPACE=$WS/$tag "$CONTAINER" timeout ${TMO:-300} \
    bash ./runner/primus-cli direct ${envs[@]+"${envs[@]}"} -- train pretrain --config $cfg "$@" > "$OUT/$tag.log" 2>&1
  echo "$tag EXIT $?"
}
prof() {  # prof <tag> <config> <mbs> <extra args>
  local tag=$1 cfg=$2 m=$3; shift 3
  run $tag $cfg $m 14 -- "$@" --profile True --use_pytorch_profiler True --profile_step_start 10 \
    --profile_step_end 12 --torch_profiler_with_stack False
}

batch() {
  case "$1" in
  ab_bf16)  # on top of #1637's three flags: each of embedding_rows_grad / combo_kernels / light_log_sync, then all
    [ "${WARM:-1}" = 0 ] || TMO=600 run bf16_warm $BF16 1 14 -- $ALL3  # compiles; not measured
    for r in ${REPS:-1 2}; do
      run bf16_all3_r$r $BF16 1 30 -- $ALL3
      run bf16_emb_r$r $BF16 1 30 -- $ALL3 $EMB
      run bf16_combo_r$r $BF16 1 30 $COMBO -- $ALL3
      run bf16_lls_r$r $BF16 1 30 -- $ALL3 $LLS
      run bf16_all_r$r $BF16 1 30 $COMBO -- $ALL3 $EMB $LLS
    done ;;
  ab_mxfp8)  # #1637's flags one by one and together, then the same three additions
    [ "${WARM:-1}" = 0 ] || TMO=600 run mxfp8_warm $MXFP8 1 14  # compiles; not measured
    for r in ${REPS:-1 2}; do
      run mxfp8_off_r$r $MXFP8 1 30
      run mxfp8_small_r$r $MXFP8 1 30 -- --grad_accum_batch_small True
      run mxfp8_norm_r$r $MXFP8 1 30 -- --muse_spark_norm_wgrad_accum True
      run mxfp8_router_r$r $MXFP8 1 30 -- --muse_spark_router_bf16x3_gemm True
      run mxfp8_all3_r$r $MXFP8 1 30 -- $ALL3
      run mxfp8_emb_r$r $MXFP8 1 30 -- $ALL3 $EMB
      run mxfp8_combo_r$r $MXFP8 1 30 $COMBO -- $ALL3
      run mxfp8_lls_r$r $MXFP8 1 30 -- $ALL3 $LLS
      run mxfp8_all_r$r $MXFP8 1 30 $COMBO -- $ALL3 $EMB $LLS
    done ;;
  mbs2)  # MBS 2 (GBS 4): flags off and #1637's three flags, both precisions, two reps
    for r in ${REPS:-1 2}; do
      run bf16_mbs2_off_r$r $BF16 2 30
      run bf16_mbs2_all3_r$r $BF16 2 30 -- $ALL3
      run mxfp8_mbs2_off_r$r $MXFP8 2 30
      run mxfp8_mbs2_all3_r$r $MXFP8 2 30 -- $ALL3
    done ;;
  profiles)  # flags off, for the per-layer breakdown (trace_layer_split.py)
    prof prof_bf16_mbs1 $BF16 1
    prof prof_mxfp8_mbs1 $MXFP8 1
    prof prof_bf16_mbs2 $BF16 2
    prof prof_mxfp8_mbs2 $MXFP8 2
    [ "${WITH_OPBENCH:-1}" = 0 ] || { batch opbench && touch "$OUT/.opbench_done"; } ;;
  combo)  # Inductor combo_kernels on top of #1637's flags, both precisions, two reps (one compiling run each first)
    TMO=600 run bf16_combofix_warm $BF16 1 14 $COMBO -- $ALL3
    TMO=600 run mxfp8_combofix_warm $MXFP8 1 14 $COMBO -- $ALL3
    for r in ${REPS:-1 2}; do
      run bf16_combofix_all3_r$r $BF16 1 30 -- $ALL3
      run bf16_combofix_r$r $BF16 1 30 $COMBO -- $ALL3
      run mxfp8_combofix_all3_r$r $MXFP8 1 30 -- $ALL3
      run mxfp8_combofix_r$r $MXFP8 1 30 $COMBO -- $ALL3
    done ;;
  opbench)  # the dense and grouped GEMMs alone, BF16 and MXFP8, MBS 1 and 2 (tokens 4096 / 8192)
    docker exec -w "$PRIMUS_DIR" -e HIP_VISIBLE_DEVICES=0 "$CONTAINER" timeout ${TMO:-600} python3 \
      examples/megatron/models/muse-spark/repro/bench_ops_1gpu_proxy.py --tokens 4096 8192 \
      --json "$WS/opbench.json" > "$OUT/opbench.log" 2>&1
    echo "opbench EXIT $?" ;;
  *) echo "unknown batch $1"; return 2 ;;
  esac
}

if [ "${1:-}" = "--inner" ]; then
  shift
  batch "$@"
  exit
fi
for b in "$@"; do
  if [ "$b" = opbench ] && [ -e "$OUT/.opbench_done" ]; then
    echo "opbench already ran with the profiles batch; skipped"
    continue
  fi
  if [ -n "$LOCK" ]; then
    $LOCK bash "$0" --inner "$b"
  else
    batch "$b"
  fi
done
