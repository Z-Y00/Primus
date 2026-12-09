# Muse Spark 1-GPU proxy measurements (BF16 / MXFP8)

How the BF16 and MXFP8 1-GPU proxies were measured: the A/B of the optimization switches, MBS 1 and MBS 2, and the
profiles split per layer type.

## Code

- **Primus:** this branch.
  - Base: `dev/mi455x_v8` after #1631.
  - Plus draft #1637: `grad_accum_batch_small`, `muse_spark_norm_wgrad_accum`, `muse_spark_router_bf16x3_gemm`.
  - Plus a cherry-pick of #1597 (`light_log_sync`, from `main`).
  - Megatron-LM is the `third_party/Megatron-LM` submodule at its pinned commit.
- **Primus-Turbo:** `AMD-AGI/Primus-Turbo` `dev/mi455x_v8` at `71451334`, with its three submodules at the commits it pins.

## Container

Start from the Primus CI image `primus_ci_623abba_20261208` and override Primus-Turbo and flydsl:

```bash
docker run -d --name <ctr> --network host --ipc host --group-add video --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --shm-size 64G --device /dev/kfd --device /dev/dri \
  -v <host dir with both trees>:/workspace <image> sleep infinity

# Primus-Turbo from source, for gfx1250 (no GPU needed for the build)
docker exec -w /workspace/Primus-Turbo -e GPU_ARCHS=gfx1250 -e PYTORCH_ROCM_ARCH=gfx1250 \
  -e PRIMUS_TURBO_FRAMEWORK=PYTORCH -e MAX_JOBS=64 <ctr> bash -lc \
  "pip uninstall -y primus_turbo; pip install --no-build-isolation --no-deps -v -e ."

# flydsl 0.3.4.1: Primus-Turbo's gfx1250 FlyDSL attention needs >=0.3.4.1,<0.3.5. With the image's flydsl 0.5.x it
# declines and the dispatcher falls back to AITER attention, which faults on gfx1250. The image's AITER then no longer
# imports (it wants flydsl >= 0.5); the proxies do not need it.
docker exec <ctr> pip install --no-deps flydsl==0.3.4.1
```

## Runs

`measure_1gpu_proxy.sh` runs batches of short trainings in the container. With `LOCK` set, each batch runs under one
GPU-lock acquisition.

| batch | what it runs |
|---|---|
| `ab_bf16` | BF16 on top of #1637's three switches: each of `embedding_rows_grad`, Inductor `combo_kernels`, `light_log_sync`, then all of them |
| `ab_mxfp8` | MXFP8: #1637's switches one by one and together, then the same three additions |
| `mbs2` | MBS 2 (GBS 4), flags off and everything on, both precisions |
| `profiles` | flags off, MBS 1 and MBS 2, both precisions |
| `opbench` | the dense and grouped GEMMs alone at the proxy shapes (`bench_ops_1gpu_proxy.py`) |

The `ab_*` and `mbs2` batches run two interleaved reps of 30 iterations; the `ab_*` batches first do one warm-up
run, which compiles.

```bash
CONTAINER=<ctr> PRIMUS_DIR=/workspace/Primus OUT=./logs LOCK="gpulock run -g 0 --" \
  bash examples/megatron/models/muse-spark/repro/measure_1gpu_proxy.sh ab_bf16 ab_mxfp8 mbs2 profiles
```

`bench_ops_1gpu_proxy.py` runs one layer's GEMMs, at MBS 1 and MBS 2, in isolation:
- the dense linears (QKV + output gate, output, both latent projections);
- the expert grouped GEMMs (FC1, FC2; 64 experts, top-8, rows split evenly).

It uses torch's linear (BF16), Primus-Turbo `gemm_fp8` / `grouped_gemm` / `grouped_gemm_fp8` (MXFP8 config), and
splits their kernels with `trace_layer_split.py`'s rules into fwd / dgrad / wgrad / quantization, per layer per
micro-batch. Its wgrad writes a fresh gradient: the proxy's in-epilogue accumulation into the fp32 `main_grad` is not
included. Primus-Turbo's `benchmark/ops/training/bench_grouped_gemm_variable_k_accum_gfx1250.py` measures it for the
BF16 grouped wgrad.

## Reading the results

- **Step time:** the mean of `elapsed time per iteration (ms)` over iterations 11-30 of each log.
- **Loss:** the `lm loss` sequence of a run, compared between reps and against flags off.
  - `grad_accum_batch_small` is bitwise identical to flags off.
  - `muse_spark_norm_wgrad_accum` and `muse_spark_router_bf16x3_gemm` change the last bits but repeat bitwise.
- **Per layer type:** `python3 trace_layer_split.py <run>/.../*.pt.trace.json.gz`. It prints ms per profiled step for:
  - dense GEMMs, expert grouped GEMMs and the LM head, each split into fwd / dgrad / wgrad;
  - the separate fp32 `main_grad` adds;
  - the quantizers;
  - the attention core, fwd and bwd.

  Divide by 4 layers x 2 micro-batches for ms per layer per micro-batch.
