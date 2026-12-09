#!/usr/bin/env python3
"""Per-op benchmark of the Muse Spark 1-GPU proxy's GEMMs at its shapes, in isolation: the dense linears and the
expert grouped GEMMs of one layer and one micro-batch, BF16 and MXFP8, split into fwd / dgrad / wgrad (and the MXFP8
quantizers) with the same kernel classification as trace_layer_split.py, so the numbers line up with its rows.

- Dense (per layer): QKV + output gate 8192 -> 18432, output 8192 -> 8192, latent down 8192 -> 4096, latent up
  4096 -> 8192, M = tokens. BF16: torch's linear (hipBLASLt, as Megatron / TE). MXFP8: Primus-Turbo gemm_fp8, MX config.
- Grouped (per layer): 64 experts, FC1 4096 -> 8192 and FC2 4096 -> 4096, top-8 rows (8 x tokens) split evenly.
  BF16: Primus-Turbo grouped_gemm, backend PRIMUS_TURBO_GROUPED_GEMM_BACKEND (default here bf16:flydsl, as the proxy). MXFP8:
  Primus-Turbo grouped_gemm_fp8, MX config.
- The ops' wgrad writes a fresh gradient: the proxy's wgrads add into the fp32 main_grad in the GEMM epilogue, which
  this does not measure (Primus-Turbo's bench_grouped_gemm_variable_k_accum_gfx1250.py does, for the BF16 grouped one).

  python bench_ops_1gpu_proxy.py [--tokens 4096 8192] [--iters 10] [--json out.json]
"""

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict

import torch

# the proxies' grouped GEMM backend (turbo_grouped_gemm_backend bf16:flydsl), as Primus publishes it, before Turbo loads
os.environ.setdefault("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", "bf16:flydsl")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_layer_split import split_trace  # noqa: E402  the end-to-end split's classification

DENSE = [("qkv", 18432, 8192), ("out", 8192, 8192), ("lat_down", 4096, 8192), ("lat_up", 8192, 4096)]
GROUPED = [("fc1", 8192, 4096), ("fc2", 4096, 4096)]
EXPERTS, TOPK = 64, 8


def mx_config():
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    return Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )


def make_dense(prec, m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    if prec == "bf16":
        fn = lambda: torch.nn.functional.linear(a, w)
    else:
        import primus_turbo.pytorch as turbo

        cfg = mx_config()
        fn = lambda: turbo.ops.gemm_fp8(a, w, trans_b=True, config=cfg)
    return fn, g, (a, w)


def make_grouped(prec, tokens, n, k):
    import primus_turbo.pytorch as turbo

    rows = tokens * TOPK
    lens = torch.full((EXPERTS,), rows // EXPERTS, dtype=torch.int64, device="cuda")
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(EXPERTS, n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    if prec == "bf16":
        fn = lambda: turbo.ops.grouped_gemm(x, w, lens, trans_b=True)
    else:
        cfg = mx_config()
        fn = lambda: turbo.ops.grouped_gemm_fp8(x, w, lens, trans_b=True, config=cfg)
    return fn, g, (x, w)


def profile(fn, g, leaves, iters):
    """ms per iteration of fwd + bwd, by trace_layer_split's rows: the trace is written and read back the way the
    end-to-end traces are (each iteration a ProfilerStep#, so the launching op's thread tells fwd from bwd).
    """
    for _ in range(3):
        fn().backward(g)
    for t in leaves:
        t.grad = None
    torch.cuda.synchronize()
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        for i in range(iters):
            with torch.profiler.record_function(f"ProfilerStep#{i}"):
                fn().backward(g)
                for t in leaves:
                    t.grad = None
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "trace.json")
        prof.export_chrome_trace(path)
        nsteps, tot = split_trace(path)
    return {r: v / 1e3 / nsteps for r, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--json")
    a = ap.parse_args()
    results = {}
    for tokens in a.tokens:
        for prec in ("bf16", "mxfp8"):
            dense, grouped = defaultdict(float), defaultdict(float)
            for name, n, k in DENSE:
                for r, v in profile(*make_dense(prec, tokens, n, k), a.iters).items():
                    dense[r] += v
            for name, n, k in GROUPED:
                for r, v in profile(*make_grouped(prec, tokens, n, k), a.iters).items():
                    grouped[r] += v
            key = f"{prec}_T{tokens}"
            results[key] = {"dense": dict(dense), "grouped": dict(grouped)}
            print(f"== {key} (ms per layer per micro-batch)")
            for part in ("dense fwd", "dense dgrad", "dense wgrad", "dense quant"):
                print(f"  {part:<16} {dense.get(part, 0.0):7.3f}")
            for part in ("grouped fwd", "grouped dgrad", "grouped wgrad", "grouped quant", "dense quant"):
                v = grouped.get(part, 0.0)
                if (
                    part == "dense quant"
                ):  # the grouped ops' quantizers that the classifier files as dense casts
                    part = "grouped quant (dense-cast kernels)"
                print(f"  {part:<16} {v:7.3f}")
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
