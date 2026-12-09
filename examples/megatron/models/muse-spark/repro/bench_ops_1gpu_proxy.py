#!/usr/bin/env python3
"""Per-op benchmark of the Muse Spark 1-GPU proxy's GEMMs at its shapes: one layer's dense linears and expert grouped
GEMMs for one micro-batch, BF16 and MXFP8, fwd / dgrad / wgrad timed separately with CUDA events, calling the kernels
the training step calls:

- Dense (per layer): QKV + output gate 8192 -> 18432, output 8192 -> 8192, latent down 8192 -> 4096, latent up
  4096 -> 8192; M = tokens.
  - BF16: torch's linear / mm (hipBLASLt, as Megatron / TE): fwd, dgrad, wgrad into a fresh bf16 gradient; plus the
    separate fp32 main_grad add the BF16 proxy pays after it ("dense fp32 add").
  - MXFP8: Primus-Turbo's gfx1250 MX GEMM on pre-quantized operands (E4M3 + packed E8M0 scales; random bytes, the
    timing does not depend on the values). wgrad accumulates into an fp32 main_grad (accumulate=True), as the proxy's
    turbo_gemm_wgrad_accum_fusion.
- Grouped (per layer): 64 experts, FC1 4096 -> 8192 and FC2 4096 -> 4096, top-8 rows (8 x tokens) split evenly.
  - BF16: Primus-Turbo grouped_gemm (backend PRIMUS_TURBO_GROUPED_GEMM_BACKEND, default here bf16:flydsl as the
    proxy) for fwd and dgrad (trans_b flipped, as its backward); wgrad = the FlyDSL variable-K kernel accumulating
    into an fp32 main_grad (accumulate=1), as turbo_grouped_gemm_wgrad_accum_fusion.
  - MXFP8: the gfx1250 MX grouped-M kernel (fwd, dgrad) and variable-K kernel accumulating into fp32 (wgrad).
- Not included: the MXFP8 quantizers (the profiles measure them), launch gaps and contention of the training step.

Timing: per call 40 untimed iterations, then 60 timed back to back, a CUDA event pair around each, one sync at the end
(the stream stays busy, as in training); the median (and mean) per call, summed over the layer's calls.

  python bench_ops_1gpu_proxy.py [--tokens 4096 8192] [--warmup 40] [--iters 60] [--json out.json]
"""

import argparse
import json
import os
import statistics

import torch

os.environ.setdefault("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", "bf16:flydsl")

DENSE = [("qkv", 18432, 8192), ("out", 8192, 8192), ("lat_down", 4096, 8192), ("lat_up", 8192, 4096)]
GROUPED = [("fc1", 8192, 4096), ("fc2", 4096, 4096)]
EXPERTS, TOPK = 64, 8


def timed(fn, warmup, iters):
    """(median, mean) ms of fn over iters back-to-back calls after warmup calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    t = [s.elapsed_time(e) for s, e in ev]
    return statistics.median(t), statistics.fmean(t)


def bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def fp8(*shape):
    return torch.randint(0, 120, shape, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)


def mx_scale(rows, k, lead=()):
    """Packed E8M0 scales [*lead, ceil(rows/32), K/128, 32, 4] (all 2^0)."""
    return torch.full((*lead, -(-rows // 32), k // 128, 32, 4), 127, device="cuda", dtype=torch.uint8)


def dense_calls(prec, m, n, k):
    """{part: fn} for one linear y[m, n] = x[m, k] W[n, k]^T."""
    if prec == "bf16":
        x, w, dy = bf16(m, k), bf16(n, k), bf16(m, n)
        dw, main = torch.empty(n, k, device="cuda", dtype=torch.bfloat16), torch.zeros(n, k, device="cuda")
        return {
            "dense fwd": lambda: torch.nn.functional.linear(x, w),
            "dense dgrad": lambda: torch.mm(dy, w),
            "dense wgrad": lambda: torch.mm(dy.t(), x, out=dw),
            "dense fp32 add": lambda: main.add_(dw),
        }
    from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250 import gemm_mxfp8_gfx1250 as g

    xq, wq, dyq = fp8(m, k), fp8(n, k), fp8(m, n)
    wtq, dytq, xtq = fp8(k, n), fp8(n, m), fp8(k, m)
    sx, sw, sdy, swt, sdyt, sxt = (
        mx_scale(m, k),
        mx_scale(n, k),
        mx_scale(m, n),
        mx_scale(k, n),
        mx_scale(n, m),
        mx_scale(k, m),
    )
    main = torch.zeros(n, k, device="cuda")
    return {
        "dense fwd": lambda: g(xq, sx, wq, sw),
        "dense dgrad": lambda: g(dyq, sdy, wtq, swt),
        "dense wgrad": lambda: g(dytq, sdyt, xtq, sxt, out_dtype=torch.float32, out=main, accumulate=True),
    }


def grouped_calls(prec, tokens, n, k):
    """{part: fn} for one expert GEMM y[R, n] = x[R, k] W[g][n, k]^T over 64 experts, R = 8 x tokens, even split."""
    rows = tokens * TOPK
    lens = torch.full((EXPERTS,), rows // EXPERTS, dtype=torch.int64, device="cuda")
    offs = torch.zeros(EXPERTS + 1, dtype=torch.int64, device="cuda")
    offs[1:] = lens.cumsum(0)
    main = torch.zeros(EXPERTS, n, k, device="cuda")
    if prec == "bf16":
        import primus_turbo.pytorch as turbo
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_variable_k_flydsl_kernel as vk,
        )

        x, w, dy = bf16(rows, k), bf16(EXPERTS, n, k), bf16(rows, n)
        return {
            "grouped fwd": lambda: turbo.ops.grouped_gemm(x, w, lens, trans_b=True),
            "grouped dgrad": lambda: turbo.ops.grouped_gemm(dy, w, lens, trans_b=False),
            "grouped wgrad": lambda: vk(dy, x, offs, masked_k=lens, out=main, accumulate=1),
        }
    from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250 import (
        grouped_gemm_mxfp8_gfx1250 as gm,
    )
    from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250 import (
        grouped_gemm_mxfp8_variable_k_gfx1250 as vk,
    )

    xq, wq, dyq, wtq = fp8(rows, k), fp8(EXPERTS, n, k), fp8(rows, n), fp8(EXPERTS, k, n)
    dytq, xtq = fp8(n, rows), fp8(k, rows)
    sx, sw, sdy, swt = (
        mx_scale(rows, k),
        mx_scale(n, k, (EXPERTS,)),
        mx_scale(rows, n),
        mx_scale(k, n, (EXPERTS,)),
    )
    sdyt, sxt = mx_scale(n, rows), mx_scale(k, rows)
    return {
        "grouped fwd": lambda: gm(xq, sx, wq, sw, offs, offs, rows),
        "grouped dgrad": lambda: gm(dyq, sdy, wtq, swt, offs, offs, rows),
        "grouped wgrad": lambda: vk(
            dytq, sdyt, xtq, sxt, offs, out_dtype=torch.float32, out=main, accumulate=True
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--json")
    a = ap.parse_args()
    results = {}
    for tokens in a.tokens:
        for prec in ("bf16", "mxfp8"):
            med, mean, per_call = {}, {}, {}
            groups = [(name, dense_calls(prec, tokens, n, k)) for name, n, k in DENSE]
            groups += [(name, grouped_calls(prec, tokens, n, k)) for name, n, k in GROUPED]
            for name, calls in groups:
                for part, fn in calls.items():
                    md, mn = timed(fn, a.warmup, a.iters)
                    med[part] = med.get(part, 0.0) + md
                    mean[part] = mean.get(part, 0.0) + mn
                    per_call[f"{name} {part}"] = md
            key = f"{prec}_T{tokens}"
            results[key] = {"median_ms": med, "mean_ms": mean, "per_call_median_ms": per_call}
            print(
                f"== {key}: ms per layer per micro-batch (median of {a.iters} after {a.warmup} warm-up; mean)"
            )
            for part, v in med.items():
                print(f"  {part:<16} {v:7.3f}  ({mean[part]:.3f})")
            del groups
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
