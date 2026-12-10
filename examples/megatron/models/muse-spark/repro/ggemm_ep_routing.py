#!/usr/bin/env python3
"""Grouped GEMM (routed experts) test + benchmark across expert-parallel sizes and routing balance, BF16 and MXFP8.

For each EP size, rank 0 holds ``num_experts // EP`` local experts and receives the top-k rows that ``tokens x EP``
global tokens (``tokens`` per rank) route to them:
- ``balanced``: every local expert gets the same number of rows (the mean);
- ``unbalanced``: each token's top-k of noisy logits plus a persistent per-expert popularity bias (``--skew``, one run
  per value; 0 ~ uniform-random routing, 0.2 (default) ~1.2-3.3x max / mean over EP 64..4, 0.5 ~1.7-10x with
  near-empty experts). By default the rank's total is kept at ``tokens x topk`` rows (only their split over the
  experts changes; ``--no-keep-rank-rows``: the routed totals, which then vary per rank). The imbalance that results
  is printed (max / mean rows, empty experts).

Per configuration, for each expert GEMM ``y[R, N] = x[R, K] W[g][N, K]^T`` (default Muse Spark's FC1 4096 -> 8192
and FC2 4096 -> 4096):
- correctness (``--check``):
  - BF16: Primus-Turbo grouped_gemm fwd / dgrad and the FlyDSL variable-K wgrad against an fp32 per-expert reference
    (relative error);
  - MXFP8: Primus-Turbo grouped_gemm_fp8 (MX config) fwd and backward against the same reference (SNR, dB);
- timing: CUDA events, ``--warmup`` untimed + ``--iters`` timed back-to-back calls, median, and the TFLOP/s of the
  actual rows. The kernels the training step calls:
  - BF16: grouped_gemm fwd / dgrad (backend PRIMUS_TURBO_GROUPED_GEMM_BACKEND, default here bf16:flydsl), wgrad =
    the variable-K kernel accumulating into an fp32 main_grad;
  - MXFP8: the gfx1250 MX grouped-M kernel (fwd / dgrad; rows padded to 32 per expert, Primus-Turbo's MX layout) and
    variable-K kernel (wgrad accumulating into fp32; tokens padded to 128 per expert), on pre-quantized operands
    (random bytes: the timing does not depend on the values; the quantizers are not timed).

  python ggemm_ep_routing.py [--ep 4 6 16 32 64] [--routing balanced unbalanced] [--tokens 4096 8192]
      [--prec bf16 mxfp8] [--num-experts 256] [--topk 8] [--skew 0.2 0.5] [--check] [--json out.json]
"""

import argparse
import json
import os
import statistics

import torch

os.environ.setdefault("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", "bf16:flydsl")

SHAPES = [("fc1", 8192, 4096), ("fc2", 4096, 4096)]  # (name, N out, K in) per expert


# ---- routing ----


def local_lens(mode, tokens, topk, num_experts, ep, skew, seed, keep_rank_rows=True):
    """Rows per local expert of rank 0 (int64 [G], G = num_experts // ep)."""
    g = num_experts // ep
    if mode == "balanced":
        total = tokens * topk  # each rank receives tokens x topk rows on average
        lens = torch.full((g,), total // g, dtype=torch.int64)
        lens[: total % g] += 1
        return lens.cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bias = torch.randn(num_experts, device="cuda", generator=gen) * skew  # persistent expert popularity
    counts = torch.zeros(num_experts, dtype=torch.int64, device="cuda")
    chunk = 32768
    for start in range(0, tokens * ep, chunk):
        n = min(chunk, tokens * ep - start)
        logits = torch.randn(n, num_experts, device="cuda", generator=gen) + bias
        counts += torch.bincount(logits.topk(topk, dim=-1).indices.flatten(), minlength=num_experts)
    lens = counts[:g].double()
    if keep_rank_rows:  # the same split, rescaled to the rank's average total
        total = tokens * topk
        scaled = torch.floor(lens / lens.sum().clamp_min(1) * total).long()
        scaled[: total - int(scaled.sum())] += 1
        return scaled.contiguous()
    return lens.long().contiguous()


def offsets(lens, align=1):
    padded = (lens + align - 1) // align * align
    offs = torch.zeros(lens.numel() + 1, dtype=torch.int64, device=lens.device)
    offs[1:] = padded.cumsum(0)
    return offs


# ---- timing ----


def timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in ev)


def fp8(*shape):
    return torch.randint(0, 120, shape, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)


def mx_scale(rows, k, lead=()):
    return torch.full((*lead, -(-rows // 32), k // 128, 32, 4), 127, device="cuda", dtype=torch.uint8)


def bf16_calls(lens, n, k):
    import primus_turbo.pytorch as turbo
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
        grouped_gemm_bf16_variable_k_flydsl_kernel as vk,
    )

    g, rows = lens.numel(), int(lens.sum())
    offs = offsets(lens)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(g, n, k, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    main = torch.zeros(g, n, k, device="cuda")
    return {
        "fwd": lambda: turbo.ops.grouped_gemm(x, w, lens, trans_b=True),
        "dgrad": lambda: turbo.ops.grouped_gemm(dy, w, lens, trans_b=False),
        "wgrad": lambda: vk(dy, x, offs, masked_k=lens, out=main, accumulate=1),
    }


def mxfp8_calls(lens, n, k):
    from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250 import (
        grouped_gemm_mxfp8_gfx1250 as gm,
    )
    from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250 import (
        grouped_gemm_mxfp8_variable_k_gfx1250 as vk,
    )

    g, rows = lens.numel(), int(lens.sum())
    offs, offs32, offs128 = offsets(lens), offsets(lens, 32), offsets(lens, 128)
    m_pad, t_pad = int(offs32[-1]), int(offs128[-1])
    xq, dyq = fp8(m_pad, k), fp8(m_pad, n)
    wq, wtq = fp8(g, n, k), fp8(g, k, n)
    dytq, xtq = fp8(n, t_pad), fp8(k, t_pad)
    sx, sdy = mx_scale(m_pad, k), mx_scale(m_pad, n)
    sw, swt = mx_scale(n, k, (g,)), mx_scale(k, n, (g,))
    sdyt, sxt = mx_scale(n, t_pad), mx_scale(k, t_pad)
    main = torch.zeros(g, n, k, device="cuda")
    return {
        "fwd": lambda: gm(xq, sx, wq, sw, offs, offs32, rows),
        "dgrad": lambda: gm(dyq, sdy, wtq, swt, offs, offs32, rows),
        "wgrad": lambda: vk(
            dytq, sdyt, xtq, sxt, offs128, out_dtype=torch.float32, out=main, accumulate=True
        ),
    }


# ---- correctness ----


def reference(x, w, dy, lens):
    """fp32 per-expert y = x W^T, dx = dy W, dW = dy^T x."""
    ys, dxs, dws, s = [], [], [], 0
    for i, m in enumerate(lens.tolist()):
        xi, dyi, wi = x[s : s + m].float(), dy[s : s + m].float(), w[i].float()
        ys.append(xi @ wi.t())
        dxs.append(dyi @ wi)
        dws.append(dyi.t() @ xi)
        s += m
    return torch.cat(ys), torch.cat(dxs), torch.stack(dws)


def rel_err(a, b):
    return float((a.float() - b).norm() / b.norm().clamp_min(1e-30))


def snr_db(a, b):
    return float(10 * torch.log10(b.pow(2).sum() / (a.float() - b).pow(2).sum().clamp_min(1e-30)))


def check(prec, lens, n, k):
    import primus_turbo.pytorch as turbo

    g, rows = lens.numel(), int(lens.sum())
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(rows, k, device="cuda", generator=gen).bfloat16().requires_grad_()
    w = (torch.randn(g, n, k, device="cuda", generator=gen) * k**-0.5).bfloat16().requires_grad_()
    dy = torch.randn(rows, n, device="cuda", generator=gen).bfloat16()
    y_ref, dx_ref, dw_ref = reference(x.detach(), w.detach(), dy, lens)
    if prec == "bf16":
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_variable_k_flydsl_kernel as vk,
        )

        with torch.no_grad():
            y = turbo.ops.grouped_gemm(x, w, lens, trans_b=True)
            dx = turbo.ops.grouped_gemm(dy, w, lens, trans_b=False)
            main = torch.zeros(g, n, k, device="cuda")
            vk(dy, x.detach(), offsets(lens), masked_k=lens, out=main, accumulate=1)
        return {
            "fwd_rel": rel_err(y, y_ref),
            "dgrad_rel": rel_err(dx, dx_ref),
            "wgrad_rel": rel_err(main, dw_ref),
        }
    from primus_turbo.pytorch.core.low_precision import (
        Float8QuantConfig,
        Format,
        ScaleDtype,
        ScalingGranularity,
    )

    cfg = Float8QuantConfig(
        format=Format.E4M3,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )
    y = turbo.ops.grouped_gemm_fp8(x, w, lens, trans_b=True, config=cfg)
    y.backward(dy)
    return {
        "fwd_snr_db": snr_db(y, y_ref),
        "dgrad_snr_db": snr_db(x.grad, dx_ref),
        "wgrad_snr_db": snr_db(w.grad, dw_ref),
    }


# ---- main ----


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ep", type=int, nargs="+", default=[4, 6, 16, 32, 64])
    ap.add_argument(
        "--routing", nargs="+", default=["balanced", "unbalanced"], choices=["balanced", "unbalanced"]
    )
    ap.add_argument(
        "--tokens", type=int, nargs="+", default=[4096, 8192], help="tokens per rank per micro-batch"
    )
    ap.add_argument("--prec", nargs="+", default=["bf16", "mxfp8"], choices=["bf16", "mxfp8"])
    ap.add_argument("--num-experts", type=int, default=256)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument(
        "--skew", type=float, nargs="+", default=[0.2], help="std of the per-expert logit bias (unbalanced)"
    )
    ap.add_argument(
        "--no-keep-rank-rows", action="store_true", help="unbalanced: keep the routed per-rank totals"
    )
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--check", action="store_true", help="also check correctness against an fp32 reference")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()

    results = []
    for tokens in a.tokens:
        for ep in a.ep:
            if a.num_experts % ep:
                print(
                    f"note: {a.num_experts} experts do not divide by EP {ep}: rank 0 holds {a.num_experts // ep}"
                )
            cases = [(m, None) for m in a.routing if m == "balanced"]
            cases += [("unbalanced", sk) for sk in a.skew if "unbalanced" in a.routing]
            for mode, skew in cases:
                lens = local_lens(
                    mode, tokens, a.topk, a.num_experts, ep, skew, a.seed, not a.no_keep_rank_rows
                )
                label = mode if skew is None else f"{mode}(skew={skew:g})"
                g, rows = lens.numel(), int(lens.sum())
                mean = rows / g
                stats = dict(
                    experts=g,
                    rows=rows,
                    max_over_mean=float(lens.max()) / mean if mean else 0.0,
                    min_rows=int(lens.min()),
                    empty=int((lens == 0).sum()),
                )
                for prec in a.prec:
                    row = dict(tokens=tokens, ep=ep, routing=mode, skew=skew, prec=prec, **stats)
                    for name, n, k in SHAPES:
                        calls = (bf16_calls if prec == "bf16" else mxfp8_calls)(lens, n, k)
                        flops = 2.0 * rows * n * k
                        for part, fn in calls.items():
                            ms = timed(fn, a.warmup, a.iters)
                            row[f"{name}_{part}_ms"] = ms
                            row[f"{name}_{part}_tflops"] = flops / ms / 1e9
                        del calls
                        if a.check:
                            for key, v in check(prec, lens, n, k).items():
                                row[f"{name}_{key}"] = v
                        torch.cuda.empty_cache()
                    results.append(row)
                    parts = " ".join(
                        f"{nm}:{p} {row[f'{nm}_{p}_ms']:.3f}ms/{row[f'{nm}_{p}_tflops']:.0f}TF"
                        for nm, _, _ in SHAPES
                        for p in ("fwd", "dgrad", "wgrad")
                    )
                    chk = ""
                    if a.check:
                        chk = " | " + " ".join(
                            f"{k2}={v:.3g}" for k2, v in row.items() if k2.endswith(("_rel", "_db"))
                        )
                    print(
                        f"T{tokens} EP{ep:<2} {label:<22} {prec:<5} G={g:<3} rows={rows} max/mean={stats['max_over_mean']:.2f}"
                        f" empty={stats['empty']} | {parts}{chk}",
                        flush=True,
                    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
