#!/usr/bin/env python3
"""Muse Spark proxy Kineto trace -> ms per profiled step for the per-layer table: dense GEMMs, expert grouped GEMMs
and the LM head, each split into fwd, dgrad, wgrad (MXFP8: the fp32-accumulate kernels; BF16 hipBLASLt: the
A-transposed `Alik` layout; FlyDSL bf16 grouped: variable-K), the separate fp32 main_grad adds and the quantizers;
plus the attention core (fwd / bwd). fwd vs bwd: the thread of the launching torch op (the forward runs on the main
thread, the GPU backward on autograd's device thread); hipBLASLt GEMMs, often without a launching torch op in the
trace, by their layout (Ailk_Bjlk = fwd, Ailk_Bljk = dgrad, Alik_Bljk = wgrad). Usage: trace_layer_split.py TRACE.json[.gz]"""

import gzip
import json
import re
import sys
from collections import defaultdict


def row(name, op, dims):
    n = name
    if n.startswith("gemm_mxfp8_gfx1250_dense"):
        return "dense wgrad" if "_f32_acc" in n else "dense fwd + dgrad"
    if n.startswith("gemm_mxfp8_gfx1250_grouped"):
        return "grouped fwd + dgrad"
    if n.startswith("gemm_mxfp8_gfx1250_vark"):
        return "grouped wgrad"
    if "kernel_grouped_bf16_variable_k" in n:
        return "grouped wgrad"
    if "kernel_grouped_bf16_nt" in n:
        return "grouped fwd + dgrad"
    m = re.match(r"mxfp8_quant_gfx1250_p(\d)", n)
    if m:
        return "dense quant" if m.group(1) == "0" else "grouped quant"
    if re.search(r"flash_attn|fmha", n):
        return "attention core"
    if n.startswith("Cijk_"):
        if "202112" in dims:
            return "LM head wgrad" if "_Alik_" in n else "LM head fwd + dgrad"
        if "_S_B_" in n or re.search(r"\b64\]", dims) or "[64," in dims:
            return "router"
        return "dense wgrad" if "_Alik_" in n else "dense fwd + dgrad"
    if re.search(r"CUDAFunctor_add<float>", n) and op in ("aten::add_", "(no torch op)"):
        if "202112" in dims:
            return "LM head fp32 add"
        if re.match(r"\[\[\d+\]", dims):
            return "small-param fp32 adds"
        return "dense fp32 add"
    return None


def main():
    path = sys.argv[1]
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    nsteps = (
        len(
            {
                e["name"]
                for e in ev
                if e.get("ph") == "X" and str(e.get("name", "")).startswith("ProfilerStep#")
            }
        )
        or 1
    )
    ops = {}
    main_tids = {
        e.get("tid") for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("ProfilerStep#")
    }
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "cpu_op":
            a = e.get("args") or {}
            if a.get("External id") is not None:
                ops[a["External id"]] = (
                    e.get("name", "?"),
                    str(a.get("Input Dims", "")),
                    e.get("tid") in main_tids,
                )
    tot = defaultdict(float)
    layout = defaultdict(float)
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        op, dims, fwd = ops.get((e.get("args") or {}).get("External id"), ("(no torch op)", "", False))
        r = row(e["name"], op, dims)
        if not r:
            continue
        if r.endswith("fwd + dgrad"):
            if e["name"].startswith(
                "Cijk_"
            ):  # hipBLASLt: often no launching torch op in the trace; the layout says it
                fwd = "_Ailk_Bjlk_" in e["name"]
            r = r.replace("fwd + dgrad", "fwd" if fwd else "dgrad")
        elif r == "attention core":
            r = "attention core fwd" if fwd else "attention core bwd"
        tot[r] += e["dur"]
        m = re.search(r"_(A[il]{2}k_B[jl]{2}k)_", e["name"])
        if m and r.startswith("dense"):
            layout[(r, m.group(1))] += e["dur"]
    print(f"profiled steps: {nsteps}")
    for r in (
        "dense fwd",
        "dense dgrad",
        "dense wgrad",
        "dense fp32 add",
        "dense quant",
        "grouped fwd",
        "grouped dgrad",
        "grouped wgrad",
        "grouped quant",
        "attention core fwd",
        "attention core bwd",
        "LM head fwd",
        "LM head dgrad",
        "LM head wgrad",
        "LM head fp32 add",
        "small-param fp32 adds",
        "router",
    ):
        print(f"{r:<24} {tot.get(r, 0.0) / 1e3 / nsteps:8.2f} ms/step")
    for (r, lay), d in sorted(layout.items()):
        print(f"  layout check: {r:<14} {lay}  {d / 1e3 / nsteps:6.2f} ms/step")


if __name__ == "__main__":
    main()
