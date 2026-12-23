#!/usr/bin/env python3
"""
Standalone Python MLX runner implementing the exact 65 benchmarks from
MetalHLO's MLXBenchmarks.swift / Tlaloc's TlalocMlxBenchSuite.kt.

Usage:
    python3 harness/python/run_mlx_bench.py --output build/mlx-baseline.json
    python3 harness/python/run_mlx_bench.py --quick --output build/mlx-baseline.json

Writes JSON compatible with `./gradlew :benchmarks:mlxComparison` (`--mlx-json`).
Requires `pip install mlx` on Apple Silicon macOS.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import mlx.core as mx


def time_op(fn: Callable[[], mx.array], warmup: int, iterations: int) -> tuple[float, float]:
    for _ in range(warmup):
        c = fn()
        mx.eval(c)
    mx.synchronize()

    times_ms = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        c = fn()
        mx.eval(c)
        mx.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    mean = sum(times_ms) / len(times_ms)
    var = sum((x - mean) ** 2 for x in times_ms) / len(times_ms)
    return mean, math.sqrt(var)


def build_suite():
    mx.random.seed(42)
    suite = []

    def add(bid: str, name: str, cat: str, op: str, setup: Callable[[], Callable[[], mx.array]]):
        suite.append((bid, name, cat, op, setup))

    # 1. Matrix (16)
    for bid, m, n, k in [
        ("MAT-DOT-001", 128, 128, 128),
        ("MAT-DOT-002", 512, 512, 512),
        ("MAT-DOT-003", 1024, 1024, 1024),
        ("MAT-DOT-004", 2048, 2048, 2048),
        ("MAT-DOT-005", 4096, 4096, 4096),
        ("MAT-DOT-006", 32, 4096, 768),
        ("MAT-DOT-007", 128, 768, 3072),
        ("MAT-DOT-008", 1, 4096, 4096),
    ]:
        def _mk(m=m, n=n, k=k):
            a = mx.random.normal((m, k))
            b = mx.random.normal((k, n))
            mx.eval(a, b)
            return lambda: mx.matmul(a, b)
        add(bid, f"MLX GEMM {m}x{k}@{k}x{n}", "matrix", "dot", _mk)

    for bid, b, m, n, k in [
        ("MAT-BATCH-001", 8, 512, 512, 512),
        ("MAT-BATCH-002", 32, 256, 256, 256),
        ("MAT-BATCH-003", 64, 128, 128, 64),
        ("MAT-BATCH-004", 12, 64, 512, 64),
    ]:
        def _mk(b=b, m=m, n=n, k=k):
            a = mx.random.normal((b, m, k))
            w = mx.random.normal((b, k, n))
            mx.eval(a, w)
            return lambda: mx.matmul(a, w)
        add(bid, f"MLX Batched GEMM [{b}] {m}x{k}@{k}x{n}", "matrix", "batched_dot", _mk)

    def _tr1():
        a = mx.random.normal((1024, 1024))
        mx.eval(a)
        return lambda: mx.transpose(a) + 0.0
    add("MAT-TR-001", "MLX Transpose 1024x1024", "matrix", "transpose", _tr1)

    def _tr2():
        a = mx.random.normal((32, 128, 64))
        mx.eval(a)
        return lambda: mx.swapaxes(a, 1, 2) + 0.0
    add("MAT-TR-002", "MLX Transpose 3D 32x128x64", "matrix", "transpose", _tr2)

    def _rsh1():
        a = mx.random.normal((1024, 1024))
        mx.eval(a)
        return lambda: mx.reshape(a, (1048576,)) + 0.0
    add("MAT-RSH-001", "MLX Reshape Flatten 1024x1024", "matrix", "reshape", _rsh1)

    def _rsh2():
        a = mx.random.normal((32, 64, 128))
        mx.eval(a)
        return lambda: mx.reshape(a, (32, 8192)) + 0.0
    add("MAT-RSH-002", "MLX Reshape Batch Preserve 32x64x128", "matrix", "reshape", _rsh2)

    # 2. Arithmetic (17)
    for bid, op_name, shape, fn in [
        ("ARITH-B-001", "add", (1024, 1024), lambda a, b: a + b),
        ("ARITH-B-002", "add", (4096, 4096), lambda a, b: a + b),
        ("ARITH-B-003", "add", (16384, 16384), lambda a, b: a + b),
        ("ARITH-B-004", "multiply", (1024, 1024), lambda a, b: a * b),
        ("ARITH-B-005", "multiply", (4096, 4096), lambda a, b: a * b),
        ("ARITH-B-006", "divide", (1024, 1024), lambda a, b: a / b),
        ("ARITH-B-007", "power", (1024, 1024), lambda a, b: mx.power(a, b)),
        ("ARITH-B-008", "maximum", (4096, 4096), lambda a, b: mx.maximum(a, b)),
    ]:
        def _mk(shape=shape, fn=fn):
            a = mx.random.uniform(0.1, 2.0, shape)
            b = mx.random.uniform(0.5, 2.0, shape)
            mx.eval(a, b)
            return lambda: fn(a, b)
        add(bid, f"MLX {op_name} {shape}", "arithmetic", "binary", _mk)

    def _bc1():
        a = mx.random.normal((1024, 1024))
        b = mx.random.normal((1, 1024))
        mx.eval(a, b)
        return lambda: a + b
    add("ARITH-BC-001", "MLX Add Row Broadcast 1024x1024", "arithmetic", "broadcast", _bc1)

    def _bc2():
        a = mx.random.normal((1024, 1024))
        b = mx.array(2.0, dtype=mx.float32)
        mx.eval(a, b)
        return lambda: a + b
    add("ARITH-BC-002", "MLX Add Scalar Broadcast 1024x1024", "arithmetic", "broadcast", _bc2)

    def _bc3():
        a = mx.random.normal((32, 64, 128))
        b = mx.random.normal((128,))
        mx.eval(a, b)
        return lambda: a * b
    add("ARITH-BC-003", "MLX Multiply Last Dim Broadcast 32x64x128", "arithmetic", "broadcast", _bc3)

    for bid, op_name, shape, fn in [
        ("ARITH-U-001", "exp", (1024, 1024), mx.exp),
        ("ARITH-U-002", "log", (4096, 4096), mx.log),
        ("ARITH-U-003", "tanh", (1024, 1024), mx.tanh),
        ("ARITH-U-004", "sqrt", (4096, 4096), mx.sqrt),
        ("ARITH-U-005", "rsqrt", (4096, 4096), mx.rsqrt),
        ("ARITH-U-006", "sigmoid", (1024, 1024), mx.sigmoid),
    ]:
        def _mk(shape=shape, fn=fn):
            a = mx.random.uniform(0.1, 10.0, shape)
            mx.eval(a)
            return lambda: fn(a)
        add(bid, f"MLX {op_name} {shape}", "arithmetic", "unary", _mk)

    # 3. Reduction (6)
    for bid, shape, fn in [
        ("RED-001", (1024, 1024), lambda a: mx.sum(a)),
        ("RED-002", (1024, 1024), lambda a: mx.sum(a, axis=1)),
        ("RED-003", (1024, 1024), lambda a: mx.sum(a, axis=0)),
        ("RED-004", (4096, 4096), lambda a: mx.max(a, axis=1)),
        ("RED-005", (32, 128, 768), lambda a: mx.sum(a, axis=2)),
        ("RED-006", (32, 12, 512, 512), lambda a: mx.sum(a, axis=3)),
    ]:
        def _mk(shape=shape, fn=fn):
            a = mx.random.normal(shape)
            mx.eval(a)
            return lambda: fn(a)
        add(bid, f"MLX Reduce {shape}", "reduction", "reduce", _mk)

    # 4. Convolution (8)
    for bid, n, h, w, cin, cout, k, s, p, br in [
        ("CONV-001", 1, 224, 224, 3, 64, 7, 2, 3, False),
        ("CONV-002", 1, 56, 56, 64, 64, 3, 1, 1, False),
        ("CONV-003", 1, 28, 28, 128, 128, 3, 1, 1, False),
        ("CONV-004", 1, 14, 14, 256, 256, 3, 1, 1, False),
        ("CONV-005", 32, 56, 56, 64, 64, 3, 1, 1, False),
        ("CONV-006", 1, 112, 112, 32, 32, 1, 1, 0, False),
        ("CONV-007", 1, 56, 56, 128, 128, 3, 1, 1, False),
        ("CONV-008", 1, 56, 56, 64, 64, 3, 1, 0, True),
    ]:
        def _mk(n=n, h=h, w=w, cin=cin, cout=cout, k=k, s=s, p=p, br=br):
            x = mx.random.normal((n, h, w, cin))
            wt = mx.random.normal((cout, k, k, cin)) * 0.01
            b = mx.random.normal((cout,)) * 0.01 if br else None
            mx.eval(x, wt) if b is None else mx.eval(x, wt, b)
            if br:
                return lambda: mx.maximum(mx.conv2d(x, wt, stride=s, padding=p) + b, 0.0)
            return lambda: mx.conv2d(x, wt, stride=s, padding=p)
        add(bid, f"MLX Conv2D {n}x{h}x{w}x{cin}", "convolution", "conv2d_bias_relu" if br else "conv2d", _mk)

    # 5. Normalization (4)
    for bid, shape in [
        ("NORM-LN-001", (1, 128, 768)),
        ("NORM-LN-002", (32, 128, 768)),
        ("NORM-LN-003", (1, 512, 1024)),
        ("NORM-LN-004", (8, 2048, 768)),
    ]:
        def _mk(shape=shape):
            x = mx.random.normal(shape)
            g = mx.ones((shape[-1],))
            b = mx.zeros((shape[-1],))
            mx.eval(x, g, b)
            def _run():
                m = mx.mean(x, axis=2, keepdims=True)
                v = mx.var(x, axis=2, keepdims=True)
                return (x - m) / mx.sqrt(v + 1e-5) * g + b
            return _run
        add(bid, f"MLX LayerNorm {shape}", "normalization", "layer_norm", _mk)

    # 6. Model Transformer (5)
    def _sm():
        x = mx.random.normal((8, 12, 128, 128))
        mx.eval(x)
        return lambda: mx.softmax(x, axis=-1)
    add("XFMR-INF-005", "MLX Softmax 8x12x128x128", "model_transformer", "softmax", _sm)

    for bid, b, h, s, d in [
        ("ATTN-001", 1, 12, 128, 64),
        ("ATTN-002", 8, 12, 128, 64),
        ("ATTN-003", 1, 12, 512, 64),
        ("ATTN-004", 32, 8, 128, 64),
    ]:
        def _mk(b=b, h=h, s=s, d=d):
            q = mx.random.normal((b, h, s, d))
            k = mx.random.normal((b, h, s, d))
            v = mx.random.normal((b, h, s, d))
            scale = mx.array(1.0 / math.sqrt(d), dtype=mx.float32)
            mx.eval(q, k, v, scale)
            def _run():
                scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * scale
                return mx.matmul(mx.softmax(scores, axis=-1), v)
            return _run
        add(bid, f"MLX Attention {b}x{h}x{s}x{d}", "model_transformer", "attention", _mk)

    # 7. Indexing (4)
    def _idx1():
        a = mx.random.normal((1024, 1024))
        mx.eval(a)
        return lambda: a[256:768, 256:768] + 0.0
    add("IDX-001", "MLX Slice 1024x1024 -> 512x512", "indexing", "slice", _idx1)

    def _idx4():
        table = mx.random.normal((10000, 256))
        idx = mx.random.randint(0, 10000, (1024,))
        mx.eval(table, idx)
        return lambda: table[idx]
    add("IDX-004", "MLX Gather Embedding 10000x256", "indexing", "gather", _idx4)

    def _idx6():
        ts = [mx.random.normal((512, 512)) for _ in range(4)]
        mx.eval(*ts)
        return lambda: mx.concatenate(ts, axis=0)
    add("IDX-006", "MLX Concatenate 4x 512x512", "indexing", "concatenate", _idx6)

    def _idx7():
        a = mx.random.normal((512, 512))
        mx.eval(a)
        return lambda: mx.pad(a, [(64, 64), (64, 64)])
    add("IDX-007", "MLX Pad 512x512 -> 640x640", "indexing", "pad", _idx7)

    # 8. Model MLP (5)
    for bid, bs, layers in [
        ("MLP-INF-001", 1, [784, 256, 10]),
        ("MLP-INF-002", 32, [784, 256, 10]),
        ("MLP-INF-003", 128, [784, 256, 10]),
        ("MLP-INF-004", 32, [784, 512, 256, 128, 10]),
    ]:
        def _mk(bs=bs, layers=layers):
            x = mx.random.normal((bs, layers[0]))
            ws = [mx.random.normal((layers[i], layers[i + 1])) * 0.01 for i in range(len(layers) - 1)]
            bs_ = [mx.zeros((layers[i + 1],)) for i in range(len(layers) - 1)]
            mx.eval(x, *ws, *bs_)
            def _run():
                h = x
                for i in range(len(ws)):
                    h = mx.matmul(h, ws[i]) + bs_[i]
                    if i < len(ws) - 1:
                        h = mx.maximum(h, 0.0)
                return h
            return _run
        add(bid, f"MLX MLP BS={bs} {layers}", "model_mlp", "mlp_inference", _mk)

    def _ffn():
        x = mx.random.normal((32, 128, 768))
        w1 = mx.random.normal((768, 3072)) * 0.02
        b1 = mx.zeros((3072,))
        w2 = mx.random.normal((3072, 768)) * 0.02
        b2 = mx.zeros((768,))
        mx.eval(x, w1, b1, w2, b2)
        def _run():
            flat = mx.reshape(x, (32 * 128, 768))
            h = mx.matmul(flat, w1) + b1
            h = h * mx.sigmoid(1.702 * h)
            h = mx.matmul(h, w2) + b2
            return mx.reshape(h, (32, 128, 768))
        return _run
    add("MLP-INF-005", "MLX FFN 768->3072->768 GELU (BS=32, Seq=128)", "model_mlp", "ffn_gelu", _ffn)

    return suite


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", "-q", action="store_true")
    p.add_argument("--category", "-c", default=None)
    p.add_argument("--filter", "-f", default=None)
    p.add_argument("--output", "-o", required=True)
    args = p.parse_args()

    warmup = 3 if args.quick else 10
    iters = 10 if args.quick else 50
    suite = build_suite()
    if args.category:
        suite = [s for s in suite if s[2] == args.category]
    if args.filter:
        pat = args.filter.lower()
        suite = [s for s in suite if pat in s[0].lower() or pat in s[1].lower() or pat in s[3].lower()]

    results = []
    for i, (bid, name, cat, op, setup) in enumerate(suite, 1):
        fn = setup()
        mean_ms, std_ms = time_op(fn, warmup, iters)
        print(f"[{100*i//len(suite):3d}%] {bid:<14s} MLX: {mean_ms:7.3f}ms (±{std_ms:.3f}ms)")
        results.append({
            "id": bid,
            "name": name,
            "category": cat,
            "operation": op,
            "mlxMeanMs": mean_ms,
            "mlxStdDevMs": std_ms,
            "iterations": iters,
        })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }, indent=2))
    print(f"Saved MLX baseline: {out}")


if __name__ == "__main__":
    main()
