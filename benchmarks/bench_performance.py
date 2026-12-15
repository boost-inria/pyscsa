#!/usr/bin/env python
"""
Reproducible before/after benchmark for pyscsa, with an accuracy check.

Usage (run once per code version, then compare):

    PYTHONPATH=<old tree> python benchmarks/bench_performance.py run  --label before --out-dir bench_out
    PYTHONPATH=<new tree> python benchmarks/bench_performance.py run  --label after  --out-dir bench_out
    python benchmarks/bench_performance.py compare bench_out/before bench_out/after

`run` writes <label>.json (median/min wall time per workload) and <label>.npz
(the numerical outputs). `compare` reports speedup = t_before / t_after
(and the equivalent "% faster" = (speedup - 1) * 100) and the largest relative
difference between the outputs of the two versions, so a speedup can never be
reported without the matching accuracy figure.

All inputs are deterministic (fixed seeds, even sizes, fe = 1) so that both
versions compute the same mathematical problem.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")


def _signal(n, seed=0, noise=0.02):
    x = np.linspace(-10, 10, n)
    rng = np.random.default_rng(seed)
    return 2.0 / np.cosh(x) ** 2 + 0.5 * np.exp(-((x - 4) ** 2)) + noise * rng.standard_normal(n)


def _image(m, seed=1):
    x = np.linspace(-5, 5, m)
    X, Y = np.meshgrid(x, x)
    rng = np.random.default_rng(seed)
    # strictly positive: upstream <= 1.1.2 mishandles negative images (shift not restored),
    # so positive inputs keep the comparison between versions apples-to-apples
    return 0.2 + np.exp(-(X ** 2 + Y ** 2) / 4) + 0.02 * np.abs(rng.standard_normal((m, m)))


def build_workloads():
    from pyscsa import SCSA1D, SCSA2D
    W = {}

    for n in (256, 512, 1024):
        y = _signal(n)
        W[f"reconstruct_1d_fresh_n{n}"] = (
            lambda y=y: SCSA1D(gmma=0.5).reconstruct(y, h=0.5).reconstructed, 5 if n < 1024 else 3)
        inst = SCSA1D(gmma=0.5)
        W[f"reconstruct_1d_reused_n{n}"] = (
            lambda y=y, inst=inst: inst.reconstruct(y, h=0.5).reconstructed, 5 if n < 1024 else 3)

    for n in (256, 512):
        y = _signal(n, seed=2)
        W[f"c_scsa_n{n}_40h"] = (
            lambda y=y: SCSA1D(gmma=0.5).filter_with_c_scsa(y, n_h=40).reconstructed, 3)

    signals = [_signal(256, seed=100 + k) for k in range(30)]
    shared = SCSA1D(gmma=0.5)
    W["batch_30_signals_n256"] = (
        lambda: np.stack([shared.reconstruct(s, h=0.5).reconstructed for s in signals]), 3)

    for m in (32, 64):
        im = _image(m)
        W[f"reconstruct_2d_{m}x{m}"] = (
            lambda im=im: SCSA2D(gmma=2.0).reconstruct(im, h=0.5).reconstructed, 3)

    im = _image(64, seed=5)
    W["windowed_2d_64x64_w8_s2"] = (
        lambda: SCSA2D(gmma=2.0).reconstruct_windowed(im, h=0.5, window_size=8, stride=2), 3)
    return W


def cmd_run(args):
    os.makedirs(args.out_dir, exist_ok=True)
    import pyscsa
    W = build_workloads()
    timings, outputs = {}, {}
    for name, (fn, reps) in W.items():
        reps = args.repeats or reps
        out = fn()                                  # warm-up (also the recorded output)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        timings[name] = {"median_s": statistics.median(ts), "min_s": min(ts), "repeats": reps}
        outputs[name] = np.asarray(out)
        print(f"{name:34s} median {timings[name]['median_s']*1e3:10.2f} ms  (min {min(ts)*1e3:.2f}, n={reps})")
    meta = {"label": args.label, "pyscsa_file": os.path.dirname(pyscsa.__file__),
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count()}
    base = os.path.join(args.out_dir, args.label)
    with open(base + ".json", "w") as f:
        json.dump({"meta": meta, "timings": timings}, f, indent=2)
    np.savez_compressed(base + ".npz", **outputs)
    print("wrote", base + ".json /.npz")


def cmd_compare(args):
    a = json.load(open(args.before + ".json"))
    b = json.load(open(args.after + ".json"))
    oa, ob = np.load(args.before + ".npz"), np.load(args.after + ".npz")
    print(f"before: {a['meta']['pyscsa_file']}\nafter : {b['meta']['pyscsa_file']}")
    print(f"numpy {a['meta']['numpy']}, python {a['meta']['python']}, cpus {a['meta']['cpu_count']}\n")
    hdr = f"{'workload':34s} {'before ms':>11s} {'after ms':>10s} {'speedup':>8s} {'% faster':>9s} {'max rel diff':>13s}"
    print(hdr); print("-" * len(hdr))
    worst = 0.0
    for k in a["timings"]:
        ta, tb = a["timings"][k]["median_s"], b["timings"][k]["median_s"]
        scale = max(np.max(np.abs(oa[k])), 1e-300)
        diff = float(np.max(np.abs(oa[k] - ob[k])) / scale)
        worst = max(worst, diff)
        print(f"{k:34s} {ta*1e3:11.2f} {tb*1e3:10.2f} {ta/tb:7.2f}x {100*(ta/tb-1):8.0f}% {diff:13.2e}")
    print(f"\nlargest relative output difference across all workloads: {worst:.2e}")
    ok = worst < args.tol
    print(("ACCURACY OK" if ok else "ACCURACY CHECK FAILED") + f" (tolerance {args.tol:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--label", required=True); r.add_argument("--out-dir", default="bench_out")
    r.add_argument("--repeats", type=int, default=0, help="override the per-workload repeat count")
    r.set_defaults(fn=cmd_run)
    c = sp.add_parser("compare"); c.add_argument("before"); c.add_argument("after")
    c.add_argument("--tol", type=float, default=1e-9, help="max allowed relative output difference")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(); a.fn(a)
