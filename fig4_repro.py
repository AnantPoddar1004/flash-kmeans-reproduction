#!/usr/bin/env python3
"""Reproduce Figure 4 (left) of "Flash-KMeans: Fast and Memory-Efficient Exact
K-Means" (arXiv:2603.09229v2): assignment-stage latency on one GPU.

Measures, for six shapes (all D=128, fp16):
  STANDARD    materialize the (B, N, K) fp16 distance matrix via cuBLAS einsum,
              then torch.argmin - exactly the assignment portion of the
              authors' torch fallback (benchmark_flash_kmeans.py::_euclid_iter_torch).
  FLASHASSIGN euclid_assign_triton from flash-kmeans at pinned commit
              b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0 (fused distance + online argmin).

Both are timed with CUDA events (per-rep) after warmup, on identical tensors.
Assignments are independently checked against an fp32 argmin reference using
the authors' tie-tolerance rule, and compared with each other.

Usage: python fig4_repro.py [--smoke] [--reps 20] [--output results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

D = 128

# Paper Figure 4 (left) shapes, in printed order, with the speedups on the bars.
# "1M/512K/64K/1K/4K/8K" are read as powers of two, consistent with the paper's
# own use of N=33M ~= 2^25 elsewhere (exact integers are not stated in the paper).
SHAPES = [
    dict(label="B=1 N=1M K=1K",   b=1,  n=1048576, k=1024, paper_speedup=17.5),
    dict(label="B=1 N=1M K=4K",   b=1,  n=1048576, k=4096, paper_speedup=19.6),
    dict(label="B=1 N=1M K=8K",   b=1,  n=1048576, k=8192, paper_speedup=21.2,
         paper_std_ms=122.5, paper_flash_ms=5.8),
    dict(label="B=1 N=512K K=8K", b=1,  n=524288,  k=8192, paper_speedup=20.9),
    dict(label="B=32 N=64K K=1K", b=32, n=65536,   k=1024, paper_speedup=18.3),
    dict(label="B=32 N=64K K=4K", b=32, n=65536,   k=4096, paper_speedup=19.5),
]

SMOKE_SHAPES = [
    dict(label="smoke B=2 N=8K K=64",  b=2, n=8192, k=64),
    dict(label="smoke B=2 N=8K K=128", b=2, n=8192, k=128),
]


def timed(fn, warmup, reps):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def stats(times):
    return {
        "mean_ms": round(sum(times) / len(times), 4),
        "min_ms": round(min(times), 4),
        "max_ms": round(max(times), 4),
    }


def reference_check(x, c, subset, cand, dtype_name):
    """fp32 reference argmin on the first `subset` points; authors' tie-tolerance rule."""
    import torch
    xs = x[:, :subset].float()
    cs = c.float()
    x_sq = xs.pow(2).sum(-1)
    c_sq = cs.pow(2).sum(-1)
    ref = (
        x_sq[:, :, None] + c_sq[:, None, :]
        - 2.0 * torch.einsum("bnd,bkd->bnk", xs, cs)
    ).clamp_min_(0.0)
    ref_ids = ref.argmin(-1)
    tol = 2e-2 if dtype_name in ("float16", "bfloat16") else 1e-3
    total = int(ref_ids.numel())
    out = {}
    for name, ids in cand.items():
        ids_sub = ids[:, :subset].long()
        same = ids_sub == ref_ids
        d_ref = ref.gather(-1, ref_ids.unsqueeze(-1)).squeeze(-1)
        d_cand = ref.gather(-1, ids_sub.unsqueeze(-1)).squeeze(-1)
        rel = (d_cand - d_ref).abs() / (d_ref.abs() + 1e-3)
        bad_mask = (~same) & (rel > tol)
        bad = int(bad_mask.sum())
        entry = {
            "exact_match_pct": round(100.0 * same.float().mean().item(), 3),
            "within_tol_pct": round(100.0 * (total - bad) / total, 3),
            "violations": bad,
            "total_checked": total,
            "tol": tol,
        }
        if bad:
            entry["worst_rel_diff"] = round(rel[bad_mask].max().item(), 6)
        out[name] = entry
    del ref
    return out


def env_info(device):
    import torch
    import triton
    props = torch.cuda.get_device_properties(device)
    info = {
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "total_memory_gb": round(props.total_memory / 2**30, 1),
        "sm_count": getattr(props, "multi_processor_count", None),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_fp16_reduced_precision_reduction":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "hostname": platform.node(),
    }
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,pstate,clocks.sm,"
                            "clocks.max.sm,power.limit,temperature.gpu,power.draw",
             "--format=csv"],
            capture_output=True, text=True, timeout=15,
        )
        info["nvidia_smi"] = smi.stdout.strip() or smi.stderr.strip()
    except Exception as e:  # noqa: BLE001
        info["nvidia_smi"] = "unavailable: " + repr(e)
    return info


def faiss_child_main(b, n, k, dtype_name, seed, warmup, reps, ref_subset):
    """Child process for the FAISS arm: regenerates the SAME seeded tensors as
    the parent (manual_seed then the same randn sequence), times the same
    protocol, and prints 'FAISSCHILD <json>'. A native crash here (the
    documented sm_90 wheel gap) kills only this child, never the benchmark."""
    import torch
    import faiss
    import faiss.contrib.torch_utils  # noqa: F401 - enables torch CUDA tensors
    device = "cuda"
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(seed)
    x = torch.randn(b, n, D, device=device, dtype=dtype)
    c = torch.randn(b, k, D, device=device, dtype=dtype)
    faiss_res = faiss.StandardGpuResources()
    idxs, xf_list = [], []
    for i in range(b):
        idx_i = faiss.GpuIndexFlatL2(faiss_res, D, faiss.GpuIndexFlatConfig())
        idx_i.add(c[i].float().contiguous())  # centroids = database
        idxs.append(idx_i)
        xf_list.append(x[i].float().contiguous())  # points = queries
    torch.cuda.synchronize()

    def faiss_assign():
        parts = [idxs[i].search(xf_list[i], 1)[1].reshape(-1) for i in range(b)]
        return torch.stack(parts).unsqueeze(0)

    torch.cuda.reset_peak_memory_stats()
    times = timed(faiss_assign, warmup, reps)
    peak = torch.cuda.max_memory_allocated()
    ids = faiss_assign()
    out = {"stats": stats(times), "peak_mem_gb": round(peak / 2**30, 2),
           "ref_subset": ref_subset, "ids": ids[:, :ref_subset].tolist()}
    print("FAISSCHILD " + json.dumps(out), flush=True)


def run_shape(shape, args, flash_mod, device):
    import torch
    b, n, k = shape["b"], shape["n"], shape["k"]
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    x = torch.randn(b, n, D, device=device, dtype=dtype)
    c = torch.randn(b, k, D, device=device, dtype=dtype)
    x_sq_std = (x ** 2).sum(-1)           # fp16 - matches authors' torch fallback
    x_sq_f32 = x.float().pow(2).sum(-1)   # fp32 - what flash-kmeans expects
    c_sq_f32 = c.float().pow(2).sum(-1)

    # ---------- standard baseline (authors' materialize + argmin) ----------
    def std_assign():
        cent_sq = (c ** 2).sum(-1)
        cross = torch.einsum("bnd,bkd->bnk", x, c)
        dist = (x_sq_std[:, :, None] + cent_sq[:, None, :] - 2.0 * cross).clamp_min_(0.0)
        return dist.argmin(dim=-1)

    torch.cuda.reset_peak_memory_stats()
    std_times = timed(std_assign, args.warmup, args.reps)
    peak_std = torch.cuda.max_memory_allocated()
    std_ids = std_assign()  # deterministic; used for the correctness check

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    result = {"shape": shape["label"], "b": b, "n": n, "k": k, "d": D,
              "dtype": args.dtype,
              "standard": {**stats(std_times),
                           "peak_mem_gb": round(peak_std / 2**30, 2)}}

    # ---------- FlashAssign ----------
    flash_ids = None
    if flash_mod is not None:
        try:
            out_buf = torch.empty((b, n), device=device, dtype=torch.int32)
            def flash_assign():
                return flash_mod.euclid_assign_triton(x, c, x_sq_f32, out_buf, c_sq_f32)
            t0 = time.perf_counter()
            flash_ids = flash_assign()  # first call: Triton compile, excluded from timing
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t0
            flash_times = timed(flash_assign, args.warmup, args.reps)
            peak_flash = torch.cuda.max_memory_allocated()
            result["flash"] = {**stats(flash_times),
                               "first_call_incl_compile_s": round(compile_s, 3),
                               "peak_mem_gb": round(peak_flash / 2**30, 2)}
        except Exception as e:  # noqa: BLE001
            result["flash"] = None
            result["flash_error"] = repr(e)
            print("FLASH ERROR:", repr(e), flush=True)
    else:
        result["flash"] = None

    # ---------- FlashAssign, Triton autotune variant (tuned on THIS stack) ----------
    flash_auto_ids = None
    if flash_mod is not None and args.flash_autotune:
        try:
            out_buf2 = torch.empty((b, n), device=device, dtype=torch.int32)
            def flash_assign_auto():
                return flash_mod.euclid_assign_triton(
                    x, c, x_sq_f32, out_buf2, c_sq_f32, use_heuristic=False)
            t0 = time.perf_counter()
            flash_auto_ids = flash_assign_auto()  # first call runs the full autotune sweep
            torch.cuda.synchronize()
            autotune_s = time.perf_counter() - t0
            auto_times = timed(flash_assign_auto, args.warmup, args.reps)
            peak_auto = torch.cuda.max_memory_allocated()
            arm = {**stats(auto_times),
                   "first_call_incl_autotune_s": round(autotune_s, 3),
                   "peak_mem_gb": round(peak_auto / 2**30, 2)}
            try:
                arm["best_config"] = str(flash_mod._euclid_assign_kernel_autotuned.best_config)
            except Exception:  # noqa: BLE001
                pass
            result["flash_autotune"] = arm
        except Exception as e:  # noqa: BLE001
            result["flash_autotune"] = None
            result["flash_autotune_error"] = repr(e)
            print("FLASH AUTOTUNE ERROR:", repr(e), flush=True)

    # ---------- FAISS GPU brute-force baseline (subprocess-isolated) ----------
    # faiss's C++ assertions abort() the whole process, and a Python SIGABRT
    # handler does NOT fire for aborts raised inside native code (verified in
    # our own smoke run). So this arm runs in a child process that regenerates
    # the same seeded tensors, times the same protocol, and reports back via
    # stdout. A child crash (the documented sm_90 wheel gap:
    # Di-Is/faiss-gpu-wheels#120) is recorded as faiss_error and cannot kill
    # the benchmark.
    faiss_ids = None
    if args.faiss:
        f_subset = min(args.ref_subset, n, max(4096, int(32e9 / (b * k * 4))))
        cmd = [sys.executable, os.path.abspath(__file__), "--faiss-child",
               "--child-b", str(b), "--child-n", str(n), "--child-k", str(k),
               "--dtype", args.dtype, "--seed", str(args.seed),
               "--warmup", str(args.warmup), "--reps", str(args.reps),
               "--ref-subset", str(f_subset)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            lines = [l for l in proc.stdout.splitlines() if l.startswith("FAISSCHILD ")]
            if proc.returncode != 0 or not lines:
                tail = ((proc.stderr or "") + (proc.stdout or ""))[-500:]
                result["faiss"] = None
                result["faiss_error"] = "faiss child exit %d: %s" % (proc.returncode, tail)
                print("FAISS ERROR (child):", result["faiss_error"], flush=True)
            else:
                out = json.loads(lines[-1][len("FAISSCHILD "):])
                result["faiss"] = {**out["stats"], "peak_mem_gb": out["peak_mem_gb"],
                                   "note": "GpuIndexFlatL2 brute force, fp32 input (FAISS computes"
                                           " in fp32); index.add excluded; ran in subprocess"}
                faiss_ids = torch.tensor(out["ids"], device="cuda", dtype=torch.long)
        except Exception as e:  # noqa: BLE001
            result["faiss"] = None
            result["faiss_error"] = repr(e)
            print("FAISS ERROR:", repr(e), flush=True)

    # ---------- cuVS brute-force baseline (RAPIDS; the FAISS-replacement arm) ----------
    # FAISS pip wheels lack sm_90 kernels (documented upstream), so the
    # existing-library brute-force measurement on Hopper uses cuVS instead:
    # cuvs.neighbors.brute_force with metric=sqeuclidean, fp32 inputs, k=1,
    # index build excluded, same timing protocol as every other arm.
    cuvs_ids = None
    if args.cuvs:
        try:
            try:
                from cuvs.neighbors import brute_force as cuvs_bf
            except (ImportError, OSError) as ie:
                s = str(ie)
                if "libcuvs" not in s and "nvJitLink" not in s:
                    raise
                # Two packaging wrinkles with RAPIDS wheels on a torch-cu128
                # image (both observed in our smoke runs):
                # 1) missing libcuvs_c.so -> locate it in site-packages and
                #    preload RTLD_GLOBAL.
                # 2) 'undefined symbol: __nvJitLinkGetLinkedCubinSize_12_9' ->
                #    libcuvs 26.x needs a CUDA-12.9 nvJitLink; torch 2.7.1+cu128
                #    bundles 12.8. The image installs nvidia-nvjitlink-cu12
                #    (>=12.9); preload it RTLD_GLOBAL first, per the RAPIDS
                #    documented torch-coexistence remedy.
                import ctypes
                import glob
                import site
                preloaded = []
                jl = []
                for sp in site.getsitepackages():
                    jl += glob.glob(os.path.join(
                        sp, "nvidia", "nvjitlink", "lib", "libnvJitLink.so*"))
                if jl:
                    ctypes.CDLL(jl[0], mode=ctypes.RTLD_GLOBAL)
                    preloaded.append(jl[0])
                cands = []
                for sp in site.getsitepackages():
                    cands += glob.glob(os.path.join(sp, "**", "libcuvs_c.so*"),
                                       recursive=True)
                if cands:
                    ctypes.CDLL(cands[0], mode=ctypes.RTLD_GLOBAL)
                    preloaded.append(cands[0])
                try:
                    from cuvs.neighbors import brute_force as cuvs_bf
                except (ImportError, OSError) as ie2:
                    present = []
                    for sp in site.getsitepackages():
                        present += glob.glob(os.path.join(sp, "libcuvs*"))
                        present += glob.glob(os.path.join(sp, "*cuvs*"))
                        present += glob.glob(os.path.join(sp, "nvidia", "*"))
                    raise RuntimeError(
                        "cuvs import failed after preloading %r: %r; present: %s"
                        % (preloaded, ie2, present[:20])) from ie2
            bf_idx, bf_x = [], []
            for i in range(b):
                bf_idx.append(cuvs_bf.build(c[i].float().contiguous(), metric="sqeuclidean"))
                bf_x.append(x[i].float().contiguous())
            torch.cuda.synchronize()

            def cuvs_assign():
                parts = []
                for i in range(b):
                    _, neighbors = cuvs_bf.search(bf_idx[i], bf_x[i], 1)
                    t = neighbors if isinstance(neighbors, torch.Tensor) \
                        else torch.from_dlpack(neighbors)
                    parts.append(t.reshape(-1).long())
                return torch.stack(parts).unsqueeze(0)

            torch.cuda.reset_peak_memory_stats()
            cu_times = timed(cuvs_assign, args.warmup, args.reps)
            peak_cu = torch.cuda.max_memory_allocated()
            cuvs_ids = cuvs_assign()
            result["cuvs"] = {**stats(cu_times),
                              "peak_mem_gb": round(peak_cu / 2**30, 2),
                              "note": "cuVS brute_force (RAPIDS), fp32 input, k=1;"
                                      " index build excluded; B>1 searched per batch"
                                      " in Python, matching the FAISS arm's loop"}
        except Exception as e:  # noqa: BLE001
            result["cuvs"] = None
            result["cuvs_error"] = repr(e)
            print("CUVS ERROR:", repr(e), flush=True)

    # ---------- correctness ----------
    cand = {"standard": std_ids}
    if flash_ids is not None:
        cand["flash"] = flash_ids
    if flash_auto_ids is not None:
        cand["flash_autotune"] = flash_auto_ids
    if faiss_ids is not None:
        cand["faiss"] = faiss_ids
    if cuvs_ids is not None:
        cand["cuvs"] = cuvs_ids
    subset = min(args.ref_subset, n, max(4096, int(32e9 / (b * k * 4))))
    result["ref_subset"] = subset
    result["correctness"] = reference_check(x, c, subset, cand, args.dtype)

    if flash_ids is not None:
        result["speedup_mean"] = round(result["standard"]["mean_ms"] / result["flash"]["mean_ms"], 2)
        result["speedup_min"] = round(result["standard"]["min_ms"] / result["flash"]["min_ms"], 2)
        if result.get("flash_autotune"):
            result["speedup_autotune_mean"] = round(
                result["standard"]["mean_ms"] / result["flash_autotune"]["mean_ms"], 2)
    if result.get("faiss") and flash_ids is not None:
        result["speedup_flash_vs_faiss"] = round(
            result["faiss"]["mean_ms"] / result["flash"]["mean_ms"], 2)
    if result.get("cuvs") and flash_ids is not None:
        result["speedup_flash_vs_cuvs"] = round(
            result["cuvs"]["mean_ms"] / result["flash"]["mean_ms"], 2)

    print("RESULT " + json.dumps(result), flush=True)
    del x, c, x_sq_std, x_sq_f32, c_sq_f32, std_ids, flash_ids, flash_auto_ids, faiss_ids, cuvs_ids
    torch.cuda.empty_cache()
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ref-subset", type=int, default=131072,
                   help="max points per batch for the fp32 reference check")
    p.add_argument("--smoke", action="store_true", help="tiny shapes, ~1 min")
    p.add_argument("--no-faiss", dest="faiss", action="store_false",
                   help="skip the FAISS GPU brute-force baseline arm")
    p.add_argument("--no-flash-autotune", dest="flash_autotune", action="store_false",
                   help="skip the Triton autotune FlashAssign arm")
    p.add_argument("--no-cuvs", dest="cuvs", action="store_false",
                   help="skip the cuVS brute-force baseline arm")
    p.add_argument("--faiss-child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--child-b", type=int, default=1)
    p.add_argument("--child-n", type=int, default=1)
    p.add_argument("--child-k", type=int, default=1)
    p.add_argument("--output", default="results.json")
    return p.parse_args()


def main():
    args = parse_args()
    if args.faiss_child:
        faiss_child_main(args.child_b, args.child_n, args.child_k, args.dtype,
                         args.seed, args.warmup, args.reps, args.ref_subset)
        return
    import torch
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    device = "cuda"
    # fp32 reference must not silently drop to TF32.
    torch.set_float32_matmul_precision("highest")

    env = env_info(device)
    print("ENV " + json.dumps(env), flush=True)

    shapes = SMOKE_SHAPES if args.smoke else SHAPES

    flash_mod = None
    try:
        import flash_kmeans.assign_euclid_triton as fk
        flash_mod = fk
    except Exception as e:  # noqa: BLE001
        print("WARNING: flash-kmeans import failed; FlashAssign will be skipped:",
              repr(e), flush=True)

    results = []
    for shape in shapes:
        print("=== " + shape["label"], flush=True)
        results.append(run_shape(shape, args, flash_mod, device))

    out = {
        "env": env,
        "protocol": {"warmup": args.warmup, "reps": args.reps, "dtype": args.dtype,
                     "seed": args.seed, "d": D,
                     "timing": "CUDA events, per-rep, torch.cuda.synchronize between reps",
                     "baseline": "cuBLAS einsum materializing (B,N,K) fp16 + argmin (authors' torch fallback assignment)",
                     "flash": "flash_kmeans.assign_euclid_triton.euclid_assign_triton @ b2c1c83, use_heuristic=True (default)"},
        "results": results,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print("Wrote " + args.output, flush=True)


if __name__ == "__main__":
    main()
