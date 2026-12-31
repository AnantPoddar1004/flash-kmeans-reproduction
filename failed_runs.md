# Recovered failed-run excerpts

These excerpts were recovered from the original agent session and the surviving primary log. They
are provided for auditability; they are **not represented as complete Modal account history**.
Local usernames and home paths are redacted. Each entry lists the failure and the corresponding fix.

## 1. Initial image build: `git` was unavailable

The first image used a `git+https://` dependency in a minimal Modal image without the git binary:

```text
ERROR: Error [Errno 2] No such file or directory: 'git' while executing command git version
ERROR: Cannot find command 'git' - do you have 'git' installed and in your PATH?
Terminating task due to error: failed to run builder command
```

**Fix:** install the exact same pinned Flash-KMeans commit from GitHub's archive tarball instead.

## 2. Smoke measurements completed, then report assembly raised `KeyError`

The smoke shapes lacked the paper-only `paper_speedup` annotation:

```text
Wrote /tmp/results.json
Stopping app - uncaught exception raised locally: KeyError('paper_speedup').
KeyError: 'paper_speedup'
```

The measured standard and FlashAssign smoke results had already been written. The failure was in
summary/report assembly, not the CUDA kernels.

**Fix:** remove paper-report assembly from the remote benchmark and local wrapper; retain raw JSON
as the source of truth and perform paper comparisons in the report.

## 3. Modal rejected pip flags inside `pip_install`

```text
InvalidError: Package list for `Image.pip_install` cannot contain other arguments;
try the `extra_options` parameter
```

**Fix:** move away from inline pip flags.

## 4. The subsequent `extra_options` form was stringified incorrectly

```text
Step 1: RUN python -m pip install torch==2.7.1+cu128 ['--index-url', 'https://download.pytorch.org/whl/cu128']
ERROR: Invalid requirement: '[--index-url,': Expected package name at the start of dependency specifier
```

**Fix:** use a plain `run_commands("python -m pip install ... --index-url ...")` layer. The primary
run subsequently confirmed `torch 2.7.1+cu128`, Triton 3.3.1, and CUDA 12.8.

## 5. FAISS aborted natively on H200

```text
Faiss assertion 'err__ == cudaSuccess' failed in faiss::gpu::runL2Norm ...
details: CUDA error 209 no kernel image is available for execution on the device
Benchmark FAILED - wrote fig4_debug.json
```

**Fix:** retain FAISS only as an optional arm inside a subprocess so its native `abort()` cannot
kill the parent benchmark. The full primary log records `faiss child exit -6` for every shape and
`"faiss": null` plus the error text in `results.json`. No FAISS timing is claimed.

## 6. A Python SIGABRT handler did not contain the native FAISS abort

```text
Faiss assertion 'err__ == cudaSuccess' failed ...
details: CUDA error 209 no kernel image is available for execution on the device
Runner terminated.
```

**Fix:** replace signal-handler containment with process isolation. The child regenerates identical
seeded tensors; a native crash kills only that child and becomes structured error evidence.

## 7. cuVS import failures

The recovered smoke sequence first reported a missing `libcuvs_c.so`; after preloading attempts,
the surviving primary results and log record:

```text
CUVS ERROR: OSError('.../libcuvs.so: undefined symbol:
__nvJitLinkGetLinkedCubinSize_12_9, version libnvJitLink.so.12')
```

**Outcome:** stop treating cuVS as a prerequisite. It remains an unmeasured optional arm because the
installed cuVS expected a CUDA 12.9 nvJitLink symbol while the paper-pinned Torch stack supplied
CUDA 12.8. The decisive standard and FlashAssign arms continued normally.

## Earlier successful CUDA 13.2 runs

Their structured results survive as `results_cu132.json` and `results_cu132_replicate.json`.
Separate full terminal logs for those two runs were not recovered; this limitation is explicit in
`LOGS.md` rather than being filled with reconstructed output.
