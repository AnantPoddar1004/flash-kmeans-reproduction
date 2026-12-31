"""Modal wrapper: runs fig4_repro.py on a Modal H200 pinned to the paper's CUDA 12.8.

The first run (results on the Hub) used Modal's default torch 2.15.0+cu132 /
triton 3.9.0. This image pins the paper-era stack instead:
  torch==2.7.1+cu128  (CUDA 12.8 runtime, the version the paper reports)
  triton 3.3.x        (pulled in as a torch 2.7.1 dependency)
plus the library brute-force arms: faiss-gpu-cu12 (attempted, but its pip
  wheels ship no sm_90 kernels so it is expected to fail soft on H200) and
  cuvs-cu12 + cupy (RAPIDS cuVS brute force, the Hopper-capable substitute).

Usage:
    pip install -U modal
    modal token new                  # one-time login with your Modal account
    modal run modal_app.py --smoke   # ~2-3 min sanity run first (recommended)
    modal run modal_app.py 2>&1 | tee modal_run.log
                                     # full run: six paper shapes + FAISS +
                                     # autotune arms, ~15-20 min

Produces results.json in the current directory; the tee'd modal_run.log is the
console-log artifact the submission checklist wants. Send both back.
"""
import modal

FLASH_KMEANS_COMMIT = "b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy")
    # Paper-era CUDA: 12.8. Plain shell command: this Modal version mishandles
    # both inline pip flags (InvalidError) and extra_options (list gets
    # stringified into the command).
    .run_commands("python -m pip install --no-cache-dir torch==2.7.1+cu128 "
                  "--index-url https://download.pytorch.org/whl/cu128")
    .pip_install("faiss-gpu-cu12")
    # cuVS: RAPIDS brute-force, Hopper-capable (FAISS pip wheels are not).
    # Plain run_commands: this Modal version mangles inline pip flags.
    .run_commands("python -m pip install --no-cache-dir cuvs-cu12 cupy-cuda12x "
                  "nvidia-nvjitlink-cu12 "
                  "--extra-index-url https://pypi.nvidia.com")
    # tarball URL, not git+https://: Modal's slim image has no git binary
    .pip_install("https://github.com/svg-project/flash-kmeans/archive/"
                 + FLASH_KMEANS_COMMIT + ".tar.gz")
    .add_local_file(local_path="fig4_repro.py", remote_path="/root/fig4_repro.py")
)

app = modal.App("flash-kmeans-fig4-repro-cu128", image=image)


@app.function(gpu="H200", timeout=2400)
def run_benchmark(extra_args: str) -> str:
    import subprocess
    import sys

    cmd = [sys.executable, "/root/fig4_repro.py", "--output", "/tmp/results.json"]
    if extra_args:
        cmd += extra_args.split()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2340)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
        # Return the failure as data instead of raising, so the full error
        # survives scrollback and lands in a local file for debugging.
        import json
        return json.dumps({"failed": True, "returncode": proc.returncode,
                           "stdout_tail": proc.stdout[-6000:],
                           "stderr_tail": proc.stderr[-6000:]})
    with open("/tmp/results.json") as f:
        return f.read()


@app.local_entrypoint()
def main(smoke: bool = False, no_faiss: bool = False, no_autotune: bool = False,
         no_cuvs: bool = False):
    extra = []
    if smoke:
        extra.append("--smoke")
    if no_faiss:
        extra.append("--no-faiss")
    if no_autotune:
        extra.append("--no-flash-autotune")
    if no_cuvs:
        extra.append("--no-cuvs")
    raw = run_benchmark.remote(" ".join(extra))
    if raw.startswith('{"failed"'):
        with open("fig4_debug.json", "w") as f:
            f.write(raw)
        print("Benchmark FAILED - wrote fig4_debug.json; paste its contents back.")
        return
    with open("results.json", "w") as f:
        f.write(raw)
    print("Saved results.json - send it back with modal_run.log for the verdict.")
