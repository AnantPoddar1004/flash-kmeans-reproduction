# Environment notes

## Core measured environment

- NVIDIA H200, 132 SMs, 139.8 GiB visible memory
- `torch==2.7.1+cu128`
- `triton==3.3.1`
- CUDA 12.8
- `flash-kmeans` pinned at `b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0`
- Python 3.11.12 on Modal/gVisor

These versions identify the environment used for the decisive standard and FlashAssign measurements.

## Auxiliary packages left unpinned

`faiss-gpu-cu12`, `cuvs-cu12`, `cupy-cuda12x`, `nvidia-nvjitlink-cu12`, and `numpy` remain unpinned
in `requirements.txt` because their exact installed versions were not captured in the surviving
environment dump. No version numbers have been invented for this report.

FAISS and cuVS did not produce measurements: their recorded failures are in `results.json` and
`modal_run.log`. The unpinned auxiliary packages therefore must not be mistaken for additional
successful baselines. Anyone performing a fresh run should save `pip freeze` from the resulting
image if exact auxiliary-version reproducibility is needed.

## Lockfile status

There is no `uv.lock` or Dockerfile. `modal_app.py` constructs the environment, but the unpinned
layers mean a fresh build can resolve newer auxiliary packages. The official checker may continue
to show environment/lockfile warnings; these are disclosed rather than hidden with guessed pins.
