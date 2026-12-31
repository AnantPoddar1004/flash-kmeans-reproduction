# Flash-KMeans · Benchmarking FlashAssign

[Technical report](REPORT.md) · [Interactive explainer](https://anantpoddar1004.github.io/flash-kmeans-reproduction/) · [Benchmark code](fig4_repro.py) · [Results](results.json)

How much faster is exact k-means assignment if the GPU never writes the full point–centroid distance table? I tested the assignment benchmark from [Flash-KMeans, Figure 4 (left)](https://arxiv.org/html/2603.09229v2) on an NVIDIA H200. In the headline benchmark, FlashAssign ran **9.01× faster than the standard path**, compared with **21.2×** in the paper. The memory savings held up, and all assignments I checked matched an independent FP32 reference.

| Headline case | Standard assignment | FlashAssign |
| --- | ---: | ---: |
| Mean latency | 67.38 ms | 7.48 ms |
| Peak GPU allocation | 64.29 GB | 0.30 GB |

The result covers one batch of 1,048,576 points and 8,192 centroids, with 128 features and FP16 inputs. Across all six shapes, the measured speedups were 7.73–9.48×. [Primary measurements](results.json)

## Why it saves memory

The standard path writes every distance to GPU memory, then reads the table back to find each row’s minimum. FlashAssign computes distances in tiles and keeps only the nearest centroid seen so far for each point. Both paths evaluate the distances. The difference is how much intermediate data moves through GPU memory.

[![Preview of the interactive comparison: a full distance table versus a running nearest centroid](assets/flashassign-preview.svg)](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)

## What explains the speedup gap?

- **The baseline accounts for most of it.** The authors’ Torch fallback took **67.38 ms** here versus **122.5 ms** in the paper. Even pairing my baseline with the paper’s **5.8 ms** FlashAssign time would give only **11.6×**.
- **CUDA and kernel tuning recovered part of the gap.** Matching the paper’s CUDA version moved the ratio from **8.6× to 9.01×**. A separate 54-setting sweep brought FlashAssign down to **6.19 ms**, close to the paper’s kernel time, and raised the ratio to **10.89×**.
- **Where could the extra 55 ms in the paper’s baseline come from?** With the original Figure 4 script unavailable, I’d test three possibilities:
  - **Precision.** My Torch path stores the scores in FP16. If an intermediate were promoted to FP32, one full table would grow from **16 GiB to 32 GiB**, doubling the bytes moved per pass over that buffer.
  - **Kernel and memory traffic.** Did the baseline use the same cuBLAS matmul and separate PyTorch distance and `argmin` operations? An extra full-table copy or a different reduction kernel could change the timing even with FP16 throughout.
  - **Timing scope.** I precompute point norms and time warmed-up iterations with CUDA events. I’d profile the matmul, distance arithmetic, and `argmin` separately, then check how much including setup changes the result.

[Timing breakdown and counterfactuals](REPORT.md#5-where-the-headline-discrepancy-comes-from) · [Benchmark setup and limitations](REPORT.md#8-method-deviations-and-limitations)

This was a Reproduce with ML Intern hackathon project. I used Hugging Face ML Intern to help develop and debug the benchmark, and directed checks on the baseline, CUDA version, and kernel configuration. [Experiment traces](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace) · [Run log](modal_run.log)

## Run the benchmark

With [Modal](https://modal.com/) configured, start with a smoke test on an H200.

```sh
python -m pip install modal
modal token new
modal run modal_app.py --smoke
```

See the [full run instructions](REPORT.md#9-reproduce), [environment](ENVIRONMENT.md), and [log coverage](LOGS.md). The repo includes the primary CUDA 12.8 results and the [initial CUDA 13.2 run](results_cu132.json) and its [replicate](results_cu132_replicate.json).
