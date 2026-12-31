# Revisiting Flash-KMeans on NVIDIA H200

How much faster can k-means assign each point to its nearest centroid if it never writes the full distance table to GPU memory? I measured **7.73–9.48×** faster assignment across six workloads on an H200 with CUDA 12.8. [Figure 4 of Flash-KMeans](https://arxiv.org/html/2603.09229v2) reports **17.5–21.2×**.

## Explore the study

| Resource | What you’ll find |
| --- | --- |
| **[Interactive explainer](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)** | Race the two algorithms side by side, then [swap the baseline and kernel timings](https://anantpoddar1004.github.io/flash-kmeans-reproduction/#timings) to see why the speedup changes. |
| **[Technical report](REPORT.md)** | Follow the investigation from the 21.2× published speedup to the 9.01× reproduction, including the 54-configuration search and limits of the comparison. |
| **[Benchmark code](fig4_repro.py)** | Inspect the timing and correctness checks or [run the benchmark on an H200](REPORT.md#9-reproduce). |
| **[Raw results](results.json)** | Check latency, peak GPU allocation and assignment accuracy for all six workloads under CUDA 12.8. Compare the [CUDA 13.2 run](results_cu132.json) and [replicate](results_cu132_replicate.json). |

## Why the baseline matters

For one batch of 1,048,576 points, 8,192 centroids and 128 features, I compared both sides of the speedup calculation.

| H200 assignment benchmark | Standard | FlashAssign | Speedup |
| --- | ---: | ---: | ---: |
| Published in Figure 4 | 122.5 ms | 5.8 ms | 21.2× |
| Reproduction with default settings | 67.38 ms | 7.48 ms | 9.01× |
| After testing 54 kernel configurations | 67.38 ms | 6.19 ms | 10.89× |

Tuning brought FlashAssign within **7%** of the published latency. The bigger difference was in standard assignment, which took **45% less time** in my benchmark. Even pairing my baseline with the paper’s 5.8 ms kernel time would give only **11.6×**. That calculation illustrates how the baseline affects the ratio.

The original Figure 4 script was unavailable, so I reconstructed the baseline from the authors’ Torch fallback. The reason for the timing difference remains open. [Timing analysis](REPORT.md#5-where-the-headline-discrepancy-comes-from) · [Method and limitations](REPORT.md#8-method-deviations-and-limitations)

## What changed in GPU memory?

On the same workload, peak GPU allocation fell from **64.29 GB to 0.30 GB** with the default FlashAssign settings. FlashAssign matched the independent FP32 reference on every point checked across the six workloads. [Correctness and memory checks](REPORT.md#exactness-and-memory-checks)

I built the explainer around the part I found least intuitive. Both paths do the same distance calculations. On one side, you watch the whole table fill up before `argmin` reads it back. On the other, you see each point’s best distance and centroid ID update as the scores come in.

[![Preview of the interactive comparison: a full distance table versus a running nearest centroid](assets/flashassign-preview.svg)](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)

## Run the benchmark

With [Modal](https://modal.com/) configured, start with a smoke test on an H200.

```sh
python -m pip install modal
modal token new
modal run modal_app.py --smoke
```

See the [full run instructions](REPORT.md#9-reproduce), [environment](ENVIRONMENT.md), and [log coverage](LOGS.md). The repo includes the primary CUDA 12.8 results and the [initial CUDA 13.2 run](results_cu132.json) and its [replicate](results_cu132_replicate.json).

## Project background

I built and debugged this benchmark with Hugging Face ML Intern for the Reproduce with ML Intern hackathon. [Experiment traces](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace) · [Run log](modal_run.log)
