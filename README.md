# Flash-KMeans · Benchmarking FlashAssign

[Technical report](REPORT.md) · [Interactive explainer](https://neurips-2026-mlintern-repro-neurips26-explainer-176474d.static.hf.space/) · [Benchmark code](fig4_repro.py) · [Results](results.json)

How much faster is exact k-means assignment if the GPU never writes the full point–centroid distance table? I tested the assignment benchmark from [Flash-KMeans, Figure 4 (left)](https://arxiv.org/html/2603.09229v2) on an NVIDIA H200. In the headline benchmark, FlashAssign ran **9.01× faster than the standard path**, compared with **21.2×** in the paper. The memory savings held up, and all assignments I checked matched an independent FP32 reference.

| Headline case | Standard assignment | FlashAssign |
| --- | ---: | ---: |
| Mean latency | 67.38 ms | 7.48 ms |
| Peak GPU allocation | 64.29 GB | 0.30 GB |

The result covers one batch of 1,048,576 points and 8,192 centroids, with 128 features and FP16 inputs. Across all six shapes, the measured speedups were 7.73–9.48×. [Primary measurements](results.json)

## Why it saves memory

The standard path writes every distance to GPU memory, then reads the table back to find each row’s minimum. FlashAssign computes distances in tiles and keeps only the nearest centroid seen so far for each point. Both paths evaluate the distances. The difference is how much intermediate data moves through GPU memory.

[![Preview of the interactive comparison: a full distance table versus a running nearest centroid](assets/flashassign-preview.svg)](https://neurips-2026-mlintern-repro-neurips26-explainer-176474d.static.hf.space/)

## How I checked the result

I reconstructed the standard path from the authors’ released Torch fallback and used their proposed hardware-derived settings for FlashAssign. Both paths used the same seeded inputs, 10 warm-ups, and 20 CUDA-event timings. I reran the benchmark on CUDA 12.8 after the first CUDA 13.2 runs showed a gap, then checked exhaustive retuning separately. Retuning improved the headline ratio to **10.89×**. The paper does not specify the configuration used for that plot, and the original plotting script was unavailable. Correctness was checked on bounded subsets. The benchmark covers assignment only.

This was a Reproduce with ML Intern hackathon project. I used Hugging Face ML Intern to help develop and debug the benchmark, and directed checks on the baseline, CUDA version, and kernel configuration. [Experiment traces](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace) · [Run log](modal_run.log)

## Run the benchmark

With [Modal](https://modal.com/) configured, start with a smoke test on an H200.

```sh
python -m pip install modal
modal token new
modal run modal_app.py --smoke
```

See the [full run instructions](REPORT.md#9-reproduce), [environment](ENVIRONMENT.md), and [log coverage](LOGS.md). The repo includes the primary CUDA 12.8 results and the [initial CUDA 13.2 run](results_cu132.json) and its [replicate](results_cu132_replicate.json).
