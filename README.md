# Flash-KMeans · Benchmarking FlashAssign

[Technical report](REPORT.md) · [Interactive explainer](https://anantpoddar1004.github.io/flash-kmeans-reproduction/) · [Benchmark code](fig4_repro.py) · [Results](results.json)

I reproduced the assignment benchmark from [Flash-KMeans, Figure 4 (left)](https://arxiv.org/html/2603.09229v2) on the same GPU model and CUDA version used in the paper (H200, CUDA 12.8). FlashAssign cut peak allocation sharply, and every assignment I checked matched an independent FP32 reference. Across six shapes I measured **7.73–9.48×** speedups versus the reported **17.5–21.2×**.

| Headline case | Standard assignment | FlashAssign |
| --- | ---: | ---: |
| Mean latency | 67.38 ms | 7.48 ms |
| Peak GPU allocation | 64.29 GB | 0.30 GB |

The result covers one batch of 1,048,576 points and 8,192 centroids, with 128 features and FP16 inputs. [Primary measurements](results.json)

## Why I picked this paper

I picked FlashAssign because it makes a familiar space-complexity idea tangible on a GPU. When the next operation only needs a minimum, keeping a running minimum can save both storage and the time spent moving data. The same idea applies to other GPU workloads that reduce large intermediate results.

The explainer puts both paths side by side. The standard path writes the full distance table to GPU memory and reads it back for `argmin`. FlashAssign computes the same distances in tiles, keeping each point’s best distance and centroid ID on chip as it goes. The animation shows where the memory traffic goes away and how both paths arrive at the same assignments.

[![Preview of the interactive comparison: a full distance table versus a running nearest centroid](assets/flashassign-preview.svg)](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)

## What explains the speedup gap?

- **The baseline timing drives most of the ratio gap.** The authors’ Torch fallback took **67.38 ms** here versus **122.5 ms** in the paper. Pairing my baseline with the paper’s **5.8 ms** FlashAssign time would still give **11.6×**.
- **The FlashAssign timing is closer.** The headline ratio was **8.6×** on CUDA 13.2 and **9.01×** on CUDA 12.8. On CUDA 12.8, a separate 54-setting sweep brought FlashAssign to **6.19 ms**, close to the paper’s **5.8 ms**, and the ratio to **10.89×**.

The original Figure 4 script wasn’t available. A few implementation details could contribute to the roughly **55 ms** baseline difference.

- **Score-buffer precision.** My Torch path stores scores in FP16. An FP32 intermediate at the headline shape would be **32 GiB instead of 16 GiB**, doubling the bytes moved per full pass over that buffer.
- **Kernel and memory traffic.** Even with FP16 storage, an extra full-table copy would add GPU memory traffic. A different matmul or `argmin` kernel could also change how quickly the table is written or reduced.
- **Timing scope.** My CUDA events bracket warmed-up assignment calls with point norms already computed. A timing window that includes point-norm computation, input preparation, or cold-start work could yield a higher number.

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
