# Flash-KMeans · Benchmarking FlashAssign

[Technical report](REPORT.md) · [Interactive explainer](https://anantpoddar1004.github.io/flash-kmeans-reproduction/) · [Benchmark code](fig4_repro.py) · [Results](results.json)

I wanted to see how much faster k-means assignment could get just by changing what it stores. I reran the assignment benchmark from [Flash-KMeans, Figure 4 (left)](https://arxiv.org/html/2603.09229v2) on an H200 with CUDA 12.8. The drop in memory use was huge, and every assignment I checked matched my FP32 reference. The speedup was smaller than I expected. I measured **7.73–9.48×** across six shapes, compared with **17.5–21.2×** in the paper.

| Headline case | Standard assignment | FlashAssign |
| --- | ---: | ---: |
| Mean latency | 67.38 ms | 7.48 ms |
| Peak GPU allocation | 64.29 GB | 0.30 GB |

The result covers one batch of 1,048,576 points and 8,192 centroids, with 128 features and FP16 inputs. [Primary measurements](results.json)

## Why I like this paper

What I like about FlashAssign is how far a simple space-complexity idea goes on a GPU. If all you want is the nearest centroid, why save every distance? Keeping a running minimum saves space, and on a GPU it can also save time because there’s less data to move. That’s the part I think carries over to other problems.

I built the explainer around the part I found least intuitive. Both paths do the same distance calculations. On one side, you watch the whole table fill up before `argmin` reads it back. On the other, you see each point’s best distance and centroid ID update as the scores come in.

[![Preview of the interactive comparison: a full distance table versus a running nearest centroid](assets/flashassign-preview.svg)](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)

## Where the timings diverged

The number that stood out to me was the baseline. I used the authors’ published Torch fallback and got **67.38 ms**, compared with **122.5 ms** in the paper. Even if I plug in the paper’s **5.8 ms** FlashAssign time, my baseline only gives **11.6×**. I got **9.01×** with the authors’ hardware-derived settings on CUDA 12.8 and **10.89×** after sweeping 54 configurations. FlashAssign itself reached **6.19 ms** in that sweep.

Since I didn’t have the original Figure 4 script, I thought through a few implementation details that could explain the roughly **55 ms** baseline gap.

- My score table is **16 GiB** in FP16. A full-size FP32 intermediate would be **32 GiB**, and even an extra copy at FP16 would move another table’s worth of data.
- The same distance calculation can take a different amount of time depending on which matmul and `argmin` kernels run.
- I timed warmed-up calls with point norms already computed. If the paper’s timing included setup, that could account for some of the gap.

[Full timing breakdown](REPORT.md#5-where-the-headline-discrepancy-comes-from) · [Benchmark setup and limitations](REPORT.md#8-method-deviations-and-limitations)

I built and debugged this benchmark with Hugging Face ML Intern for the Reproduce with ML Intern hackathon. [Experiment traces](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace) · [Run log](modal_run.log)

## Run the benchmark

With [Modal](https://modal.com/) configured, start with a smoke test on an H200.

```sh
python -m pip install modal
modal token new
modal run modal_app.py --smoke
```

See the [full run instructions](REPORT.md#9-reproduce), [environment](ENVIRONMENT.md), and [log coverage](LOGS.md). The repo includes the primary CUDA 12.8 results and the [initial CUDA 13.2 run](results_cu132.json) and its [replicate](results_cu132_replicate.json).
