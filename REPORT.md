# Flash-KMeans Figure 4 (left): reproduction

> **Main result: the paper's claimed assignment-stage speedup magnitude is falsified.**
> The paper reports **21.2×** at its headline shape; our primary measurement of FlashAssign with
> the paper's proposed out-of-the-box configuration gives **9.01×** on the same H200 GPU and CUDA
> 12.8 stack. Exact assignments and large memory savings do reproduce.

**Paper:** [Flash-KMeans: Fast and Memory-Efficient Exact K-Means, arXiv:2603.09229v2](https://arxiv.org/html/2603.09229v2)

**Interactive companion:** **[Open “FlashAssign: Faster K-Means Without the Giant Distance Table”](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)**

---

## 1. The claim being tested

Figure 4 (left) concerns only the **assignment step** of k-means: given `N` points and `K`
centroids in `d=128` dimensions, assign every point to its nearest centroid.

The paper compares:

1. **Standard assignment:** compute every point–centroid distance, write the full `N×K` distance
   table to GPU memory, then read that table to select the nearest centroid for each point.
2. **FlashAssign:** compute the same distances in tiles, but maintain the nearest centroid found
   so far instead of storing the full table.

Across six shapes, the paper reports **17.5–21.2× speedups** for FlashAssign. Its headline example
is `B=1, N=1M, K=8192`: **122.5 ms → 5.8 ms = 21.2×**.

## 2. Verdict: FALSIFIED on the claimed magnitude

**The reported numbers do not reproduce, and no artificial 10× cutoff is needed to reach that
conclusion.** The task asks whether the paper's claimed result can be reproduced. At the headline
shape, our primary result is **9.01×**, less than half the claimed **21.2×**. Across all six shapes,
we measure **7.73–9.48×**, versus the paper's **17.5–21.2×**.

This is a direct failure to reproduce the claimed magnitude, not a borderline threshold decision.

**Falsification category for the submission:** “The result does not hold under the paper's own setup.” The correctness and memory findings are separate confirmed results, not part of the falsified magnitude claim.
The headline timings are also tightly repeatable: the primary run's min–max spread is approximately
0.2–0.3% for each arm, and an independent earlier replicate gave a headline result within 1%.

The reproduction supports the other tested claims:

- ✅ **Direction:** FlashAssign is much faster than standard assignment.
- ✅ **Exactness:** it matched an independent fp32 argmin reference on **100% of checked
  assignments**, with zero tolerance violations.
- ✅ **Memory:** at the headline shape, peak allocation was **0.30 GB with FlashAssign versus
  64.29 GB with standard assignment**.

### Headline result

`B=1, N=1,048,576, K=8192, d=128, fp16, NVIDIA H200, CUDA 12.8`

| Result | Standard assignment | FlashAssign with the paper's proposed no-search settings | Speedup |
|---|---:|---:|---:|
| **Paper** | 122.5 ms | 5.8 ms | **21.2×** |
| **Our reproduction** | **67.38 ms** | **7.48 ms** | **9.01×** |

“Paper's proposed no-search settings” means the authors' hardware- and shape-derived kernel
configuration (`use_heuristic=True`), rather than an exhaustive configuration search. The technical
term is explained in [Section 4](#4-what-figure-4-says-about-kernel-configuration).

### Primary results for all six Figure 4 shapes

These are the main algorithmic reproduction results: **the authors' standard assignment path versus
FlashAssign using their proposed out-of-the-box configuration path**. All times are mean CUDA-event
latencies over 20 timed repetitions after 10 warmups; lower is better. Speedup is standard latency
divided by FlashAssign latency.

| Shape | Standard assignment (ours) | FlashAssign, proposed no-search settings (ours) | Measured speedup | Paper speedup |
|---|---:|---:|---:|---:|
| B=1 N=1M K=1K | 7.61 ms | 0.94 ms | **8.09×** | 17.5× |
| B=1 N=1M K=4K | 29.44 ms | 3.81 ms | **7.73×** | 19.6× |
| **B=1 N=1M K=8K** | **67.38 ms** | **7.48 ms** | **9.01×** | **21.2×** |
| B=1 N=512K K=8K | 33.58 ms | 3.82 ms | **8.78×** | 20.9× |
| B=32 N=64K K=1K | 16.45 ms | 1.74 ms | **9.48×** | 18.3× |
| B=32 N=64K K=4K | 62.45 ms | 7.52 ms | **8.31×** | 19.5× |

**None of the six measured speedups reaches the paper's claimed range.**

### Exactness and memory checks

| Check | Recorded result |
|---|---|
| FlashAssign with proposed no-search settings versus fp32 reference | **100% exact matches on checked assignments; 0 violations** |
| FlashAssign after supplemental exhaustive retuning versus fp32 reference | **100% exact matches on checked assignments; 0 violations** |
| Standard fp16 baseline | About 99.2–99.3% literal index matches; **100% within the authors' tie-tolerance rule** |
| Headline peak allocation — standard assignment | **64.29 GB** |
| Headline peak allocation — FlashAssign, proposed no-search settings | **0.30 GB** |
| Headline peak allocation — FlashAssign after supplemental retuning | **0.55 GB** |

Correctness was checked on independent fp32 reference assignments for up to 131,072 points per
batch, with as many as 2,097,152 assignments checked for one shape. Therefore, “100% exact” means
**all checked points**, not an exhaustive check of every point in the largest inputs.

---

## 3. How the paper's approach works—and why it can be faster

The central result of this reproduction is about the **assignment algorithm's data movement**, not
about kernel configuration tuning.

### Standard assignment: write a table, then read it back

For each point, the standard path computes its distance to every centroid and stores those scores
in an `N×K` table in High Bandwidth Memory (HBM). A second operation reads the table and applies
`argmin` to each row.

- Distance arithmetic: **O(N·K·d)**
- Intermediate table storage: **O(N·K)**
- Dominant intermediate memory traffic: writing and then reading **Θ(N·K)** scores

At the headline shape, the fp16 table alone is about **17.2 GB**; the measured standard pipeline's
peak allocation, including intermediates, was **64.29 GB**.

### FlashAssign: stream scores and keep only the current winner

FlashAssign processes centroid tiles and computes the same distances on chip. For each point, it
keeps only two running values: the best distance found so far and that centroid's index. Each new
tile updates those values through an **online argmin**. After all tiles have been examined, the
result is the exact same global nearest-centroid assignment.

- Distance arithmetic: **O(N·K·d)** — unchanged
- Full `N×K` table: **never materialized**
- Dominant idealized I/O: **O(N·d + K·d)** for inputs plus `O(N)` assignments, rather than a
  write-and-read round trip for `N·K` intermediate scores
- Working storage with fixed `d`: **O(N+K)** rather than an `O(N·K)` intermediate table

**This is the paper's main algorithmic/systems idea:** preserve Lloyd's assignment mathematics but
restructure execution to avoid the memory wall. Our measurements confirm a substantial speedup and
the memory benefit; they do not confirm the claimed 17.5–21.2× magnitude.

This reproduction covers Figure 4's assignment result only. It does not evaluate the paper's
separate sort-inverse centroid-update optimization or its end-to-end claims against other libraries.

---

## 4. What Figure 4 says about kernel configuration

We rechecked the paper's Figure 4 and accompanying §5.2 text. **They identify the method only as
“FlashAssign”; they do not state whether its bars use the authors' hardware-derived configuration
or an exhaustive autotuning sweep.** The paper also does **not** claim that exhaustive autotuning is
the better configuration method for Figure 4.

The related statements occur elsewhere:

- **§4.3** proposes a cache-aware compile method that derives settings from hardware
  characteristics and problem shape, avoiding exhaustive tuning.
- **Figure 5 / §5.3**, a separate experiment, says those settings match an exhaustively tuned
  oracle within **0.3%** while reducing configuration time by up to **175×**.

Accordingly, this report leads with FlashAssign using the paper's proposed **no-search settings**
and treats exhaustive retuning only as a supplemental sensitivity check. It would be unsupported to
claim either that Figure 4 explicitly used exhaustive tuning or that the paper says exhaustive
tuning is superior for Figure 4.

### Supplemental check: exhaustively retune the same FlashAssign kernel

The authors' repository also ships a 54-setting Triton search (`use_heuristic=False`). This changes
execution parameters such as tile sizes, warp count, and pipeline stages; **it does not change the
assignment algorithm or its answers**. We ran it to test whether retuning on our software stack
explains the discrepancy.

| Shape | Proposed no-search settings | Speedup | After exhaustive retuning | Speedup |
|---|---:|---:|---:|---:|
| B=1 N=1M K=1K | 0.94 ms | 8.09× | 0.84 ms | 9.10× |
| B=1 N=1M K=4K | 3.81 ms | 7.73× | 3.04 ms | 9.67× |
| **B=1 N=1M K=8K** | **7.48 ms** | **9.01×** | **6.19 ms** | **10.89×** |
| B=1 N=512K K=8K | 3.82 ms | 8.78× | 3.09 ms | 10.87× |
| B=32 N=64K K=1K | 1.74 ms | 9.48× | 1.62 ms | 10.12× |
| B=32 N=64K K=4K | 7.52 ms | 8.31× | 6.06 ms | 10.31× |

**The paper's proposed no-search path was the slower one in every primary-run shape.** Exhaustive
retuning helped, but even the fastest supplemental results remain only **9.10–10.89×**, far below
the claimed **17.5–21.2×**. Thus, retuning does not change the falsification verdict.

This also records a separate discrepancy with Figure 5's near-equality claim: on our six Figure 4
shapes and CUDA 12.8 stack, exhaustive retuning beat the proposed no-search configuration by
**6.8–25.1%**, not the reported 0.3%. This observation is secondary to the main algorithmic result.

---

## 5. Where the headline discrepancy comes from

1. **The standard baseline accounts for most of the gap.** The authors' published Torch fallback
   runs in **67.38 ms** in our measurement, approximately **45% faster** than the paper's
   **122.5 ms**, on the same H200 SKU and CUDA 12.8.
2. **FlashAssign is in the paper's vicinity after supplemental retuning.** The fastest measured
   FlashAssign result is **6.19 ms**, within about 7% of the paper's **5.8 ms**; the proposed
   no-search configuration measured **7.48 ms**.
3. **The paper's 21.2× ratio requires both of its numbers simultaneously.** For illustration:
   - paper baseline ÷ our fastest supplemental FlashAssign: `122.5 / 6.19 ≈ 19.8×`;
   - our baseline ÷ paper FlashAssign: `67.38 / 5.8 ≈ 11.6×`;
   - our baseline ÷ our fastest supplemental FlashAssign: `67.38 / 6.19 ≈ 10.89×`.
4. Against our measured baseline, reaching **21.2×** would require FlashAssign at approximately
   **3.2 ms**, about **1.9× faster** than the authors' exhaustive search achieved here.

The primary no-search run measured **9.01× versus 21.2×** in the paper.

The timing breakdown shows where the ratio diverges. The original Figure 4 script is unavailable,
so the baseline implementation details remain uncertain. A full-size FP32 intermediate would
double the bytes moved per pass over that buffer compared with FP16. Even at FP16, an additional
table copy would add GPU memory traffic, and a different matmul or `argmin` kernel could affect
latency. A timing window that includes setup could also produce a higher baseline figure than the
warmed-up CUDA-event measurements here.

---

## 6. Cross-stack robustness

The first two measurements used CUDA 13.2 before the final run pinned the paper's CUDA 12.8 stack.
All three used the proposed no-search configuration path.

| Run | Headline standard | Headline FlashAssign | Headline speedup |
|---|---:|---:|---:|
| CUDA 13.2 — initial | 66.66 ms | 7.78 ms | **8.57×** |
| CUDA 13.2 — independent replicate | 67.16 ms | 7.81 ms | **8.60×** |
| **CUDA 12.8 — paper's stack** | **67.38 ms** | **7.48 ms** | **9.01×** |

The two CUDA 13.2 headline results agree within approximately 1%. Using the paper's CUDA version
changes the result by only about 5% and does not explain the roughly twofold gap to the claim.

---

## 7. Baseline coverage: what actually ran

| Implementation | Outcome | Role |
|---|---|---|
| Authors' Torch materialize-and-argmin fallback | **Measured on all six shapes in all three full runs** | The successful, decisive standard baseline |
| FlashAssign with proposed no-search settings (`use_heuristic=True`) | **Measured on all six shapes in all three full runs** | Primary reproduction arm |
| FlashAssign after exhaustive retuning (`use_heuristic=False`) | **Measured on all six CUDA 12.8 shapes** | Supplemental configuration check, not another baseline |
| FAISS `GpuIndexFlatL2` | Attempted; **no timings** because the installed wheel lacked Hopper `sm_90` kernels | Failed optional library arm; errors preserved |
| RAPIDS cuVS brute force | Attempted; **no timings** because of the nvJitLink 12.9/12.8 import conflict | Failed optional library arm; errors preserved |
| cuML, `fast_pytorch_kmeans`, `fastkmeans` | **Not run** | No measurements are claimed |

Thus, this is a Figure 4 assignment-stage comparison, not a third-party library shootout or an
end-to-end reproduction of the paper's separate FAISS/cuML claims.

## 8. Method, deviations, and limitations

- **Pinned authors' code:** `flash-kmeans` commit
  `b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0`.
- **Primary environment:** NVIDIA H200, `torch 2.7.1+cu128`, `triton 3.3.1`, CUDA 12.8, fp16,
  `d=128`.
  The core timing stack is pinned; five auxiliary packages remain intentionally unpinned because their exact installed versions were not recorded. See [`ENVIRONMENT.md`](ENVIRONMENT.md).
- **Standard baseline:** the assignment portion of the authors' Torch fallback,
  `benchmark_flash_kmeans.py::_euclid_iter_torch`, using a cuBLAS-backed einsum to materialize the
  `(B,N,K)` distance matrix followed by `torch.argmin`.
- **Timing:** identical seeded tensors, 10 warmups and 20 repetitions, CUDA events per repetition,
  and `torch.cuda.synchronize()` between repetitions. Compilation and configuration searches are
  excluded from steady-state timing and recorded separately.
- **Correctness:** independent fp32 reference argmin with the authors' tie-tolerance rule, evaluated
  on the memory-bounded subsets described above.
- **No original Figure 4 script:** the pinned repository does not include a script that directly
  generates Figure 4, so the baseline is reconstructed from the authors' published fallback and
  timing snippet.
- **Shape interpretation:** labels such as `1M`, `512K`, and `64K` are interpreted as powers of two
  because exact integers are not stated for every shape.
- **Cloud environment:** measurements used a Modal H200 under gVisor with driver `620.70.06`, not
  the authors' local machine. Device-side CUDA timing excludes network and model-serving latency.
- **Optional library baselines:** FAISS failed because its installed GPU wheel lacked Hopper
  `sm_90` kernels (CUDA error 209). cuVS failed to import because of an nvJitLink 12.9/12.8 symbol
  mismatch. Neither is part of the decisive authors'-standard-versus-FlashAssign comparison; both
  errors are preserved in the results and log.

## 9. Reproduce

```bash
pip install -U modal
modal token new

# Small sanity run
modal run modal_app.py --smoke

# Full six-shape benchmark, preserving the console log
modal run modal_app.py 2>&1 | tee modal_run.log
```

The full run takes approximately 15–20 minutes and uses your own Modal account and credits.

---

## 10. Artifacts and links

### Code, environment, and measurements

- [Benchmark code — `fig4_repro.py`](fig4_repro.py)
- [Modal H200 wrapper — `modal_app.py`](modal_app.py)
- [Primary environment — `requirements.txt`](requirements.txt)
- [Primary CUDA 12.8 results and structured claim metadata — `results.json`](results.json)
- [Primary console log — `modal_run.log`](modal_run.log)
- [Log coverage and availability — `LOGS.md`](LOGS.md) · [Recovered failed-run excerpts — `failed_runs.md`](failed_runs.md)
- [Initial CUDA 13.2 results](results_cu132.json) · [Independent CUDA 13.2 replicate](results_cu132_replicate.json)

### Companion resources

- **[Open the interactive explainer](https://anantpoddar1004.github.io/flash-kmeans-reproduction/)** — the working direct app URL
- [Explainer source](docs/index.html)
- **[Dataset mirror — latest code, results, log, and report](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-repro)**
- **[Agent traces](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace)** — two ML Intern sessions with raw exports and tool calls, plus a curated summary of the original session
