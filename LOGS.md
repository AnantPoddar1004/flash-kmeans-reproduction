# Log coverage

## Available artifacts

| Run or failure class | Surviving evidence |
|---|---|
| Primary CUDA 12.8 full run | [`modal_run.log`](modal_run.log) — complete saved console output, including per-shape FAISS and cuVS failures |
| Initial CUDA 13.2 full run | [`results_cu132.json`](results_cu132.json) — structured results; no separate full terminal log survives |
| Independent CUDA 13.2 replicate | [`results_cu132_replicate.json`](results_cu132_replicate.json) — structured results; no separate full terminal log survives |
| Earlier build/smoke failures | [`failed_runs.md`](failed_runs.md) — recovered excerpts and fixes from the raw agent session |
| Complete agent debugging history | [Raw original session](https://huggingface.co/datasets/AnantPoddar1004/flash-kmeans-fig4-agent-trace/blob/main/sessions/01-flash-kmeans-original.raw.jsonl) |

## Scope and honesty

`failed_runs.md` is a **recovered supplement**, not a claim that every historical Modal terminal
scrollback was preserved. The primary run log is complete; earlier CUDA 13.2 runs retain structured
JSON but not separate full terminal logs. FAISS and cuVS failures in the decisive run are also
embedded as structured `faiss_error` and `cuvs_error` fields in `results.json`.

Current files have been scrubbed of personal local paths. Public repository owner names and public
run links remain intentionally.
