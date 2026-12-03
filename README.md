# CorpusMR: Training-Free Moment Search over Growing Video Collections with Temporal Clarification Questions

> NAACL 2027 System Demonstrations (submission). Live demo: <https://54-88-172-31.sslip.io> · [Screencast (2:29, narrated)](docs/screencast/corpusmr_demo.mp4)
>
> Sai Ganesh Akula¹\*, Gyanendra Shrestha¹\*, Karthik Vemireddy¹\*, Liting Zhang²†
> ¹Florida State University · ²University of West Florida · \* equal contribution · † corresponding author

CorpusMR turns your own unannotated videos (lectures, interviews, field footage) into a collection you can search by
describing a moment. It needs no training and no temporal annotations, and a new video is searchable as soon as it
is ingested.

A description that pins down a moment inside one video is often ambiguous across a whole collection. When its two best
videos score too close to call (or whenever you click *Narrow it down*), CorpusMR asks one question: **"What happened
just before this moment (or just after)?"** The answer is matched against the events *next to* each candidate on its
video's timeline. On 1,000 ActivityNet Captions videos, one answer raises Recall@1 (IoU≥0.5) from 7.9% to 14.2%.

![The hosted demo](docs/screenshots/3_card_answer.png)

## 1. Run it on your own videos (Docker, no AWS)

```bash
cp .env.docker.example .env          # put your Gemini API key in .env
docker compose up --build            # Qdrant + API + web UI; open http://localhost
```
Upload videos in the *Upload* tab. Each video is cut into events at scene changes, every event is captioned (with its
speech) by Gemini 3.5 Flash-Lite, and the captions are embedded and indexed in Qdrant. Indexing costs about $0.15 per
hour of video; searching about $0.001 per search. No GPU is needed.

## 2. Host the paper's demo (1,000 ActivityNet videos)

See [`docs/HOSTING_DEMO.md`](docs/HOSTING_DEMO.md): one command, `bash scripts/setup_demo.sh`, on any Linux machine
with Docker. The index lives on Qdrant Cloud; the API and web UI run on the host.

Our own live demo is in [`deploy/demo/`](deploy/demo): a small always-on CPU server (page, HTTPS, videos) that starts a
T4 GPU server when a search arrives, answers on its CPU meanwhile, and lets the GPU power itself off when idle
([`deploy/demo/gpu`](deploy/demo/gpu/README.md)). Visitors' uploads are limited in number, size and length, and private
to their browser (`VCMR_DEMO_UPLOADS`).

## 3. Reproduce the paper

Every number in the paper is generated from the result files in [`results/naacl/`](results/naacl) by
`python scripts/make_paper_tables.py` (writes LaTeX tables/macros to `paper/naacl2027/`). To rerun the experiments:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
source scripts/naacl_env.sh          # the exact settings (models, thresholds, Gemini spend cap, local Qdrant folder)
```

| Step | Command |
|---|---|
| ActivityNet Captions annotations + the 96 query videos | `python scripts/download_anetcaps.py` (YouTube; some videos are no longer available) |
| 904 distractor videos (fixed seed) | `python scripts/download_anet_mirror.py --n 904` |
| Caption + index (Gemini Batch API) | `python scripts/batch_ingest.py caption-batch <video dir>` then `index-text <video dir>` |
| Deployed system, 1,000 videos (Table 2, dev τ, analysis) | `bash scripts/run_1k_queue.sh` |
| Other answers, detail question (Table 3) | `bash scripts/run_1k_more.sh` |
| Fixed-pool control (Appendix) | `bash scripts/run_fixed_pool.sh` |
| Charades-STA (download, answers, index, 1,629 queries) | `python scripts/download_charades_sta.py`, `bash scripts/run_charades_queue.sh`, `bash scripts/run_charades_more.sh` |
| Idealized test (human-written index, BM25, 16k queries) | `python scripts/pilot_human_index.py` |
| Ask policy, latency, scaling | `scripts/ask_policy.py`, `scripts/eval_context.py` (latency run), `scripts/scale_latency.py` |
| Tables and macros | `python scripts/make_paper_tables.py` |

Splits and query IDs: `results/naacl/context_split.json`, `charades_split.json`, `query_ids.json`,
`distractor_videos.json`. Metrics (with unit tests): `vcmr/eval_metrics.py`; Recall@k counts results in the order the
system ranked them and never filters by the correct video. Gemini stages are not deterministic, so reruns differ by
about 2 points; the paper reports one run per configuration. Total Gemini spend for all experiments: about $27.

A user-study kit (search with and without the follow-up question; protocol, consent text, logging and analysis) is in
[`study/`](study/PROTOCOL.md).

## Repository layout

```
vcmr/            the system: ingestion, retrieval cascade, follow-up matching, API (FastAPI), metrics
frontend/        web UI (React + Vite)
scripts/         evaluation, indexing, table generation, demo setup
results/naacl/   result files behind every number in the paper
docs/            hosting guide, screenshots, screencast script
study/           user-study kit
tests/           unit tests (pytest)
```

## License

MIT (see `LICENSE`). ActivityNet Captions and Charades-STA are used under their research licenses; this repository
contains annotation IDs and results, not videos.
