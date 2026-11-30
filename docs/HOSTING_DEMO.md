# Hosting the CorpusMR demo (any machine, no AWS account)

The hosted demo serves the paper's 1,000-video ActivityNet Captions index. Three parts:

| Part | Where | Notes |
|---|---|---|
| Vector index (9,458 events, < 100 MB) | Qdrant Cloud (free tier is enough) | already loaded; ask the authors for the URL + API key |
| API + web UI | any Linux machine with Docker (2+ CPU cores, 8 GB RAM, ~10 GB disk) | `docker-compose.demo.yml` |
| Videos for playback | 61 files (433 MB) on the machine; the other 939 stream from a public mirror | see step 3 |

A GPU is not needed: the embedder (BGE-large) and the reranker (bge-reranker-base) run on CPU; Gemini does the captioning
and boundaries. A search takes about 1.5–2.5 s with the index on Qdrant Cloud (Gemini calls dominate).

## Steps

1. **Get the code**, then run the setup script. It asks for the Gemini key (the host's own) and the Qdrant URL and
   API key (from the authors) the first time, stores them in `.env` (never printed or committed), builds the images,
   reports which videos are missing, starts the demo and prints its address:
   ```bash
   git clone https://github.com/sgakula/CorpusMR.git corpusmr && cd corpusmr
   bash scripts/setup_demo.sh
   ```
2. **Copy the videos it reports** (61 query videos, 433 MB, listed in `data/segments/missing_videos.txt`) into
   `data/videos/`. The authors share them privately as `corpusmr_query_videos.zip`
   (`unzip corpusmr_query_videos.zip -d data/videos/`); the paper does not redistribute videos. The other 939 stream from
   a public mirror. Search works without them; only their playback is missing.
3. **HTTPS / domain (recommended):** put the machine behind a reverse proxy with a certificate (e.g. Caddy or
   Cloudflare Tunnel) and give the URL to the authors for the paper.

Re-running `bash scripts/setup_demo.sh` after a `git pull` rebuilds and restarts the demo with the same `.env`.

`.env` holds only the three secrets. Every other setting (models, the ask threshold, the video mirror, the Gemini
spend cap of $20) has the paper's value in `docker-compose.demo.yml`; to change one, add it to `.env`
(e.g. `VCMR_LLM_BUDGET_USD=5`). Options for the setup script: `VCMR_HTTP_PORT=8080` serves the web UI on another
port; `VCMR_ENV_FILE=/path/to/secrets` uses an existing secrets file instead of asking.

To stop the demo: `docker compose -f docker-compose.demo.yml down`.

## Who sees what

Each browser gets a random ID on its first visit (stored in the browser, sent with every request; there are no
accounts). The paper's 1,000 videos were indexed with no owner and are searchable by everyone. A visitor's uploads are
tagged with their browser ID: only that browser finds them in search, sees them in the Corpus tab and can delete them.
Nobody can delete the shared videos from the web UI. Uploaded video files are served by their random ID, so they are
not discoverable, but the ID is not a password.

## Running costs and limits

- Gemini: about $0.001 per search and $0.15 per hour of uploaded video. `VCMR_LLM_BUDGET_USD` in `.env` stops Gemini
  calls once the demo has spent that much (ledger in `data/segments/llm_spend.jsonl`).
- Qdrant Cloud free clusters are suspended after a week without requests and deleted after four weeks. The API pings
  the cluster every `VCMR_QDRANT_KEEPALIVE_HOURS` (12 h) while it runs, so keep the demo running during the review
  period. The authors keep the master copy of the index and can reload it with
  `python scripts/copy_index_to_qdrant.py --from data/qdrant_naacl_1k --yes`.
- Visitor uploads are stored in the same Qdrant cluster (tagged with the browser ID) and count towards its 1 GB. To
  reset the demo to the paper's 1,000 videos, reload the index as above.

## Checks after deployment

```bash
curl http://<host>/api/health                  # {"status":"ok"}
curl http://<host>/api/corpus/stats            # vcmr_events points_count 9458
```
On the landing page, the first example (marching band) should show the "Help me narrow it down" card; answering
*just after: "a group of people cross a crosswalk"* should play v_00KMCm2oGhk from 0:00 to 0:31.
