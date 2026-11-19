# 12 · Deploying to Hugging Face Spaces (and knowing when you're ready)

Two questions come before any deployment:

1. **Is it good enough?** You answer this with measurements checked against
   gates (thresholds) you set *before* looking at the results.
2. **Can the target platform run it?** You answer this by comparing what the
   app needs (RAM, CPU/GPU, processes, ports, files) with what the platform provides.

---

## 1 · Is it ready? The deploy-readiness dashboard

```bash
python -m evals.evaluate                                # retrieval (fast)
python -m evals.evaluate --completeness                 # what facts reach the LLM
python -m evals.evaluate --completeness --generate      # answer quality (needs the LLM)
python -m evals.dashboard                               # → evals/figures/deploy_readiness.png
```

`evals/dashboard.py` reads every report in `evals/reports/` and every chat in
`data/chat_logs/`, then checks the latest value of each metric against the
`GATES` list at the top of the file.

### What each gate means

| Group | Gate | Why it matters | Status (12 Nov 2026) |
|---|---|---|---|
| Retrieval | **MRR ≥ 0.90** | Mean of 1/rank of the first correct chunk. 1.0 means the right course is always first. | ✅ 0.97 |
| Retrieval | **Hit@5 ≥ 95 %** | The right course is somewhere in the top 5, so the LLM can see it. | ✅ 100 % |
| Retrieval | **Context fact recall ≥ 95 %** | Hit@k can be 1.0 while module 4 is missing. This gate checks that the specific facts arrive. | ✅ 100 % |
| Retrieval | **Latency p95 ≤ 3 s** | 95 % of searches finish within this time. | ✅ 1.5 s |
| Answer | **Faithfulness ≥ 4/5** | An LLM judge checks whether the answer's syllabus facts are supported by the sources (no hallucination). | ⬜ not run |
| Answer | **Relevance ≥ 4/5** | Does the answer address the question? | ⬜ not run |
| Answer | **Citation rate ≥ 90 %** | Answers carry `[S#]` citations, so users can check them. | ⬜ not run |
| Answer | **Answer fact recall ≥ 90 %** | The required facts appear in the final answer, not only in the sources. | ⬜ not run |
| Serving | **First token p50 ≤ 10 s** | People leave a chat that shows nothing for half a minute. | ❌ 25.3 s |
| Serving | **LLM error rate ≤ 2 %** | Share of chats that ended in "could not reach the language model". | ❌ 32 % |

### How to read this honestly

- **The retrieval half is production quality.** The ablation chart shows each
  stage adding value: BM25 alone gets MRR 0.83, dense 0.91, RRF fusion 0.93, and
  the cross-encoder reranker 0.97.
- **Answer quality has never been measured.** No report contains a
  `generation` section. Ollama could not load the model in the memory that was
  free (about 0.7 GB of 7.4 GB). This is the biggest gap. *A RAG system is only
  as good as its answers*, and good retrieval does not prove good answers.
- **The two serving failures come from the laptop, not the code.** All 8 errors
  are out-of-memory errors (`cudaMalloc failed`, `unable to allocate CPU
  buffer`). The 25 s first-token time was measured on a GTX 1650 with the system
  swapping. Measure both again on the deployed hardware; they will be different
  there, better or worse.
- **The regression line dips from 1.00 to 0.97.** Those runs came after the
  golden labels were corrected and section expansion was added. A small dip
  after a deliberate change is normal. An unexplained drop is a reason to stop
  the release.

### Getting the "not run" gates measured

Pick one:

1. **Free RAM locally.** Close the IDE agent, Brave, and pyrefly, then run
   `python -m evals.evaluate --completeness --generate --limit 11`. The 11
   completeness questions have `must_include` facts, so you also get answer fact recall.
2. **Google Colab (free T4 GPU).** Install Ollama there, upload `data/` and run
   the same command. This is also faster.
3. **On the deployed Space.** Point `DUK_OLLAMA_HOST` (or the API backend) at
   it. This measures the real production stack.

Then run `python -m evals.dashboard` again. The gates fill in automatically.

---

## 2 · Can Hugging Face run it?

### What Hugging Face provides (checked 12 Nov 2026)

| | |
|---|---|
| Free hardware (CPU Basic) | 2 vCPU, 16 GB RAM, 50 GB **non-persistent** disk |
| **Docker / Gradio Spaces** | **need a paid plan (PRO) to create**, even on the free hardware |
| Free for everyone | Static (HTML-only) Spaces, plus up to 2 Gradio Spaces on **ZeroGPU** |
| Port | 7860 by default; set `app_port` in the Space's README YAML |
| User | the container runs as **UID 1000** (our Dockerfile already uses UID 1000) |
| Sleep | free hardware sleeps when unused (48 h) and restarts on the next visit |
| Outbound network | ports 80, 443 and 8080 only |
| Big files | the Space repo stores files over 10 MB with Xet/LFS (`hf upload` handles it) |

Sources: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview),
[Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker).

### What our app needs

| Need | Size | Problem on HF |
|---|---|---|
| FastAPI + BGE embedder + cross-encoder | ~1.5 GB RAM | fine |
| ChromaDB index + BM25 + chunks | ~155 MB of files | `.dockerignore` excludes `data/`, so the image has **no index** |
| **Ollama server** running Llama 3.2 3B | ~2.5–3.5 GB RAM, a second process | Spaces run **one container**: there is no docker-compose and no separate `ollama` service |
| ~2,500-token prompt (6 sources + rules) | the LLM reads all of it before the first token | on 2 vCPUs this prompt pre-fill alone may take tens of seconds |

### The three ways to deploy

| Option | Cost | Speed | Code changes |
|---|---|---|---|
| **A. Docker Space + Ollama inside the container** | PRO | Slow on 2 vCPU (llama3.2:1b helps) | Small: new Dockerfile + start script |
| **B. Docker Space + hosted LLM API** (Hugging Face Inference Providers or another OpenAI-compatible API) | PRO + per-token cost | Fast (GPU) | Medium: an API backend in `llm.py`, a token kept as a Space **secret** |
| **C. Gradio Space on ZeroGPU** | Free | Fast (GPU for each call) | Large: transformers instead of Ollama, `@spaces.GPU`, Gradio UI instead of our web UI |

A keeps the "runs fully locally, no API keys" story. B gives the best user
experience. C is the only option with no subscription.

---

## 3 · Pre-deployment checklist

### Must do

- [ ] **Measure answer quality** (section 1) and get the four "Answer" gates to pass.
- [ ] **Choose A, B or C** (section 2).
- [ ] **Ship the index.** Either `COPY data/vectordb data/bm25_index.pkl data/chunks.jsonl`
      into the image (remove `data/` from `.dockerignore` for these files), or run
      `python -m duk_tutor.ingest` during `docker build` (the PDFs must be in the build context then).
- [ ] **Pin exact versions.** `pip freeze > requirements.lock` from the environment you
      tested. A ChromaDB index built with one version may not open with another.
- [ ] **Single-container start.** HF has no compose. For option A, a start script runs
      `ollama serve &`, waits for it, then runs `uvicorn`. Set `DUK_OLLAMA_HOST=http://127.0.0.1:11434`
      (127.0.0.1, not `ollama`, and not `localhost`: see the IPv6 lesson in `start.ps1`).
- [ ] **Bake the LLM into the image** (`ollama pull` at build time, `OLLAMA_MODELS` in a
      directory owned by UID 1000). Otherwise every wake-up downloads 2 GB.
- [ ] **Port.** Add `app_port: 8000` to the Space README YAML, or run uvicorn on 7860.
- [ ] **Space README YAML** at the top of the *Space's* README.md (`title`, `sdk: docker`, `app_port`).

### Should do

- [ ] **Lock down CORS.** `cors_origins: ["*"]` → your Space URL only.
- [ ] **Rate limiting / queueing.** `OLLAMA_NUM_PARALLEL=1` means requests queue up, and a
      public URL invites bots. Add a per-IP limit or a concurrency cap.
- [ ] **Chat logs.** The disk is wiped on restart, so logs disappear. Logging strangers'
      questions is also a privacy matter: disable logging, or tell users and push
      anonymised logs to a private HF Dataset.
- [ ] **Content permission.** The syllabus belongs to Digital University Kerala. Upload
      only the index (not the 55 MB of PDFs) and label the bot "unofficial".
- [ ] **Re-measure on the Space.** Latency and error rate on HF hardware are the numbers that count.
- [ ] **Smoke test after every deploy:** `/api/health` → `llm_available: true`, one syllabus
      question, one off-topic question (it should refuse), one follow-up question.

### Interview-ready vocabulary

- **Release gate:** a threshold a metric must clear before you ship.
- **Pre-fill vs decode:** the LLM first reads the whole prompt (pre-fill; this sets
  time-to-first-token), then writes one token at a time (decode; this sets streaming speed).
- **Cold start:** the time from "the Space woke up" to "the first answer"
  (load models, start Ollama, warm up).
- **Ephemeral storage:** disk contents disappear when the container restarts.

---

## 4 · Where to host it *with* Ollama (checked 13 Nov 2026)

What the server needs: **at least 8 GB of RAM in total** (app plus encoders ~1.5 GB, llama3.2 3B ~3 GB, the OS),
and compute power for **pre-fill**. CPUs are slow here, so the first token takes tens of seconds; a GPU takes about 1 s.

| Host | Hardware | Cost | First-token speed | Fits our compose file? |
|---|---|---|---|---|
| Oracle Cloud Always Free (Ampere A1) | 2 ARM cores, 12 GB (halved from 4/24 on 15 Jun 2026) | $0 (card needed for verification, often "out of capacity") | slow | yes (ARM64) |
| Hugging Face Docker Space | 2 vCPU, 16 GB | PRO subscription | slow | no: single container |
| Paid ARM VPS, e.g. Hetzner CAX31 | 8 ARM cores, 16 GB | about €21/month after the June 2026 price rise | medium | yes |
| Google Cloud Run + L4 GPU | 24 GB GPU, scales to zero | pay per second while running (~$0.8–1/h; check Google's price page) | fast (plus a cold start) | no: one container per service |
| Your own laptop + Cloudflare Tunnel | the 7.4 GB laptop | $0 | slow, with out-of-memory errors | yes |

### Making it public safely (on a VPS)

1. **Never publish Ollama's port.** Ollama has no authentication. Remove `"11434:11434"` from
   `docker-compose.yml` on a public server; the app reaches it on the internal Docker network.
2. Put a reverse proxy in front of the app (Caddy obtains HTTPS certificates by itself) and open only ports 80 and 443 in the firewall.
3. Restrict CORS to your domain, add rate limiting, and set `OLLAMA_NUM_PARALLEL=1` so requests queue instead of running out of memory.
4. Use a smaller model (`llama3.2:1b`) or a smaller prompt (`DUK_TOP_K=4`, `DUK_CONTEXT_BUDGET_CHARS=5000`)
   on CPU hosts. After the change, run the evals again so you can see what quality it costs.
