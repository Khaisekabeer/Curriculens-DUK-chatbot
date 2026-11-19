# 08 · Docker — package once, run anywhere

Files: [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml),
[docker-compose.gpu.yml](../docker-compose.gpu.yml), [.dockerignore](../.dockerignore)

## 1. The problem Docker solves

"It works on my machine": your laptop has Python 3.13, a specific torch and
chromadb, Ollama on port 11434, files in `C:\Users\…`. A server or a teammate has
none of that. A **container** bundles the app *with* its exact environment.

| Term | Meaning | Analogy |
|---|---|---|
| **Image** | read-only template: OS files + Python + packages + code | a class / a recipe |
| **Container** | a running instance of an image | an object / the cooked dish |
| **Layer** | each Dockerfile instruction creates a cached filesystem layer | git commits |
| **Volume** | storage that lives outside the container and survives restarts | an external hard drive |
| **Registry** | where images are shared (Docker Hub, GHCR) | GitHub for images |
| **Compose** | runs several containers together from one YAML file | an orchestra score |

Containers are not virtual machines: they share the host's kernel, so they start in
seconds and use little overhead. On Windows, Docker Desktop runs them inside a
lightweight Linux VM (WSL2).

## 2. Our architecture

```
┌──────────────────────── docker compose ────────────────────────┐
│                                                                │
│  app  (duk-tutor image)            ollama (ollama/ollama)      │
│  FastAPI :8000 ─── http://ollama:11434 ──► LLM server :11434   │
│     │                                         │                │
│  ./data  (bind mount: PDFs, indexes, logs)    ollama_models    │
│  ./models (bind mount, read-only)             (named volume)   │
└────────────────────────────────────────────────────────────────┘
        ▲ localhost:8000 (browser)
```

- **One process per container.** The LLM server and our API are separate services, so
  they can be updated, restarted and scaled independently.
- Compose creates a private network where **service names are DNS names**: the app
  reaches Ollama at `http://ollama:11434` (set via `DUK_OLLAMA_HOST`).
- **Data is not in the image.** `./data` is mounted, so rebuilding the image never
  loses your indexes, and the image stays small.

## 3. The Dockerfile, line by line

### Multi-stage build
```dockerfile
FROM python:3.12-slim AS builder     # stage 1: has pip, downloads stuff
...
FROM python:3.12-slim AS runtime     # stage 2: clean; copy only the results
COPY --from=builder /opt/venv /opt/venv
```
Build tools, caches and temporary files stay in stage 1 and are thrown away, so the
final image is smaller and has less attack surface.

### CPU-only PyTorch
```dockerfile
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0"
```
The default PyPI torch bundles CUDA (~2.5 GB). Our container only runs two small
encoders (the LLM runs in Ollama), so the CPU build (~200 MB) is enough.

### Layer caching: order matters
```dockerfile
COPY requirements.txt .
RUN pip install -r requirements.txt     # cached until requirements.txt changes
...
COPY duk_tutor ./duk_tutor              # code changes only invalidate from here down
```
Docker reuses a layer if its instruction *and inputs* haven't changed. Put
slow-changing things (dependencies) **before** fast-changing things (code), so
editing a `.py` file rebuilds in seconds, not minutes.

`RUN --mount=type=cache,target=/root/.cache/pip` (BuildKit) keeps pip's download
cache *between* builds without storing it in the image.

### Baking in the models
```dockerfile
RUN python -c "SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('...')"
ENV HF_HOME=/opt/hf  HF_HUB_OFFLINE=1
```
The models are downloaded at *build* time. At *run* time the container needs no
internet and starts fast. `HF_HUB_OFFLINE=1` guarantees it never tries to download.
(A fine-tuned embedder in `./models` is mounted and loaded from disk, which also works offline.)

### Security and robustness
```dockerfile
RUN useradd --uid 1000 app
USER app                                  # never run as root
HEALTHCHECK CMD python -c "...urlopen('http://localhost:8000/api/health')..."
ENV PYTHONUNBUFFERED=1                    # logs appear immediately in `docker logs`
```
- **Non-root:** if someone exploited the app, they'd be an unprivileged user.
- **HEALTHCHECK:** Docker marks the container `healthy`/`unhealthy`;
  orchestrators restart unhealthy ones. `start-period=120s` gives the models time to load.

### .dockerignore
Like `.gitignore`, but for the **build context** (what's sent to Docker when building).
Excluding `data/` (hundreds of MB), `models/`, `legacy/` and `.git` makes builds
faster and stops secrets (`.env`) leaking into images.

## 4. docker-compose.yml explained

```yaml
ollama:
  image: ollama/ollama:0.40.6          # pin versions: "latest" changes under you
  volumes: [ollama_models:/root/.ollama]   # downloaded LLMs survive restarts
  healthcheck: { test: ["CMD", "ollama", "list"] }

ollama-init:                           # one-shot job
  entrypoint: ["ollama", "pull", "${DUK_LLM_MODEL:-llama3.2:latest}"]
  depends_on: { ollama: { condition: service_healthy } }
  restart: "no"

app:
  build: .
  depends_on:
    ollama:      { condition: service_healthy }
    ollama-init: { condition: service_completed_successfully }
```

- `depends_on` with **conditions** gives correct start-up ordering: the app starts only
  after Ollama is healthy *and* the model has been pulled.
- `${VAR:-default}` reads from your shell or `.env` with a fallback.
- `restart: unless-stopped` brings services back after a crash or reboot.

## 5. Commands you will use

```bash
docker compose build                                   # build the app image
docker compose up -d ollama ollama-init                # start LLM server, pull model
docker compose run --rm app python -m duk_tutor.ingest # one-off job in an app container
docker compose up -d app                               # start the API → http://localhost:8000
docker compose ps                                      # status + health
docker compose logs -f app                             # follow logs
docker compose exec app python -m evals.evaluate       # run inside the running container
docker compose down                                    # stop (volumes are kept)
docker compose down -v                                 # stop AND delete volumes (re-downloads the LLM!)
docker image ls duk-tutor                              # check image size
```

## 6. GPU

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```
The overlay file adds `deploy.resources.reservations.devices: [{driver: nvidia, capabilities: [gpu]}]`
to Ollama. On Windows this needs a recent NVIDIA driver; Docker Desktop's WSL2
backend passes the GPU through. Verify with `docker compose exec ollama nvidia-smi`.
Compose **merges** multiple `-f` files: later files override or extend earlier ones.

## 7. Running on a low-RAM laptop

This laptop has 7.4 GB RAM. Docker Desktop's VM takes a fixed share of it, and running
Ollama *inside* Docker as well as on the host would load the model twice. Better:
keep using the Ollama you already run on Windows and containerise only the app:

```bash
# PowerShell
$env:DUK_OLLAMA_HOST="http://host.docker.internal:11434"
docker compose up -d --no-deps app
```
`host.docker.internal` is a special DNS name that points from a container back to
the host machine. `--no-deps` skips starting the `ollama` services.

You can also cap the VM's memory in `%UserProfile%\.wslconfig`:
```ini
[wsl2]
memory=4GB
```

### "cudaMalloc failed: out of memory" with an empty GPU
This happened while building this project: `nvidia-smi` showed 160 MB of 4 GB used, but
Ollama could not allocate 1.8 GB. On Windows, GPU allocations also need **system
commit memory** (RAM + page file). Open apps had reserved 24 GB of commit on a
7.4 GB machine (an IDE with 53 processes ≈ 7.5 GB, a type-checker language server ≈ 4.3 GB,
a browser ≈ 3 GB), so every new allocation failed, including "The paging file is too
small" in Python. Check it with:
```powershell
$os = Get-CimInstance Win32_OperatingSystem
"Commit used/limit GB: {0:N1} / {1:N1}" -f (($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)/1MB), ($os.TotalVirtualMemorySize/1MB)
```
Fix: close heavy apps before running the LLM, ingestion or Docker, and run one
model-loading job at a time.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Index not found at data/bm25_index.pkl` | run ingestion: `docker compose run --rm app python -m duk_tutor.ingest` |
| app `unhealthy`, logs say Ollama unreachable | wrong `DUK_OLLAMA_HOST`; inside compose it must be `http://ollama:11434` |
| `PermissionError` writing `data/` on Linux hosts | container user is uid 1000: `sudo chown -R 1000 data` |
| build very slow every time | you edited something above the `pip install` layer, or `.dockerignore` is missing |
| `failed to connect to the docker API` | Docker Desktop isn't running; start it |

## 9. Next steps toward production
- Push the image to a registry: `docker tag duk-tutor ghcr.io/<you>/duk-tutor:2.0 && docker push …`
- CI (GitHub Actions): run `pytest` and `docker build` on every push
- Put nginx/Caddy in front for HTTPS; add authentication and rate limiting
- Deploy on a VM with a GPU, or Kubernetes, using the same image
