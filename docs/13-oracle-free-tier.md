# 13 · Hosting publicly on Oracle Cloud Always Free

This chapter puts the whole stack (web UI + RAG app + Ollama) on a free Oracle
Cloud ARM server and makes it public, using your existing Docker setup.

```
 browser ──HTTPS──► Caddy :443 ──► FastAPI app :8000 ──► Ollama :11434
                    (public)       (private network)     (private network: NEVER public)
```

| File | Job |
|---|---|
| [deploy/oracle/package.ps1](../deploy/oracle/package.ps1) | Windows: packs the code + PDFs into `dist/duk-tutor-deploy.tar.gz` (~36 MB) |
| [deploy/oracle/setup.sh](../deploy/oracle/setup.sh) | Server: swap → Docker → firewall → build → model → index → start (safe to re-run) |
| [deploy/oracle/compose.yml](../deploy/oracle/compose.yml) | The 3 services; only Caddy publishes ports |
| [deploy/oracle/Caddyfile](../deploy/oracle/Caddyfile) | Reverse proxy + automatic HTTPS; streams tokens unbuffered |
| [deploy/oracle/.env.example](../deploy/oracle/.env.example) | Domain, model, top_k, rate limit |

### Set your expectations first

The free tier is **2 ARM cores and 12 GB of RAM** (halved from 4 cores / 24 GB
on 15 June 2026). 12 GB is plenty: the app needs about 1.5 GB and Llama 3.2 3B about 3 GB.
**2 cores is the bottleneck.** The LLM must read the ~2,500-token prompt (pre-fill)
before it writes the first word, so expect a long first-token wait, similar to or
slower than your laptop. Measure it (step 8). If it is too slow, switch to
`llama3.2:1b` or `DUK_TOP_K=4`.

---

## Step 1 · Create the Oracle account (in your browser)

1. Go to **oracle.com/cloud/free** and sign up. A card is needed for identity
   verification; Always Free resources are not charged.
2. **Choose your home region carefully: it can't be changed later**, and Always
   Free ARM servers only run there. From India, pick **India West (Mumbai)** or
   **India South (Hyderabad)**.

## Step 2 · Make an SSH key (PowerShell on your laptop)

SSH logs you into the server with a key pair instead of a password. The
**private** key stays on your laptop; the **public** key goes to Oracle.

```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\oracle_duk     # press Enter twice (no passphrase) or set one
Get-Content $HOME\.ssh\oracle_duk.pub              # copy this line for step 3
```

## Step 3 · Create the server (Oracle console)

**Compute → Instances → Create instance**

| Setting | Value |
|---|---|
| Image | **Canonical Ubuntu 24.04** (it picks the aarch64 build once you choose an ARM shape) |
| Shape | **Ampere → VM.Standard.A1.Flex**, **2 OCPU, 12 GB** memory |
| Networking | Create a new VCN with a **public subnet**; **assign a public IPv4 address** |
| SSH keys | **Paste public key** → the line from step 2 |
| Boot volume | default (~47 GB) is fine; up to 200 GB in total is free |

Click **Create** and copy the **public IP address** from the instance page.

> **"Out of capacity for shape VM.Standard.A1.Flex"** is common. Try another
> availability domain or try again at a different time of day.

**Open ports 80 and 443** (a cloud-level firewall, separate from the server's own):
Instance page → the **subnet** link → **Security Lists** → *Default Security List* →
**Add Ingress Rules**, twice:

| Source CIDR | IP protocol | Destination port |
|---|---|---|
| `0.0.0.0/0` | TCP | `80` |
| `0.0.0.0/0` | TCP | `443` |

Never add 11434 (Ollama) or 8000 (the app) here.

## Step 4 · Package and upload (PowerShell on your laptop)

```powershell
cd C:\Users\khais\Desktop\DUK_chatbot
.\deploy\oracle\package.ps1
scp -i $HOME\.ssh\oracle_duk dist\duk-tutor-deploy.tar.gz ubuntu@<PUBLIC_IP>:~/
```

## Step 5 · Run the setup (on the server)

```powershell
ssh -i $HOME\.ssh\oracle_duk ubuntu@<PUBLIC_IP>
```

Then, on the server:

```bash
tmux new -s setup             # keeps running if your SSH connection drops (reattach: tmux attach -t setup)
mkdir -p ~/duk && tar -xzf ~/duk-tutor-deploy.tar.gz -C ~/duk
cd ~/duk && bash deploy/oracle/setup.sh
```

The first run takes about 30-45 minutes: Docker install, image build (~15 min on
2 ARM cores), 2 GB model download, and index build from the 36 PDFs. It ends by printing the URL.

What the script does, and why:

| Step | Why |
|---|---|
| 4 GB swap file | Extra memory on disk, so a peak during the image build doesn't kill it |
| Docker via `get.docker.com` | Docker's official installer; installs Compose and BuildKit (our Dockerfile needs BuildKit for `--mount=type=cache`) |
| `iptables` rules for 80/443 | Oracle's Ubuntu images reject all traffic except SSH, even after step 3 |
| `chown 1000:1000 data` | The container runs as UID 1000 (never as root) and must be able to write the index and logs |
| Index built on the server | It always matches the server's ChromaDB version |
| Warm-up call | Loads the model once; `OLLAMA_KEEP_ALIVE=-1` keeps it loaded |

## Step 6 · Test it

Open `http://<PUBLIC_IP>/`. Smoke test:

- [ ] `http://<PUBLIC_IP>/api/health` shows `"llm_available": true`
- [ ] "Give me the syllabus of Web Engineering": all 4 modules, with `[S#]` citations
- [ ] "Which course is it for?": the follow-up is understood
- [ ] "Contributing to Stockfish": off-topic warning, no invented syllabus
- [ ] Send 7 questions within a minute: the 7th gets "Too many questions…" (rate limit 6/min)

## Step 7 · A free domain with HTTPS

Browsers mark plain `http://` as "Not secure". Caddy can obtain a free
Let's Encrypt certificate, but only for a **domain name**, not an IP address.

1. Sign in at **duckdns.org**, create a subdomain (e.g. `duk-tutor`) and set its IP to your server's public IP.
2. On the server: `nano ~/duk/deploy/oracle/.env` → `DOMAIN=duk-tutor.duckdns.org`
3. Recreate Caddy:
   ```bash
   cd ~/duk && sudo docker compose -f deploy/oracle/compose.yml --env-file deploy/oracle/.env up -d
   ```
4. Open `https://duk-tutor.duckdns.org`. The first visit may take ~30 s while the certificate is issued.

## Step 8 · Measure it (fills in the dashboard's NOT RUN gates)

On the server (takes 30-60 min on 2 cores, so run it in the background):

```bash
cd ~/duk
nohup sudo docker compose -f deploy/oracle/compose.yml --env-file deploy/oracle/.env \
  exec -T app python -m evals.evaluate --completeness --generate > eval.log 2>&1 &
tail -f eval.log            # Ctrl+C stops watching, not the eval
```

Then on your laptop, copy the results back and redraw the dashboard:

```powershell
scp -i $HOME\.ssh\oracle_duk "ubuntu@<PUBLIC_IP>:~/duk/evals/reports/*" .\evals\reports\
mkdir server_logs -Force
scp -i $HOME\.ssh\oracle_duk "ubuntu@<PUBLIC_IP>:~/duk/data/chat_logs/*" .\server_logs\
python -m evals.dashboard --chat-logs server_logs
```

The serving gates (first-token time, error rate) now reflect the real server, not your laptop.

---

## Day-to-day commands (on the server, in `~/duk`)

```bash
alias dc='sudo docker compose -f deploy/oracle/compose.yml --env-file deploy/oracle/.env'

dc ps                     # what is running
dc logs -f app            # live app logs (also: ollama, caddy)
dc restart app            # restart after changing .env
dc down                   # stop everything (data and the model are kept)
dc up -d                  # start again
free -h; docker stats     # memory per container
```

**Deploying a code change:** run `package.ps1` → `scp` → on the server
`tar -xzf ~/duk-tutor-deploy.tar.gz -C ~/duk && cd ~/duk && dc up -d --build`.
The package never contains the index or `deploy/oracle/.env`, so neither is overwritten.
If you changed chunking or the embedder, re-index: `sudo rm data/bm25_index.pkl && bash deploy/oracle/setup.sh`.

## Keeping it free and online

- Stay inside Always Free: one A1 instance at **2 OCPU / 12 GB**. Don't add paid resources.
- Oracle may reclaim Always Free instances it considers **idle** (very low CPU,
  network and memory use over 7 days). Keeping the model loaded in RAM
  (`OLLAMA_KEEP_ALIVE=-1`) keeps memory use up, but this isn't guaranteed.
  Upgrading the account to *Pay As You Go* removes reclamation; Always Free
  resources stay free, but set a budget alert first.
- `restart: unless-stopped` brings every container back after a reboot.
- **Privacy:** `data/chat_logs/` stores every visitor's question on the server.
  Say so on the page, or delete old logs regularly.

## Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| Browser can't connect at all | Security List rule missing (step 3), or `iptables` (re-run `setup.sh`) |
| `502 Bad Gateway` | The app is still loading its models (wait 1-2 min) → `dc logs app` |
| "Too many questions…" | Rate limit working; raise `DUK_RATE_LIMIT_PER_MINUTE` in `.env`, then `dc up -d` |
| Answers very slow | 2 cores. `DUK_LLM_MODEL=llama3.2:1b` (then `dc exec ollama ollama pull llama3.2:1b`) or `DUK_TOP_K=4`; re-run the evals |
| Build killed / exit 137 | Out of memory: check `swapon --show`, then re-run `setup.sh` |
| HTTPS fails | DuckDNS IP not set to the server, or port 80 closed (Let's Encrypt checks over port 80) |
| `Out of capacity` creating the VM | Try another availability domain or a different time |
