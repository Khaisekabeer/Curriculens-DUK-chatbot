#!/usr/bin/env bash
# ======================================================================
# Set up the DUK AI Tutor on an Oracle Cloud Always Free Ampere A1 VM
# (Ubuntu 22.04 / 24.04, ARM64). Safe to run again: every step checks
# whether it has already been done.
#
#   cd ~/duk && bash deploy/oracle/setup.sh
#
# Steps: swap → Docker → firewall → settings → build + model → index → start
# ======================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEPLOY="$ROOT/deploy/oracle"
compose() { sudo docker compose -f "$DEPLOY/compose.yml" --env-file "$DEPLOY/.env" "$@"; }
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

step "1/8 Checking the machine"
echo "CPU architecture: $(uname -m) (expected aarch64)   cores: $(nproc)"
free -h | head -2

step "2/8 Swap file (a safety net so the image build can't run out of memory)"
if ! swapon --show | grep -q '/swapfile'; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo "4 GB swap enabled"
else
  echo "swap already on"
fi

step "3/8 Docker Engine + Compose plugin"
if ! command -v docker >/dev/null || ! sudo docker compose version >/dev/null 2>&1; then
  # Docker's official install script (works on ARM64 Ubuntu; installs buildx + compose)
  curl -fsSL https://get.docker.com | sudo sh
  sudo systemctl enable --now docker
fi
sudo docker compose version

step "4/8 VM firewall: allow web traffic on ports 80 and 443"
# Oracle's Ubuntu images ship iptables rules that REJECT everything except SSH.
# (You ALSO need ingress rules in the VCN Security List: see the guide, step 3.)
for port in 80 443; do
  rule=(-p tcp -m state --state NEW --dport "$port" -j ACCEPT)
  sudo iptables -C INPUT "${rule[@]}" 2>/dev/null || sudo iptables -I INPUT 1 "${rule[@]}"
done
if command -v netfilter-persistent >/dev/null; then
  sudo netfilter-persistent save >/dev/null
fi
echo "ports 80/443 open in iptables"

step "5/8 Settings"
[ -f "$DEPLOY/.env" ] || cp "$DEPLOY/.env.example" "$DEPLOY/.env"
set -a; . "$DEPLOY/.env"; set +a
echo "DOMAIN=$DOMAIN  model=$DUK_LLM_MODEL  top_k=$DUK_TOP_K  rate limit=$DUK_RATE_LIMIT_PER_MINUTE/min"
mkdir -p "$ROOT/data" "$ROOT/evals/reports"
sudo chown -R 1000:1000 "$ROOT/data" "$ROOT/evals/reports"     # the app container runs as UID 1000

step "6/8 Build the app image (first time: 10-20 min on 2 ARM cores)"
compose build app

step "7/8 Start Ollama and download the LLM ($DUK_LLM_MODEL)"
compose up -d --wait ollama
compose exec -T ollama ollama pull "$DUK_LLM_MODEL"

if [ ! -f "$ROOT/data/bm25_index.pkl" ]; then
  resume=""
  [ -f "$ROOT/data/vectordb/chroma.sqlite3" ] && resume="--resume"     # continue a crashed run
  step "Building the search index from data/pdfs (5-15 min) $resume"
  compose run --rm app python -m duk_tutor.ingest $resume
fi

step "8/8 Start the app and the HTTPS proxy"
compose up -d --wait app caddy

echo "Warming up the LLM (loads it into RAM; the first time takes a minute)..."
compose exec -T app python -c \
  "from duk_tutor.llm import LLM; print('LLM says:', LLM().chat([{'role': 'user', 'content': 'Reply with just: OK'}])[:40])" \
  || echo "Warm-up failed. Look at: sudo docker compose -f deploy/oracle/compose.yml logs ollama"

compose ps
if [ "$DOMAIN" = ":80" ]; then
  echo -e "\n\033[1;32mDone. Open http://<your VM's public IP>/ in a browser (the IP is on the instance page in the Oracle console).\033[0m"
else
  echo -e "\n\033[1;32mDone. Open https://$DOMAIN/ (the first HTTPS visit may take ~30 s while the certificate is issued).\033[0m"
fi
