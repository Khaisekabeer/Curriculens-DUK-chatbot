#!/usr/bin/env bash
# ======================================================================
# Setup script for CurricuLens on AWS EC2 (Ubuntu 22.04 / 24.04 LTS)
# Run from within the project directory:
#   cd ~/curriculens && bash deploy/aws/setup.sh
# ======================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEPLOY="$ROOT/deploy/aws"

compose() { sudo docker compose -f "$DEPLOY/compose.yml" --env-file "$DEPLOY/.env" "$@"; }
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

step "1/8 Checking system specifications"
echo "Architecture: $(uname -m)   vCPUs: $(nproc)"
free -h

step "2/8 Creating 4 GB Swapfile for stability during Docker build"
if ! swapon --show | grep -q '/swapfile'; then
  sudo fallocate -l 4G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=4096
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo "4 GB swap created and enabled."
else
  echo "Swapfile is already active."
fi

step "3/8 Installing Docker Engine & Docker Compose Plugin"
if ! command -v docker >/dev/null || ! sudo docker compose version >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER" || true
fi
sudo docker compose version

step "4/8 Configuring host firewall for HTTP and HTTPS"
for port in 80 443; do
  rule=(-p tcp -m state --state NEW --dport "$port" -j ACCEPT)
  sudo iptables -C INPUT "${rule[@]}" 2>/dev/null || sudo iptables -I INPUT 1 "${rule[@]}"
done
echo "Ports 80 and 443 allowed in iptables."

step "5/8 Initializing environment configuration and permissions"
[ -f "$DEPLOY/.env" ] || cp "$DEPLOY/.env.example" "$DEPLOY/.env"
set -a; . "$DEPLOY/.env"; set +a
echo "Target domain: $DOMAIN | Model: $DUK_LLM_MODEL | Top K: $DUK_TOP_K"

mkdir -p "$ROOT/data" "$ROOT/evals/reports"
sudo chown -R 1000:1000 "$ROOT/data" "$ROOT/evals/reports"

step "6/8 Building CurricuLens container image"
compose build app

step "7/8 Starting Ollama and downloading model: $DUK_LLM_MODEL"
compose up -d --wait ollama
compose exec -T ollama ollama pull "$DUK_LLM_MODEL"

if [ ! -f "$ROOT/data/bm25_index.pkl" ]; then
  resume=""
  [ -f "$ROOT/data/vectordb/chroma.sqlite3" ] && resume="--resume"
  step "Ingesting syllabus documents & building vector search index $resume"
  compose run --rm app python -m duk_tutor.ingest $resume
else
  echo "Search index already exists. Skipping ingestion."
fi

step "8/8 Starting CurricuLens application & Caddy reverse proxy"
compose up -d --wait app caddy

echo "Warming up LLM into memory..."
compose exec -T app python -c \
  "from duk_tutor.llm import LLM; print('Model warm-up test response:', LLM().chat([{'role': 'user', 'content': 'Hello! Respond with: Ready'}])[:50])" \
  || echo "Warm-up warning: check logs via 'sudo docker compose -f deploy/aws/compose.yml logs ollama'"

compose ps

if [ "$DOMAIN" = ":80" ]; then
  echo -e "\n\033[1;32m🎉 Success! CurricuLens is live at: http://$(curl -s https://checkip.amazonaws.com)/ \033[0m\n"
else
  echo -e "\n\033[1;32m🎉 Success! CurricuLens is live at: https://$DOMAIN/ \033[0m\n"
fi

