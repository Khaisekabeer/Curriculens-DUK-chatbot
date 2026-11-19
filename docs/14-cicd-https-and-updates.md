# 14 · CI/CD, HTTPS and safe updates (AWS)

How a code change reaches https://curriculens.duckdns.org — and how it gets
undone if it breaks.

## The flow

```
git push (main) ─► GitHub Actions "pipeline"
                     1. test     pytest (26 tests, CPU torch — same as the image)
                     2. build    Docker image → ghcr.io/<owner>/curriculens-app
                                 tags: sha-<commit> (immutable), latest, 1.2.3 for v* tags
                     3. deploy   SSH to EC2 → deploy/aws/deploy.sh <image:sha-…>
                                   pull → restart app only → health check
                                   unhealthy? → restart the previous image, fail the job
                     4. smoke    curl https://<host>/api/health from the internet
pull request ─► test only (nothing is shipped)
```

**Why an immutable `sha-` tag?** `latest` changes meaning every push; `sha-1a2b3c4`
always means exactly one commit. The server records what is live in
`deploy/aws/.deployed_image`, so "what version is running?" has a precise answer
and rollback knows where to go back to.

**Why the health check tests three things** (`status ok`, `chunks > 0`,
`llm_available`): an app that starts but has no index, or cannot reach Ollama,
would otherwise be "up" and useless.

**Rollback**
- automatic: built into `deploy.sh` (tested by deploying a broken image — the
  site was restored in seconds and the job exited 1)
- manual: Actions → *rollback* → Run workflow → tag `sha-…` of any earlier commit

## Keeping it patched

| Layer | How it is updated |
|---|---|
| Ubuntu packages | `unattended-upgrades` (enabled): security patches daily |
| Python deps, base images, Actions | Dependabot PRs weekly (`.github/dependabot.yml`) → CI tests them → merge = deploy |
| Ollama model / server config | edit `deploy/aws/.env` on the server (not in git: it is per-server) |

Pinned versions (`requirements.txt`, `ollama/ollama:0.40.6`) mean nothing changes
by surprise; Dependabot proposes each change as a PR you can review.

## HTTPS

Caddy reads `DOMAIN` from `deploy/aws/.env`. With a real hostname
(`curriculens.duckdns.org`) it obtains a Let's Encrypt certificate on start,
renews it ~30 days before expiry, and redirects `http://` → `https://` (308).

DuckDNS just maps the name to an IP. **The EC2 public IP changes on every
stop/start** unless an Elastic IP is attached — after a change, update the IP
on duckdns.org (or attach an Elastic IP once and never think about it again).

## One-time setup (GitHub)

```powershell
gh auth login                                   # browser login, once
gh repo create curriculens --private --source . --push
gh secret set EC2_HOST --body curriculens.duckdns.org
gh secret set EC2_SSH_KEY < C:\Users\khais\Downloads\curriculens-key.pem
# pin the server's SSH host key (prevents a man-in-the-middle during deploy)
(ssh-keygen -F 54.66.210.216 | Select-String -NotMatch '^#') -replace '^\S+', 'curriculens.duckdns.org' | gh secret set EC2_KNOWN_HOSTS
```
