# Deploying the public demo

The demo is the web app in `MC_MODE=demo` behind Caddy, which serves it over HTTPS with a
Let's Encrypt certificate. Two containers run from `docker-compose.yml`: `app` (Python,
SQLite in a volume) and `caddy`. Why it is built this way:
[decisions/0005-public-demo.md](decisions/0005-public-demo.md).

## What the server needs

| | Minimum | Recommended |
|---|---|---|
| CPU | 1 vCPU | 2 vCPU (embeddings of uploads run on the CPU) |
| RAM | 2 GB (+ 2 GB swap for the image build) | 4 GB |
| Disk | 15 GB SSD | 25 GB SSD (the image is about 1.5 GB, half of it the e5 model) |
| Architecture | x86_64 or arm64 | either; all dependencies have Linux wheels for both |
| OS | Ubuntu 24.04 LTS or Debian 12 | |
| Region | EU (the model APIs, Gemini included, are available there) | |
| Network | a public IPv4 address, inbound 22, 80, 443 | |

Any cloud with such a VPS for a few euros a month will do. You also need:
- **SSH access by key.**
- **A name for the site:** your own domain with an A record pointing at the server, or the
  free `sslip.io` name of its address (`203.0.113.10` → `203-0-113-10.sslip.io`, no setup).
- **An OpenRouter API key for the demo.** The demo answers with Claude Haiku 5.5 through
  OpenRouter. Make a separate key for it and give the key a credit limit on openrouter.ai.
  The app's own daily budget (`MC_LLM_DAILY_BUDGET_USD`) is a second cap.
  A paid Gemini key works too (`MC_LLM_PROVIDER=gemini`). On Gemini's free tier Google may
  use prompts (here: visitors' questions) to improve its products.

## First deployment

On the server, as a user with sudo:

```bash
# Docker Engine with the compose plugin, from Docker's own repository:
# https://docs.docker.com/engine/install/ubuntu/  (then log out and in again)
sudo usermod -aG docker "$USER"

# Firewall: SSH and the web only
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443 && sudo ufw enable

git clone https://github.com/4NARCHIS7/meeting-copilot.git
cd meeting-copilot

cp deploy/app.env.example deploy/app.env && chmod 600 deploy/app.env
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'  # -> MC_DEMO_SECRET
nano deploy/app.env            # MC_DEMO_SECRET, MC_OPENROUTER_API_KEY, budget
cp deploy/caddy.env.example deploy/caddy.env
nano deploy/caddy.env          # SITE_ADDRESS=your.domain or 1-2-3-4.sslip.io

docker compose build
docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile

# The demo archive and its cache: shows the worst-case cost and sends nothing...
docker compose run --rm app mc seed-demo
# ...then about 25 model calls, a few cents, once
docker compose run --rm app mc seed-demo --yes

docker compose up -d
docker compose ps              # app: healthy, caddy: running
curl -fsS "https://$(grep SITE_ADDRESS deploy/caddy.env | cut -d= -f2)/healthz"
```

## Check after deployment

- [ ] `https://<site>/` opens in Chrome on Windows, and the certificate is valid.
- [ ] The demo banner is shown, with the 24-hour notice.
- [ ] An example question answers at once with "из кэша · $0".
- [ ] A replay of an archive meeting shows the rolling summary.
- [ ] A document uploaded in one browser is not visible in another browser or a private
  window.
- [ ] `docker compose logs app` has no errors.

## Everyday operation

```bash
docker compose logs -f app                       # logs (no question or answer text)
docker compose exec app mc usage                 # model calls and spending today
git pull && docker compose build --pull && docker compose pull caddy && docker compose up -d --wait  # update...
docker image prune -f && docker builder prune -f --max-used-space 2GB  # ...then free the disk
docker compose run --rm app mc seed-demo --yes   # after changing the corpus or examples
```

- **Security updates:** `build --pull` fetches the newest `python:3.12-slim-bookworm`
  (Debian and Python fixes) and `pull caddy` the newest Caddy 2; `up -d` then restarts
  whatever changed. Without them the base layer stays as old as the first build, because
  the build cache reuses it, and unattended-upgrades patches only the host. So run the
  update line at least once a month, even when main has not changed.
- **Disk:** every update leaves the previous image and some build cache behind, and on a
  small disk they add up. The prune line removes the old image and trims the build cache
  to 2 GB. The cache keeps the most recently used layers (the dependencies and the e5
  model), so the next update again rebuilds only the code.
- **Caddyfile:** `git pull` writes a changed `deploy/Caddyfile` as a new file, and the
  running Caddy keeps the old one (a single mounted file stays the file it was at start).
  When an update changes it, run `docker compose restart caddy` as well.
- **Monitoring:** `.github/workflows/uptime.yml` checks the demo from outside every hour:
  `/healthz` in demo mode, the page, a non-empty archive, and 404 on the Mac agent's path.
  A failed run is the alarm: GitHub emails it to whoever last changed the schedule. GitHub
  switches scheduled workflows off after 60 days without activity in the repository;
  merged Dependabot updates count as activity.
- **Budget:** `MC_LLM_DAILY_BUDGET_USD` in `deploy/app.env` is a hard cap per UTC day.
  After changing it, run `docker compose up -d` to restart the app.
- **Visitors' data:** deleted automatically 24 hours after upload. The archive is rebuilt
  from the repository by `seed-demo`, so the volume needs no backup.
- **Start from scratch:** `docker compose down -v` deletes the volumes (database,
  certificates). Then run the seed again.
