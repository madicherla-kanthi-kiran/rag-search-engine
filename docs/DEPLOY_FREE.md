# Free deployment: rag-search-engine

A Python search API (`ragsearch/api.py`, numpy is the only dependency) with
`GET /health`, `GET|POST /search`, `POST /index` and `GET /stats`.
`scripts/serve.py` is the deployment entrypoint: it binds `$HOST:$PORT`
(defaults `127.0.0.1:8000`) and preloads `examples/corpus` so a fresh demo
answers searches immediately (`CORPUS_DIR=""` starts empty).

## Recommended free route: Render (Docker) or any container host

`render.yaml` at the root is a ready Blueprint (free plan, Docker runtime,
health check on `/health`). The `Dockerfile` is multi-stage, runs non-root,
and health-checks itself on the injected `$PORT`.

```bash
docker build -t rag-search-engine .
docker run --rm -p 8000:8000 rag-search-engine
python scripts/health_check.py --url http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/search?q=rank+fusion&k=3"
# Without Docker:
python scripts/serve.py
```

## Host suitability

| Host | Fit | Why |
| --- | --- | --- |
| Render free (Docker) | Yes, demo-grade | Long-running process, `PORT` + health path supported |
| Vercel / Netlify / Cloudflare Pages | Static only | No long-running Python server / in-memory index; examples are for a future docs site |
| Cloudflare Workers | No (as-is) | numpy + stdlib server do not run there |
| Own VPS / home server | Yes | `docker run` as above behind a reverse proxy + TLS |

## Security and state (important)

- **No authentication, no rate limiting, no TLS in the app itself**
  (see `SECURITY.md`). Anyone who can reach a public URL can `POST /index`
  and replace the corpus. Public deployment is a throwaway demo only;
  add auth/rate-limiting at a proxy before anything real.
- The index and cache are **in-memory**: spin-down/restart loses any
  runtime-indexed documents. The example corpus is re-preloaded at boot;
  real corpora need external storage and a re-index step.
- Environment variables: `HOST`, `PORT`, `CORPUS_DIR`. No secrets required.

## GitHub Actions

- Existing CI (`.github/workflows/ci.yml`) already runs the test suite on push
  and pull request with read-only permissions. Deployment is deliberately
  **not** automatic: a green test run should not silently publish anything.
- `deploy/examples/github-actions-deploy.yml.example` is a manual
  (`workflow_dispatch`) skeleton: it runs tests, then probes the deployed URL
  with `scripts/health_check.py`. Copy it to `.github/workflows/deploy.yml`
  only after the hosting account exists.
- Provider tokens, if ever needed, go in GitHub **Actions secrets**
  (Settings -> Secrets and variables -> Actions) and are referenced as
  `${{ secrets.NAME }}`. Never commit a token, and never echo one in a step.
- Prefer the host's own Git integration (Vercel/Netlify/Cloudflare Pages/
  Render auto-deploy from the repo) over storing deploy tokens in Actions.

## Truthful free-tier limits (checked December 2026; providers change these)

Free tiers are for demos and personal projects, not production SLAs. Always
re-check the provider's current pricing/limits page before relying on a number.

- **Render (free web service):** spins down after ~15 minutes without inbound
  traffic and takes about a minute to wake; the filesystem is ephemeral (local
  files and in-memory state are lost on spin-down/restart/redeploy); free
  instance hours are capped per workspace per month. Render's own FAQ:
  https://render.com/docs/faq
- **Vercel (Hobby):** free for personal, non-commercial use only; monthly
  transfer/request/function allowances apply and exceeding them pauses the
  feature rather than billing you.
- **Netlify (free):** usage is metered in credits (deploys, bandwidth and
  requests all draw from the same pool); when credits run out, sites pause
  until the next cycle.
- **Cloudflare Pages (free):** static asset requests are free and unmetered;
  limits sit on builds per month, files per site, max file size, and any
  server-side Functions usage.
- **GitHub Actions (free for public repos):** standard runners are free for
  public repositories; private repos have a monthly minutes allowance. Keep
  jobs short, cache where useful, and never print secrets in logs.

No free tier here gives backups, uptime guarantees, or support. Anything that
must survive a restart belongs in a real database/object store, and anything
private needs authentication in front of it first.
