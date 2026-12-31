# Deploying Flint Docs (`https://flintlang.sh`)

The Flint documentation site is a pure-static **Mote** application deployed to **Cloudflare Workers Static Assets** — zero containers, zero cold starts, global edge caching, with pre-rendered per-page Open Graph PNG share cards (`/og/*.png`), `llms.txt` / `llms-full.txt`, raw `*.md`, and `sitemap.xml`.

## Local Preview

```bash
# 1. Build static site into docs/site/dist/
docs/site/build.sh

# 2. Serve locally with Mote
mote serve docs/site/dist --port 4870
```

## Manual Deploy to Cloudflare

```bash
export CLOUDFLARE_API_TOKEN="..."
export CLOUDFLARE_ACCOUNT_ID="..."
sh docs/site/deploy/deploy.sh
```

To verify the build and bundle without deploying:

```bash
sh docs/site/deploy/deploy.sh --dry-run
```

## CI / GitHub Actions

`.github/workflows/deploy-docs.yml` builds the Mote compiler from `carsonpo/mote` (cached with `Swatinem/rust-cache@v2`), runs `docs/site/build.sh --check`, compiles `docs/site/dist/`, JS-parse-verifies `index.html`, and deploys to `flintlang.sh` and `www.flintlang.sh`. Start it by hand (`workflow_dispatch`).

Required repository secrets:
- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_ACCOUNT_ID`
- `MOTE_REPO_TOKEN` *(if `carsonpo/mote` is private)*
