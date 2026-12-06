# Reply Transformer Deployment Guide

Use Node 22. The Next.js 16 frontend (`web/`) connects by default through server-side routes (`/api/proxy/*`) to the KV-cached FastAPI inference server (`backend/`), with optional passcode protection (`DEMO_PASSWORD`) and token authentication (`REPLY_API_TOKEN`).

## Local Development

1. Start the FastAPI inference backend from the repository root (requires Python 3.12 with `torch`, `fastapi`, `uvicorn`, `pydantic`, `numpy`, and `tokenizers`):

```sh
PYTHONPATH=src python scripts/serve_reply_api.py --port 8080 --preload dpo_nll
```

2. Start the Next.js frontend from `web/`:

```sh
cp .env.example .env.local
npm ci
npm run dev
```

Open `http://localhost:3000`. Note: when deploying your `final` post-trained checkpoint, place it at `private/reply-pilot/final/best/model.pt` or point `REPLY_FINAL_MODEL_PATH` to it.

---

## Vercel Frontend Deployment

1. Push the repository (verify `git status` keeps `private/` strictly untracked/ignored).
2. In Vercel, import `Kenji721/reply-transformer` with **Framework Preset: Next.js** and **Root Directory: `web`**.
3. Set Environment Variables on Vercel:
   - `API_BACKEND_URL`: HTTPS origin of your inference server (no trailing slash). Kept server-only when using `/api/proxy/*`.
   - `API_BACKEND_TOKEN`: Optional shared secret matching `REPLY_API_TOKEN` on the backend.
   - `DEMO_PASSWORD`: Optional shared passcode for professor/reviewer access (e.g., for up to 3 users). Leave empty to keep the demo open.
   - `DEMO_SESSION_SECRET`: Long random string used to sign the `rt_session` `HttpOnly` cookie (strongly recommended whenever `DEMO_PASSWORD` is enabled).
4. Redeploy after changing environment variables. In any browser, the **Endpoint** modal (or `?api=<https-url>`, which prompts for explicit confirmation in the modal before connecting) can still override the connection directly for local/tunnel testing. For public deployments, pair the built-in app-level rate limits with Vercel Firewall / ingress rate limiting.

---

## Inference Backend Hosting Options (Up to 3 Concurrent Reviewers)

Each checkpoint is `696 MB` in FP32 (`~352 MB` when loaded with `REPLY_WEIGHT_DTYPE=bf16`), exceeding Vercel serverless size limits (`250 MB`), so checkpoints live on the inference host.

### Option 1 · Vercel (`$0`) + Modal Serverless GPU (`L4`, `$0/mo` within free credits) — Recommended 24/7
- **Why:** Scales to zero after `180 s` idle (`scaledown_window=180`), runs native BF16 on an NVIDIA `L4` GPU (`backend/modal_app.py`), caps concurrency at `max_containers=1`, and fits inside Modal's monthly free credits for 1–3 reviewers.
- **Step-by-step setup (from the repository root):**
  1. Authenticate Modal once:
     ```sh
     uv run --with modal modal setup
     ```
  2. Generate secrets (`openssl rand -hex 32`) and create the Modal secret `reply-transformer-secrets` (add your deployed Vercel origin in `CORS_ORIGINS` if you ever allow browser direct mode, or keep `https://your-app.vercel.app`):
     ```sh
     REPLY_API_TOKEN="$(openssl rand -hex 32)"
     uv run --with modal modal secret create reply-transformer-secrets \
       REPLY_API_TOKEN="$REPLY_API_TOKEN" \
       CORS_ORIGINS="https://your-app.vercel.app"
     ```
  3. Inspect and upload your selected checkpoints to the private Modal Volume `reply-transformer-checkpoints` (use `dpo_nll frozen_base` for staging now, or swap in `final midtrain_conv frozen_base` once final training finishes):
     ```sh
     PYTHONPATH=src uv run python scripts/upload_modal_checkpoints.py --models dpo_nll frozen_base --dry-run
     PYTHONPATH=src uv run --with modal python scripts/upload_modal_checkpoints.py --models dpo_nll frozen_base
     ```
     When your final post-trained checkpoint finishes, push it to the `"final"` slot with `--models final --final-path path/to/final/model.pt` and redeploy (`modal deploy`).
  4. Deploy the Modal ASGI GPU endpoint and copy the printed `https://...modal.run` URL:
     ```sh
     uv run --with modal modal deploy backend/modal_app.py
     ```
  5. Configure Vercel (`Root Directory: web`, `Framework Preset: Next.js`) with:
     - `API_BACKEND_URL`: your `https://...modal.run` URL (no trailing slash)
     - `API_BACKEND_TOKEN`: the exact `REPLY_API_TOKEN` from step 2
     - `DEMO_PASSWORD`: optional shared passcode for the professor
     - `DEMO_SESSION_SECRET`: another `openssl rand -hex 32` value
- **Privacy & Teardown:** Because post-trained checkpoints (`dpo_nll`, `final`) were trained on personal WhatsApp messages, hosting them on cloud infrastructure moves weights off your MacBook—delete the Modal app and Volume right after grading (or upload only the public `midtrain_conv` and `frozen_base` checkpoints if strict local-only weights are required):
  ```sh
  uv run --with modal modal app stop reply-transformer-api
  uv run --with modal modal volume delete reply-transformer-checkpoints
  ```

### Option 2 · Vercel (`$0`) + Private Hugging Face Space (Docker CPU Basic: 2 vCPU, 16 GB RAM, `$0/mo`)
- **Why:** Always-on at `$0/mo` with `16 GB` RAM (`REPLY_WEIGHT_DTYPE=bf16` uses `~352 MB` per loaded checkpoint), made practical by the incremental KV-cache in `ModernDecoder.forward_cached`.
- **Setup:** Create a **Private** Docker Space using `backend/Dockerfile`, upload only the selected checkpoint(s) as Space secrets/storage or private HF model repo mounted to `/app/checkpoints`, set `REPLY_FINAL_MODEL_PATH` / `REPLY_DPO_MODEL_PATH`, `REPLY_WEIGHT_DTYPE=bf16`, `REPLY_API_TOKEN`, and point Vercel's `API_BACKEND_URL` at the Space's direct `*.hf.space` URL (note: for private Spaces, use an internal Space secret/bearer token or keep the Space unlisted with `REPLY_API_TOKEN` so Vercel can reach it).

### Option 3 · Vercel (`$0`) + Local MacBook Pro M4 via `cloudflared` Tunnel (`$0/mo`, Local Checkpoints)
- **Why:** **Model checkpoints and local training files remain on your MacBook** without cloud weight uploads, running locally on Apple Silicon MPS BF16.
- **Request path note:** Interactive prompts, optional `<FACTS>`, and generated replies still transit HTTPS through the Vercel proxy (when using `/api/proxy`) and Cloudflare Tunnel—so reviewers should avoid entering sensitive personal text.
- **Setup:** Start the backend locally with a token (`PYTHONPATH=src python scripts/serve_reply_api.py --host 127.0.0.1 --port 8080 --preload dpo_nll --api-token <SECRET>`), then run `cloudflared tunnel --url http://127.0.0.1:8080` and set Vercel's `API_BACKEND_URL` (or open `?api=<tunnel-url>` and confirm in the Endpoint dialog) for the live grading session.
