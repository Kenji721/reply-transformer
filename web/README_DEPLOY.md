# Reply Transformer deployment

Use Node 22. From the repository root, start the included inference server in the Python environment with the project and model checkpoints installed:

    PYTHONPATH=src python scripts/serve_reply_api.py --port 8080 --cors-origin http://localhost:3000

The Byte-BPE loader also requires the Python package `tokenizers`. Install it in the inference environment, including the deployment image if its backend requirements omit it.

The launcher runs FastAPI with Uvicorn. Alternatively, run `PYTHONPATH=src CORS_ORIGINS=http://localhost:3000 uvicorn backend.app:app --port 8080`. Check http://localhost:8080/docs for the interactive schema.

From web/, run npm ci, copy .env.example to .env.local and run npm run dev. Open http://localhost:3000. For a production preview run npm run build followed by npm start.

## Vercel

[Deploy with Vercel](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FKenji721%2Freply-transformer&root-directory=web&env=NEXT_PUBLIC_API_URL)

Push the frontend to the selected repository branch first. Select the Next.js preset, set Root Directory to web and set NEXT_PUBLIC_API_URL to the HTTPS inference origin before building. Redeploy after changing it. Allow the deployed frontend origin in the API's CORS settings. The API Endpoint dialog overrides the build default for this browser. A URL query parameter named api takes priority.

## HTTPS inference

For a short class demo run cloudflared tunnel --url http://127.0.0.1:8080 and use its generated HTTPS origin. Keep the tunnel and server running. For persistent hosting, deploy your inference container on RunPod, a Docker Hugging Face Space or Render with sufficient memory, model storage and an HTTPS endpoint. From the repository root, build with `docker build -f backend/Dockerfile -t reply-api .`. Mount the checkpoints at runtime and configure their paths in the backend environment. Set CORS_ORIGINS to the Vercel origin. Bind the server to 0.0.0.0 and the platform port. The frontend deployment does not host checkpoints.
