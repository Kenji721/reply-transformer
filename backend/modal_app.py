"""Modal 1.x serverless GPU deployment for the Reply Transformer FastAPI inference backend.

Deploy with:
    uv run --with modal modal deploy backend/modal_app.py
"""
import os
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")

APP_NAME = os.environ.get("MODAL_APP_NAME", "reply-transformer-api")
VOLUME_NAME = os.environ.get("MODAL_VOLUME_NAME", "reply-transformer-checkpoints")
SECRET_NAME = os.environ.get("MODAL_SECRET_NAME", "reply-transformer-secrets")
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")
CHECKPOINTS_DIR = "/checkpoints"

PRELOAD_PRIORITY = (
    "final",
    "dpo_nll",
    "mixed_v3_1_2x",
    "mixed_v2",
    "midtrain_conv",
    "frozen_base",
)

checkpoints_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
api_secret = modal.Secret.from_name(SECRET_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6.0",
        "numpy>=2.0.0",
        "tokenizers>=0.20.0",
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.34.0",
        "pydantic>=2.10.0",
    )
    .env(
        {
            "PYTHONPATH": "/app:/app/src",
            "REPLY_DEVICE": "cuda",
            "ALLOW_LOCAL_FACTS": "0",
            "REPLY_RATE_LIMIT_PER_MIN": "30",
            "REPLY_WEIGHT_DTYPE": "fp32",
            "REPLY_FINAL_MODEL_PATH": f"{CHECKPOINTS_DIR}/final/model.pt",
            "REPLY_DPO_MODEL_PATH": f"{CHECKPOINTS_DIR}/dpo_nll/model.pt",
            "REPLY_SFT_MODEL_PATH": f"{CHECKPOINTS_DIR}/mixed_v3_1_2x/model.pt",
            "REPLY_MIXED_V2_PATH": f"{CHECKPOINTS_DIR}/mixed_v2/model.pt",
            "REPLY_MODEL_PATH": f"{CHECKPOINTS_DIR}/mixed_v1/model.pt",
            "REPLY_WHATSAPP_V2_PATH": f"{CHECKPOINTS_DIR}/whatsapp_v2/model.pt",
            "REPLY_SYNTH_ONLY_PATH": f"{CHECKPOINTS_DIR}/synth_only/model.pt",
            "REPLY_MIDTRAIN_MODEL_PATH": f"{CHECKPOINTS_DIR}/midtrain_conv/model.pt",
            "REPLY_BASE_MODEL_PATH": f"{CHECKPOINTS_DIR}/frozen_base/model.pt",
        }
    )
    .add_local_dir(
        str(ROOT / "src"),
        remote_path="/app/src",
        ignore=["__pycache__", "*.pyc", ".DS_Store"],
    )
    .add_local_dir(
        str(ROOT / "backend"),
        remote_path="/app/backend",
        ignore=["__pycache__", "*.pyc", ".DS_Store"],
    )
    .add_local_file(
        str(ROOT / "configs/runpod_176m_4b.json"),
        remote_path="/app/configs/runpod_176m_4b.json",
    )
    .add_local_file(
        str(ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"),
        remote_path="/app/configs/tokenizers/byte_bpe_8k_v2.json",
    )
)

app = modal.App(name=APP_NAME)


def _select_preload_model() -> str | None:
    explicit = os.environ.get("REPLY_PRELOAD", "").strip()
    if explicit:
        return explicit
    for model_id in PRELOAD_PRIORITY:
        if (Path(CHECKPOINTS_DIR) / model_id / "model.pt").is_file():
            return model_id
    return None


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={CHECKPOINTS_DIR: checkpoints_volume},
    secrets=[api_secret],
    max_containers=1,
    scaledown_window=180,
    timeout=120,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def asgi():
    for candidate in ("/app", "/app/src"):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    token = os.environ.get("REPLY_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            f"REPLY_API_TOKEN must be set in Modal secret '{SECRET_NAME}'."
        )

    from backend.app import create_app

    return create_app(
        device="cuda",
        allow_local_facts=False,
        preload=_select_preload_model(),
    )
