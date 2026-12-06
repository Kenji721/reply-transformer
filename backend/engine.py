#!/usr/bin/env python3
"""Local and cloud reply inference API. Checkpoints and facts are read-only."""
import gc
import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from .schemas import ChatRequest, ChatResponse, CompareRequest, CompareResponse, HealthResponse
from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig
from reply_transformer.tokenization import BOS, EOS, ByteBPE

DEFAULT_MODEL_ORDER = (
    "final",
    "dpo_nll",
    "mixed_v3_1_2x",
    "mixed_v2",
    "mixed_v1",
    "whatsapp_v2",
    "synth_only",
    "midtrain_conv",
    "frozen_base",
)
REGISTRY = {
    "final": (
        "REPLY_FINAL_MODEL_PATH",
        "private/reply-pilot/final/best/model.pt",
        "Final Scratch Champion (176.2M · Mid-Train DPO+NLL)",
        "4.4B conversational mid-train -> v3.1 2× SFT -> DPO+NLL (step 64): 35.8% KenjiBench-20 wins, 68.0% pass@8, 0.0% WA-40 & sealed test hard fails",
        "final",
    ),
    "dpo_nll": (
        "REPLY_DPO_MODEL_PATH",
        "private/reply-pilot/step9-v3_1/pref_v1/runs/dpo_nll/best_guarded/model.pt",
        "DPO+NLL (Step 4 Best · 176.2M)",
        "Preference-tuned winner: 40.0% KenjiBench-20 wins, 0.0% WA-40 hard fails, 1.7528 WA v3 BPB",
        "preference",
    ),
    "mixed_v3_1_2x": (
        "REPLY_SFT_MODEL_PATH",
        "private/reply-pilot/step9-v3_1/runs/mixed_v3_1_2x/best_wa/model.pt",
        "SFT Mixed v3.1 2× (176.2M)",
        "Step 3 matched-budget SFT winner: 1.6957 WA v3 BPB, 1.0490 Synth v2 BPB, 0.0% WA-40 hard fails",
        "sft",
    ),
    "mixed_v2": (
        "REPLY_MIXED_V2_PATH",
        "private/luna/persona-synth-v2/pilot-mixed-v2/best/model.pt",
        "Mixed v2 NO-RAG (176.2M)",
        "Step 9 v3 NO-RAG baseline: 20/37 blinded Astra wins, 1.0498 Synth v2 BPB",
        "sft",
    ),
    "mixed_v1": (
        "REPLY_MODEL_PATH",
        "private/luna/persona-synth-v1/pilot-mixed-v1/best/model.pt",
        "Mixed v1 (176.2M, Legacy)",
        "Earlier Step 9 v2 pilot (1.7287 WA v2 BPB, 10/18 Astra judge wins)",
        "sft",
    ),
    "whatsapp_v2": (
        "REPLY_WHATSAPP_V2_PATH",
        "private/reply-pilot/step9-v2/pilot-run-v2/best/model.pt",
        "WhatsApp v2 Only (176.2M, Legacy)",
        "Clean real WhatsApp messages only (1.7296 WA v2 BPB, 1.7403 WA v3 BPB)",
        "sft",
    ),
    "synth_only": (
        "REPLY_SYNTH_ONLY_PATH",
        "private/luna/persona-synth-v1/pilot-synth-only/best/model.pt",
        "Synth-only (176.2M, Legacy Persona)",
        "Trained on 155 synthetic persona dialogues only (1.0532 synthetic v1 BPB)",
        "sft",
    ),
    "midtrain_conv": (
        "REPLY_MIDTRAIN_MODEL_PATH",
        "outputs/models/runpod-176m-midtrain-conv-4p4b-v1/checkpoints/final/model.pt",
        "Conversational Mid-Train Base (176.2M)",
        "Public 4.4B-token Spanish conversational mid-training checkpoint (ChatSubs + MADLAD + WildChat)",
        "midtrain",
    ),
    "frozen_base": (
        "REPLY_BASE_MODEL_PATH",
        "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt",
        "Frozen 4.0B Spanish Base (176.2M)",
        "Step 8 pre-trained 4.0B-token Spanish base (1.0143 Web BPB, 0.7024 OASST BPB)",
        "base",
    ),
}


class RequestError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def normalize(payload, allow_local_facts):
    turns = payload.get("turns")
    if not isinstance(turns, list) or not turns:
        raise RequestError("turns must be a non-empty list")
    normalized = []
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") not in ("CONTACT", "WRITER"):
            raise RequestError("invalid turn role")
        bubbles = turn.get("bubbles", [turn.get("text")])
        if not isinstance(bubbles, list) or not all(isinstance(b, str) for b in bubbles):
            raise RequestError("invalid turn bubbles")
        text = "\n".join(b.strip() for b in bubbles if b.strip())
        if not text:
            raise RequestError("empty turn")
        normalized.append((turn["role"], text))
    intent, facts, system_prompt = (
        payload.get("intent", ""),
        payload.get("facts", ""),
        payload.get("system_prompt", ""),
    )
    if not isinstance(intent, str) or not isinstance(facts, str) or not isinstance(system_prompt, str):
        raise RequestError("intent, facts, and system_prompt must be strings")
    blocks = []
    if allow_local_facts and payload.get("include_local_facts") is True:
        catalog = json.loads((ROOT / "private/luna/persona-synth-v1/facts_catalog.json").read_text())
        blocks.extend("- " + f.get("statement", f.get("text", "")).strip() for f in catalog)
    if facts.strip():
        blocks.append(facts.strip())
    return normalized, intent.strip(), "\n".join(blocks), system_prompt.strip()


def fit_prompt(tok, turns, intent, facts, max_new_tokens, context: int = 1024, system_prompt: str = ""):
    budget = max(1, context - max_new_tokens - 1)
    system_prefix = f"{system_prompt}\n" if system_prompt else ""
    ids = []
    for start in range(len(turns)):
        prompt = (
            "<CONTEXT>\n"
            + system_prefix
            + "".join(f"<{role}>\n{text}\n" for role, text in turns[start:])
            + (f"<FACTS>\n{facts}\n" if facts else "")
            + "\n<INTENT>\n"
            + intent
            + "\n<REPLY>\n"
        )
        ids = tok.encode(prompt)
        if len(ids) <= budget:
            return [BOS] + ids
    return [BOS] + ids[-budget:]


def settings(req: ChatRequest | CompareRequest):
    seed = req.seed if req.seed is not None else secrets.randbits(32)
    return req.temperature, req.top_p, req.max_new_tokens, seed


def _sample_next_token(logits_last: torch.Tensor, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    scores = logits_last[1:].float().cpu().numpy().astype(np.float64)
    scaled = scores / temperature
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    order = np.argsort(probs)[::-1]
    cutoff = int(np.searchsorted(np.cumsum(probs[order]), top_p, side="left")) + 1
    keep = order[:max(1, cutoff)]
    weights = probs[keep]
    return 1 + int(rng.choice(keep, p=weights / weights.sum()))


class ReplyEngine:
    def __init__(
        self,
        device: str = "auto",
        use_bf16: bool = True,
        allow_local_facts: bool = False,
        weight_dtype: str | None = None,
    ):
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("mps", "cuda", "cpu"):
            raise ValueError("invalid device")
        dtype_name = (weight_dtype or os.getenv("REPLY_WEIGHT_DTYPE", "fp32")).strip().lower()
        if dtype_name not in ("fp32", "bf16"):
            raise ValueError("invalid weight_dtype (expected fp32 or bf16)")
        self.device = device
        cuda_bf16_ok = device != "cuda" or torch.cuda.is_bf16_supported()
        self.use_bf16 = device in ("mps", "cuda") and use_bf16 and cuda_bf16_ok
        self.weight_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
        self.allow_local_facts = allow_local_facts
        self.lock = threading.Lock()
        self.hash_lock = threading.Lock()
        self.hashes = {}
        self.model = None
        self.active_model = None
        self.tok = None

    def default_model(self) -> str | None:
        env_default = os.getenv("REPLY_DEFAULT_MODEL", "").strip()
        if env_default and env_default in REGISTRY and self.path(env_default).is_file():
            return env_default
        for mid in DEFAULT_MODEL_ORDER:
            if mid in REGISTRY and self.path(mid).is_file():
                return mid
        return None

    def health(self, *, auth_required: bool = False) -> HealthResponse:
        return HealthResponse(
            status="ok",
            device=self.device,
            autocast=self.use_bf16,
            active_model=self.active_model,
            local_facts_enabled=self.allow_local_facts,
            default_model=self.default_model(),
            auth_required=auth_required,
            models=self.models(),
        )

    def chat(self, req: ChatRequest) -> ChatResponse:
        model_id = req.model_id if req.model_id is not None else self.default_model()
        if model_id is None:
            raise RequestError("no model checkpoints available", 503)
        normalized = normalize(req.model_dump(), self.allow_local_facts)
        with self.lock:
            return ChatResponse(**self.generate(model_id, normalized, settings(req)))

    def compare(self, req: CompareRequest) -> CompareResponse:
        normalized = normalize(req.model_dump(), self.allow_local_facts)
        options = settings(req)
        model_ids = req.model_ids
        if model_ids is None:
            model_ids = [mid for mid in REGISTRY if self.path(mid).is_file()][:6]
        if not model_ids:
            raise RequestError("model_ids must be a non-empty list of available models")
        if len(set(model_ids)) != len(model_ids):
            raise RequestError("duplicate model_ids are not allowed", 400)
        for mid in model_ids:
            self.validate_model(mid)
        with self.lock:
            results = [ChatResponse(**self.generate(mid, normalized, options)) for mid in model_ids]
        return CompareResponse(seed=options[-1], results=results)

    def preload(self, model_id: str) -> None:
        with self.lock:
            self.load(model_id)

    def path(self, model_id: str) -> Path:
        env_var, default_path = REGISTRY[model_id][0], REGISTRY[model_id][1]
        raw = Path(os.environ.get(env_var, "").strip() or default_path)
        return raw if raw.is_absolute() else ROOT / raw

    def validate_model(self, model_id):
        if not isinstance(model_id, str) or model_id not in REGISTRY:
            raise RequestError("unknown model_id", 404)
        if not self.path(model_id).is_file():
            raise RequestError("model checkpoint unavailable", 404)

    def models(self):
        result = []
        with self.hash_lock:
            for model_id, (_, _, label, description, stage) in REGISTRY.items():
                path = self.path(model_id)
                available = path.is_file()
                digest = None
                if available:
                    stat = path.stat()
                    key = (path.resolve(), stat.st_size, stat.st_mtime_ns)
                    if key not in self.hashes:
                        with path.open("rb") as handle:
                            self.hashes[key] = hashlib.file_digest(handle, "sha256").hexdigest()[:12]
                    digest = self.hashes[key]
                result.append(
                    dict(
                        model_id=model_id,
                        label=label,
                        description=description,
                        available=available,
                        sha256_short=digest,
                        stage=stage,
                    )
                )
        return result

    def load(self, model_id):
        # Caller holds lock throughout loading AND generation.
        self.validate_model(model_id)
        if self.active_model == model_id:
            return
        self.model = None
        self.active_model = None
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()
        arch = ModernDecoderConfig.from_dict(json.loads((ROOT / "configs/runpod_176m_4b.json").read_text())["model"])
        if self.tok is None:
            self.tok = ByteBPE.load(ROOT / "configs/tokenizers/byte_bpe_8k_v2.json")
        blob = torch.load(self.path(model_id), map_location="cpu", weights_only=True)
        if blob["model_config"] != arch.to_dict():
            raise RuntimeError("checkpoint configuration mismatch")
        model = ModernDecoder(arch)
        model.load_state_dict(blob["model_state"], strict=True)
        del blob
        self.model = model.to(device=self.device, dtype=self.weight_dtype).eval()
        self.active_model = model_id

    @torch.inference_mode()
    def generate(self, model_id, normalized, options):
        start = time.perf_counter()
        temperature, top_p, limit, seed = options
        self.load(model_id)
        turns, intent, facts, system_prompt = normalized
        ids = fit_prompt(
            self.tok,
            turns,
            intent,
            facts,
            limit,
            context=self.model.cfg.context,
            system_prompt=system_prompt,
        )
        prompt_tokens = len(ids)
        rng = np.random.default_rng(seed)
        generated = []
        stop = "token_limit"
        past_kvs = None
        try:
            x = torch.tensor([ids], device=self.device, dtype=torch.long)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, past_kvs = self.model.forward_cached(x)
            next_logits = logits[0, -1, :]
            del logits, x

            for step in range(limit):
                token = _sample_next_token(next_logits, temperature, top_p, rng)
                if token == EOS:
                    stop = "EOS"
                    break
                generated.append(token)
                if step + 1 >= limit or prompt_tokens + len(generated) >= self.model.cfg.context:
                    break
                step_x = torch.tensor([[token]], device=self.device, dtype=torch.long)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.use_bf16):
                    logits, past_kvs = self.model.forward_cached(step_x, past_kvs=past_kvs)
                next_logits = logits[0, -1, :]
                del logits, step_x
        finally:
            del past_kvs
            if self.device == "mps":
                torch.mps.empty_cache()
            elif self.device == "cuda":
                torch.cuda.empty_cache()

        raw = self.tok.decode(generated)
        return dict(
            model_id=model_id,
            reply_bubbles=[line.strip() for line in raw.splitlines() if line.strip()],
            raw_reply=raw,
            tokens=len(generated),
            stop=stop,
            prompt_tokens=prompt_tokens,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            device=self.device,
        )
