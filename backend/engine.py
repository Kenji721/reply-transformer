#!/usr/bin/env python3
"""Local reply inference API. Checkpoints and facts are read-only."""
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

DEFAULT_MODEL = "mixed_v1"
REGISTRY = {
    "mixed_v1": (os.environ.get("REPLY_MODEL_PATH", "private/luna/persona-synth-v1/pilot-mixed-v1/best/model.pt"),
                 "Mixed v1 (176.2M, WhatsApp + 4x Synthetic)", "Best overall Step 9 checkpoint (1.7287 WhatsApp BPB, 10/18 Astra judge wins)"),
    "whatsapp_v2": ("private/reply-pilot/step9-v2/pilot-run-v2/best/model.pt",
                    "WhatsApp v2 only (176.2M)", "Clean real WhatsApp messages only (1.7296 WhatsApp BPB)"),
    "synth_only": ("private/luna/persona-synth-v1/pilot-synth-only/best/model.pt",
                   "Synth-only (176.2M, Persona)", "Trained on 155 synthetic persona dialogues only (1.0532 synthetic BPB)"),
    "frozen_base": (os.environ.get("REPLY_BASE_MODEL_PATH", "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"),
                    "Frozen Base (176.2M, 4B Spanish)", "Pre-trained 4B-token Spanish base checkpoint before Step 9 post-training"),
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
    intent, facts = payload.get("intent", ""), payload.get("facts", "")
    if not isinstance(intent, str) or not isinstance(facts, str):
        raise RequestError("intent and facts must be strings")
    blocks = []
    if allow_local_facts and payload.get("include_local_facts") is True:
        catalog = json.loads((ROOT / "private/luna/persona-synth-v1/facts_catalog.json").read_text())
        blocks.extend("- " + f.get("statement", f.get("text", "")).strip() for f in catalog)
    if facts.strip():
        blocks.append(facts.strip())
    return normalized, intent.strip(), "\n".join(blocks)


def fit_prompt(tok, turns, intent, facts, max_new_tokens):
    budget = 1024 - max_new_tokens - 1
    for start in range(len(turns)):
        prompt = ("<CONTEXT>\n" + "".join(f"<{role}>\n{text}\n" for role, text in turns[start:])
                  + (f"<FACTS>\n{facts}\n" if facts else "")
                  + "\n<INTENT>\n" + intent + "\n<REPLY>\n")
        ids = tok.encode(prompt)
        if len(ids) <= budget:
            return [BOS] + ids
    return [BOS] + ids[-budget:]


def settings(req: ChatRequest | CompareRequest):
    seed = req.seed if req.seed is not None else secrets.randbits(32)
    return req.temperature, req.top_p, req.max_new_tokens, seed


class ReplyEngine:
    def __init__(self, device: str = "auto", use_bf16: bool = True,
                 allow_local_facts: bool = False):
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("mps", "cuda", "cpu"):
            raise ValueError("invalid device")
        self.device = device
        self.use_bf16 = device in ("mps", "cuda") and use_bf16
        self.allow_local_facts = allow_local_facts
        self.lock = threading.Lock()
        self.hash_lock = threading.Lock()
        self.hashes = {}
        self.model = None
        self.active_model = None
        self.tok = None

    def health(self) -> HealthResponse:
        return HealthResponse(status="ok", device=self.device, autocast=self.use_bf16,
                              active_model=self.active_model, local_facts_enabled=self.allow_local_facts,
                              default_model=DEFAULT_MODEL, models=self.models())

    def chat(self, req: ChatRequest) -> ChatResponse:
        normalized = normalize(req.model_dump(), self.allow_local_facts)
        with self.lock:
            return ChatResponse(**self.generate(req.model_id, normalized, settings(req)))

    def compare(self, req: CompareRequest) -> CompareResponse:
        normalized = normalize(req.model_dump(), self.allow_local_facts)
        options = settings(req)
        model_ids = req.model_ids
        if model_ids is None:
            model_ids = [mid for mid in REGISTRY if self.path(mid).is_file()]
        if not model_ids:
            raise RequestError("model_ids must be a non-empty list of available models")
        for mid in model_ids:
            self.validate_model(mid)
        with self.lock:
            results = [ChatResponse(**self.generate(mid, normalized, options)) for mid in model_ids]
        return CompareResponse(seed=options[-1], results=results)

    def preload(self, model_id: str) -> None:
        with self.lock:
            self.load(model_id)

    def path(self, model_id):
        return ROOT / REGISTRY[model_id][0]

    def validate_model(self, model_id):
        if not isinstance(model_id, str) or model_id not in REGISTRY:
            raise RequestError("unknown model_id", 404)
        if not self.path(model_id).is_file():
            raise RequestError("model checkpoint unavailable", 404)

    def models(self):
        result = []
        with self.hash_lock:
            for model_id, (_, label, description) in REGISTRY.items():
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
                result.append(dict(model_id=model_id, label=label, description=description,
                                   available=available, sha256_short=digest))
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
        self.model = model.to(device=self.device, dtype=torch.float32).eval()
        self.active_model = model_id

    @torch.inference_mode()
    def generate(self, model_id, normalized, options):
        start = time.perf_counter()
        temperature, top_p, limit, seed = options
        self.load(model_id)
        ids = fit_prompt(self.tok, *normalized, limit)
        prompt_tokens = len(ids)
        rng = np.random.default_rng(seed)
        generated = []
        stop = "token_limit"
        for _ in range(limit):
            length = len(ids)
            x = torch.tensor([ids], device=self.device, dtype=torch.long)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.use_bf16):
                logits = self.model(x)
            scores = logits[0, length - 1, 1:].float().cpu().numpy().astype(np.float64)
            del logits, x
            scaled = scores / temperature
            probs = np.exp(scaled - scaled.max())
            probs /= probs.sum()
            order = np.argsort(probs)[::-1]
            cutoff = int(np.searchsorted(np.cumsum(probs[order]), top_p, side="left")) + 1
            keep = order[:max(1, cutoff)]
            weights = probs[keep]
            token = 1 + int(rng.choice(keep, p=weights / weights.sum()))
            if token == EOS:
                stop = "EOS"
                break
            generated.append(token)
            ids.append(token)
        raw = self.tok.decode(generated)
        return dict(model_id=model_id, reply_bubbles=[line.strip() for line in raw.splitlines() if line.strip()],
                    raw_reply=raw, tokens=len(generated), stop=stop, prompt_tokens=prompt_tokens,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2), device=self.device)
