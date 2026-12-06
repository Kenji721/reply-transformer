"""Model-agnostic benchmark engine for KenjiBench-20 (Tier 1 & Tier 2 metrics)."""

from __future__ import annotations

from collections import Counter
import gc
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
import torch

from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig
from reply_transformer.tokenization import BOS, EOS, ByteBPE

WORD_RE = re.compile(r"[a-záéíóúñü0-9]+", re.I)
LAUGH_WORD_RE = re.compile(r"^(?:h+a+h+a*[ha]*|j+a+j+a*[ja]*|j+e+j+e*[je]*|haha|jaja)$", re.I)
LAUGH_RE = re.compile(r"\b(?:j+a+j+a+[ja]*|h+a+h+a+[ha]*|j+e+j+e+[je]*)\b", re.I)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

LEXICAL_MARKERS = (
    "we", "wey", "vava", "va", "órale", "orale", "jalo", "sisi", "okok",
    "ahorita", "nomas", "nomás", "chido", "neta", "simón", "simon", "qué onda",
    "que onda", "mande", "sale", "listo", "justo", "bueno", "oye", "igual",
    "cámara", "camara", "jajaja", "jaja", "hahaha", "haha",
)
LEXICAL_MARKER_RES = tuple(
    re.compile(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", re.I) for tok in LEXICAL_MARKERS
)

ASSISTANT_LEAK_RE = re.compile(
    r"(?:"
    r"modelo de lenguaje|"
    r"como\s+(?:una\s+)?ia\b|"
    r"soy\s+(?:una\s+)?ia\b|"
    r"inteligencia artificial|"
    r"asistente virtual|"
    r"como asistente|"
    r"no tengo acceso|"
    r"¿?en qu[eé] (?:te )?puedo ayudar(?:te)?|"
    r"no puedo proporcionar"
    r")",
    re.I,
)

TAG_LEAK_RE = re.compile(
    r"(?:"
    r"<(?:CONTEXT|CONTACT|WRITER|INTENT|REPLY|FACTS)>|"
    r"\[REDACTED_|"
    r"[\u3040-\u30ff\u4e00-\u9fff]|"
    r"含まれていません|"
    r"動画メモが省略されました|"
    r"連絡先カードを省略|"
    r"\b(?:image|sticker|audio|video|document)\s+omitted\b|"
    r"\bimagen\s+omitida\b|"
    r"\b(?:sticker|audio|video|documento)\s+omitido\b"
    r")",
    re.I,
)

ES_STOPWORDS = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
        "a", "en", "con", "por", "para", "sin", "sobre", "entre", "y", "o", "u",
        "e", "ni", "que", "qué", "quien", "quién", "cual", "cuál", "como", "cómo",
        "cuando", "cuándo", "donde", "dónde", "si", "sí", "no", "ya", "yo", "tú",
        "tu", "él", "ella", "ellos", "ellas", "nosotros", "nosotras", "usted",
        "ustedes", "me", "te", "se", "le", "les", "nos", "lo", "mi", "mis", "su",
        "sus", "este", "esta", "esto", "ese", "esa", "eso", "es", "son", "era",
        "fue", "ser", "está", "están", "hay", "pero", "pues", "más", "muy", "tan",
        "todo", "toda", "todos", "todas", "algo", "nada", "aquí", "acá", "ahí",
        "allá", "hoy", "ayer", "mañana", "ahorita", "we", "wey", "oye", "haha",
        "hahaha", "jaja", "jajaja",
    }
)


def format_norag_prompt(turns: list[tuple[str, str]], intent: str = "") -> str:
    """Serialize turns and intent into the Step 9 NO-RAG <CONTEXT>/<INTENT>/<REPLY> format."""
    body = "".join(f"<{role}>\n{text}\n" for role, text in turns)
    return f"<CONTEXT>\n{body}\n<INTENT>\n{intent}\n<REPLY>\n"


def _norm_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _is_pure_laugh_span(text: str) -> bool:
    stripped = re.sub(r"[\s,!.?]+", "", text.lower())
    return bool(stripped) and set(stripped) <= {"h", "a", "j", "e", "i"}


def detect_failures(reply: str, last_contact: str, stopped_on_eos: bool) -> dict[str, bool]:
    """Run deterministic hard-failure checks on a generated reply."""
    cap_hit = not stopped_on_eos
    empty_reply = not reply.strip()

    # 1. Repetition loop detection
    repetition_loop = False
    reply_words = _norm_words(reply)
    if len(reply_words) >= 9:
        trigrams = Counter(
            tuple(reply_words[i : i + 3]) for i in range(len(reply_words) - 2)
        )
        for tg, cnt in trigrams.items():
            if cnt >= 3 and not all(LAUGH_WORD_RE.match(w) for w in tg):
                repetition_loop = True
                break

    if not repetition_loop:
        bubbles = [
            re.sub(r"\s+", " ", line.strip().lower())
            for line in reply.splitlines()
            if line.strip()
        ]
        bubble_counts = Counter(b for b in bubbles if len(_norm_words(b)) >= 2)
        if any(cnt >= 2 for cnt in bubble_counts.values()):
            repetition_loop = True

    if not repetition_loop:
        norm_chars = re.sub(r"\s+", " ", reply.strip().lower())
        if len(norm_chars) >= 36:
            checked: set[str] = set()
            for i in range(len(norm_chars) - 11):
                sub = norm_chars[i : i + 12]
                if sub in checked or _is_pure_laugh_span(sub):
                    continue
                checked.add(sub)
                if norm_chars.count(sub) >= 3:
                    repetition_loop = True
                    break

    # 2. Prompt echo detection
    prompt_echo = False
    contact_words = _norm_words(last_contact)
    if len(reply_words) >= 4 and contact_words:
        if len(contact_words) >= 5 and len(reply_words) >= 5:
            c5 = {tuple(contact_words[i : i + 5]) for i in range(len(contact_words) - 4)}
            r5 = {tuple(reply_words[i : i + 5]) for i in range(len(reply_words) - 4)}
            if c5 & r5:
                prompt_echo = True
        if not prompt_echo and len(reply_words) <= len(contact_words) + 2:
            r_content = {w for w in reply_words if w not in ES_STOPWORDS}
            c_content = {w for w in contact_words if w not in ES_STOPWORDS}
            if len(r_content) >= 2 and len(c_content) >= 2:
                jaccard = len(r_content & c_content) / len(r_content | c_content)
                if jaccard >= 0.65:
                    prompt_echo = True

    assistant_leak = bool(ASSISTANT_LEAK_RE.search(reply))
    tag_leak = bool(TAG_LEAK_RE.search(reply))

    any_hard_failure = (
        cap_hit
        or empty_reply
        or repetition_loop
        or prompt_echo
        or assistant_leak
        or tag_leak
    )
    return {
        "cap_hit": cap_hit,
        "empty_reply": empty_reply,
        "repetition_loop": repetition_loop,
        "prompt_echo": prompt_echo,
        "assistant_leak": assistant_leak,
        "tag_leak": tag_leak,
        "any_hard_failure": any_hard_failure,
    }


def _reference_bubble_dist(voice_ref: dict[str, Any]) -> np.ndarray:
    hist = voice_ref["reply_bubble_count_histogram"]
    b1 = float(hist.get("1", 0))
    b2 = float(hist.get("2", 0))
    b3 = float(hist.get("3", 0))
    b4 = float(hist.get("4", 0))
    b5p = sum(float(v) for k, v in hist.items() if int(k) >= 5)
    vec = np.array([b1, b2, b3, b4, b5p], dtype=np.float64)
    total = vec.sum()
    return vec / total if total > 0 else np.ones(5, dtype=np.float64) / 5.0


def compute_stylometrics(
    replies: list[str],
    voice_ref: dict[str, Any],
    wa_dev_word_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Compute stylometric summary and distance vs. Kenji's measured voice profile."""
    non_empty = [r for r in replies if r.strip()]
    n_total = len(replies)
    n = len(non_empty)

    word_counts = [len(r.split()) for r in non_empty]
    bubble_counts = [len([ln for ln in r.splitlines() if ln.strip()]) for r in non_empty]

    bucket_counts = [0, 0, 0, 0, 0]
    for nb in bubble_counts:
        idx = min(max(nb, 1), 5) - 1
        bucket_counts[idx] += 1
    gen_dist = (
        np.array(bucket_counts, dtype=np.float64) / n
        if n > 0
        else np.zeros(5, dtype=np.float64)
    )
    ref_dist = _reference_bubble_dist(voice_ref)
    js_bubble = float(jensenshannon(gen_dist, ref_dist, base=2.0)) if n > 0 else 1.0

    ks_words = None
    if wa_dev_word_counts:
        all_word_counts = [len(r.split()) for r in replies]
        ks_words = float(ks_2samp(all_word_counts, wa_dev_word_counts).statistic)

    starts_lower = sum(1 for r in non_empty if r.lstrip()[0].islower()) / n if n else 0.0
    ends_period = sum(1 for r in non_empty if r.rstrip().endswith(".")) / n if n else 0.0
    emoji_rate = sum(1 for r in non_empty if EMOJI_RE.search(r)) / n if n else 0.0

    q_replies = [r for r in non_empty if "?" in r]
    omits_open_qmark = (
        sum(1 for r in q_replies if "¿" not in r) / len(q_replies) if q_replies else None
    )
    ex_replies = [r for r in non_empty if "!" in r]
    omits_open_exclaim = (
        sum(1 for r in ex_replies if "¡" not in r) / len(ex_replies) if ex_replies else None
    )

    haha_count = 0
    jaja_count = 0
    marker_replies = 0
    for r in non_empty:
        lower = r.lower()
        for tok in LAUGH_RE.findall(lower):
            if tok.startswith("h"):
                haha_count += 1
            else:
                jaja_count += 1
        if any(pat.search(lower) for pat in LEXICAL_MARKER_RES):
            marker_replies += 1

    haha_share = (
        haha_count / (haha_count + jaja_count) if (haha_count + jaja_count) > 0 else None
    )

    ref_rates = voice_ref["rates"]
    rate_diffs = [
        abs(ends_period - ref_rates["ends_with_period_rate"]),
        abs(emoji_rate - ref_rates["has_emoji_rate"]),
        abs(starts_lower - ref_rates["starts_lowercase_rate"]),
    ]
    if omits_open_qmark is not None:
        rate_diffs.append(abs(omits_open_qmark - ref_rates["omits_opening_qmark_rate"]))
    style_mae = float(sum(rate_diffs) / len(rate_diffs))

    return {
        "n_replies": n_total,
        "n_non_empty": n,
        "mean_words": float(np.mean(word_counts)) if word_counts else 0.0,
        "median_words": float(np.median(word_counts)) if word_counts else 0.0,
        "p90_words": float(np.percentile(word_counts, 90)) if word_counts else 0.0,
        "mean_bubbles": float(np.mean(bubble_counts)) if bubble_counts else 0.0,
        "bubble_dist_1_to_5plus": [round(float(x), 4) for x in gen_dist],
        "ends_with_period_rate": round(ends_period, 4),
        "omits_open_qmark_rate": round(omits_open_qmark, 4) if omits_open_qmark is not None else None,
        "qmark_count": len(q_replies),
        "omits_open_exclaim_rate": round(omits_open_exclaim, 4) if omits_open_exclaim is not None else None,
        "exclaim_count": len(ex_replies),
        "emoji_rate": round(emoji_rate, 4),
        "starts_lowercase_rate": round(starts_lower, 4),
        "haha_count": haha_count,
        "jaja_count": jaja_count,
        "haha_share": round(haha_share, 4) if haha_share is not None else None,
        "mexican_marker_rate": round(marker_replies / n, 4) if n else 0.0,
        "js_bubble_dist": round(js_bubble, 4),
        "ks_word_count": round(ks_words, 4) if ks_words is not None else None,
        "stylometric_rate_mae": round(style_mae, 4),
    }


def clustered_bootstrap_ci(
    item_scores: dict[str, list[float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute mean and prompt-clustered 95% bootstrap confidence interval."""
    valid = {k: [float(v) for v in vals] for k, vals in item_scores.items() if vals}
    keys = sorted(valid)
    if not keys:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_clusters": 0, "n_obs": 0}
    all_obs = [v for k in keys for v in valid[k]]
    obs_mean = float(np.mean(all_obs))
    if len(keys) == 1:
        return {
            "mean": round(obs_mean, 4),
            "ci95_low": round(obs_mean, 4),
            "ci95_high": round(obs_mean, 4),
            "n_clusters": 1,
            "n_obs": len(all_obs),
        }
    rng = np.random.default_rng(seed)
    cluster_arrays = [np.asarray(valid[k], dtype=np.float64) for k in keys]
    cluster_sums = np.array([arr.sum() for arr in cluster_arrays], dtype=np.float64)
    cluster_lens = np.array([len(arr) for arr in cluster_arrays], dtype=np.float64)
    n_k = len(keys)
    idx = rng.integers(0, n_k, size=(n_boot, n_k))
    boot_means = cluster_sums[idx].sum(axis=1) / cluster_lens[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(obs_mean, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_clusters": n_k,
        "n_obs": len(all_obs),
    }


class ModernDecoderRunner:
    """Adapter for loading and sampling from a local ModernDecoder checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Path,
        tokenizer_path: Path,
        device: str = "mps",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        cfg_dict = json.loads(Path(config_path).read_text(encoding="utf-8"))["model"]
        self.arch = ModernDecoderConfig(**cfg_dict)
        self.tok = ByteBPE.load(Path(tokenizer_path))

        blob = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if blob["model_config"] != self.arch.to_dict():
            raise ValueError(f"model_config mismatch in {self.checkpoint_path}")
        model = ModernDecoder(self.arch)
        model.load_state_dict(blob["model_state"], strict=True)
        del blob
        self.model = model.to(device=self.device, dtype=torch.float32).eval()

    @torch.inference_mode()
    def sample_reply(
        self,
        prompt_text: str,
        seed: int,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        """Generate one reply matching eval_step9_v3_blind decoding semantics."""
        ids = [BOS] + self.tok.encode(prompt_text)
        rng = np.random.default_rng(seed)
        gen: list[int] = []
        stop = "token_limit"
        use_bf16 = self.device.type in ("mps", "cuda")
        ctx = self.arch.context
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-ctx:]], device=self.device, dtype=torch.long)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model(x)
            scores = logits[0, -1, 1:].float().cpu().numpy().astype(np.float64)
            del logits, x
            if temperature <= 0:
                token = 1 + int(np.argmax(scores))
            else:
                scaled = scores / temperature
                probs = np.exp(scaled - scaled.max())
                probs /= probs.sum()
                order = np.argsort(probs)[::-1]
                cutoff = int(np.searchsorted(np.cumsum(probs[order]), top_p, side="left")) + 1
                keep = order[: max(1, cutoff)]
                weights = probs[keep]
                token = 1 + int(rng.choice(keep, p=weights / weights.sum()))
            if token == EOS:
                stop = "EOS"
                break
            gen.append(token)
            ids.append(token)
        raw = self.tok.decode(gen)
        bubbles = [line.strip() for line in raw.splitlines() if line.strip()]
        return {
            "reply": raw,
            "tokens": len(gen),
            "stopped_on_eos": stop == "EOS",
            "bubbles": len(bubbles),
        }

    @torch.inference_mode()
    def sample_replies_batch(
        self,
        prompt_text: str,
        seeds: list[int] | tuple[int, ...],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 128,
    ) -> list[dict[str, Any]]:
        """Sample multiple independent replies for one prompt using KV-cached decoding when within context."""
        if not seeds:
            return []
        prompt_ids = [BOS] + self.tok.encode(prompt_text)
        k = len(seeds)
        rngs = [np.random.default_rng(s) for s in seeds]
        gens: list[list[int]] = [[] for _ in range(k)]
        stopped = [False] * k
        use_bf16 = self.device.type in ("mps", "cuda")
        ctx = self.arch.context

        def _pick_token(scores: np.ndarray, rng: np.random.Generator) -> int:
            if temperature <= 0:
                return 1 + int(np.argmax(scores))
            scaled = scores / temperature
            probs = np.exp(scaled - scaled.max())
            probs /= probs.sum()
            order = np.argsort(probs)[::-1]
            cutoff = int(np.searchsorted(np.cumsum(probs[order]), top_p, side="left")) + 1
            keep = order[: max(1, cutoff)]
            weights = probs[keep]
            return 1 + int(rng.choice(keep, p=weights / weights.sum()))

        if max_new_tokens > 0 and len(prompt_ids) + max_new_tokens <= ctx:
            x0 = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits0, kv0 = self.model.forward_cached(x0)
            scores0 = logits0[0, -1, 1:].float().cpu().numpy().astype(np.float64)
            del logits0, x0
            past_kvs = [(k_t.repeat(k, 1, 1, 1), v_t.repeat(k, 1, 1, 1)) for k_t, v_t in kv0]
            del kv0
            next_tokens = [EOS] * k
            try:
                for step in range(max_new_tokens):
                    if step == 0:
                        scores_batch = None
                    else:
                        step_x = torch.tensor([[t] for t in next_tokens], device=self.device, dtype=torch.long)
                        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            logits, past_kvs = self.model.forward_cached(step_x, past_kvs=past_kvs)
                        scores_batch = logits[:, -1, 1:].float().cpu().numpy().astype(np.float64)
                        del logits, step_x
                    for i in range(k):
                        if stopped[i]:
                            next_tokens[i] = EOS
                            continue
                        scores = scores0 if step == 0 else scores_batch[i]
                        token = _pick_token(scores, rngs[i])
                        if token == EOS:
                            stopped[i] = True
                            next_tokens[i] = EOS
                        else:
                            gens[i].append(token)
                            next_tokens[i] = token
                    if all(stopped):
                        break
            finally:
                del past_kvs
        else:
            seqs = [list(prompt_ids) for _ in range(k)]
            for _ in range(max_new_tokens):
                x = torch.tensor([seq[-ctx:] for seq in seqs], device=self.device, dtype=torch.long)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = self.model(x)
                scores_batch = logits[:, -1, 1:].float().cpu().numpy().astype(np.float64)
                del logits, x
                for i in range(k):
                    if stopped[i]:
                        seqs[i].append(EOS)
                        continue
                    token = _pick_token(scores_batch[i], rngs[i])
                    if token == EOS:
                        stopped[i] = True
                        seqs[i].append(EOS)
                    else:
                        gens[i].append(token)
                        seqs[i].append(token)
                if all(stopped):
                    break

        out: list[dict[str, Any]] = []
        for gen, st in zip(gens, stopped):
            raw = self.tok.decode(gen)
            bubbles = [line.strip() for line in raw.splitlines() if line.strip()]
            out.append(
                {
                    "reply": raw,
                    "tokens": len(gen),
                    "stopped_on_eos": st,
                    "bubbles": len(bubbles),
                }
            )
        return out

    def close(self) -> None:
        """Release model weights and clear accelerator cache."""
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()
