"""Typed decision endpoints for Strata: POST /v1/systemone, POST /v1/decisions, POST /v1/decide, GET /v1/stats.

Built on the engine's exact FP64 full-vocab `LP` readout (`GEN 1 temperature=0 logprobs=0 allowed=...`),
shared-state prefix pinning (`pin=N` + `ckpt=0`), multimodal media reuse, live `conversation` cache hits,
order-invariant debiasing (AnyJev L0 cyclic rotations + zero-label priors + adaptive wave budget, and NInfer
Runoff), and dialect-aware adaptive CoT escalation bounded by a thread-safe sliding-window budget.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import threading
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from serve.frontend import IMAGE_PARTS, images_of, openai_to_messages
from serve.server_parts.base import IMAGE_PAD, VISION_START, write_temporary
from serve.server_parts.core import Detokenizer


SYSTEM_PROMPT = (
    "You are a decision function. Given a state and a question, reply with only the exact answer label. "
    "Output nothing else."
)
COT_SYSTEM_PROMPT = (
    "You are a careful decision function. Think briefly through the state and question inside your thinking block, "
    "then output only the exact answer label."
)
MAX_QUESTIONS = 200
MAX_CHOICE_OPTIONS = 255
MIN_CHOICE_OPTIONS = 2
MAX_SCORE_LEVELS = 10
CONTENT_FREE_PROBES = ("N/A", "", "[MASK]")
ALLOWED_ENCODINGS = frozenset({"", "identity", "gzip", "x-gzip", "deflate", "zstd"})


class DecisionHTTPError(Exception):
    """Structured HTTP error raised during decision parsing or execution."""

    def __init__(self, status: int, message: str, *, code: str | None = None, err_type: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.err_type = err_type or (
            "not_implemented" if status == 501 else
            "unsupported_media_type" if status == 415 else
            "request_too_large" if status == 413 else
            "invalid_request_error" if status < 500 else "server_error"
        )

    def to_body(self) -> dict:
        err: dict[str, Any] = {"type": self.err_type, "message": self.message}
        if self.code:
            err["code"] = self.code
        return {"error": err}


def decode_content_encoding(raw: bytes, header: str | None, limit: int) -> bytes:
    """Decode a single Content-Encoding (gzip/x-gzip/deflate/zstd) with a strict output byte bound."""
    if not header:
        return raw
    parts = [p.strip().lower() for p in header.split(",") if p.strip()]
    if not parts or parts == ["identity"]:
        return raw
    if len(parts) > 1:
        raise DecisionHTTPError(415, f"stacked Content-Encoding is not supported: {header!r}")
    enc = parts[0]
    if enc not in ALLOWED_ENCODINGS:
        raise DecisionHTTPError(415, f"unsupported Content-Encoding: {enc!r}")
    if enc in ("", "identity"):
        return raw
    try:
        if enc in ("gzip", "x-gzip"):
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = decomp.decompress(raw, limit + 1)
            if len(out) > limit:
                raise DecisionHTTPError(413, f"decoded request body exceeds {limit >> 20} MiB")
            tail = decomp.flush(limit + 1 - len(out))
            out += tail
            if len(out) > limit or decomp.unconsumed_tail:
                raise DecisionHTTPError(413, f"decoded request body exceeds {limit >> 20} MiB")
            if not decomp.eof:
                raise DecisionHTTPError(400, "incomplete gzip request body")
            return out
        if enc == "deflate":
            for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
                try:
                    decomp = zlib.decompressobj(wbits)
                    out = decomp.decompress(raw, limit + 1)
                    if len(out) > limit:
                        raise DecisionHTTPError(413, f"decoded request body exceeds {limit >> 20} MiB")
                    out += decomp.flush(limit + 1 - len(out))
                    if len(out) > limit or decomp.unconsumed_tail:
                        raise DecisionHTTPError(413, f"decoded request body exceeds {limit >> 20} MiB")
                    if not decomp.eof:
                        raise DecisionHTTPError(400, "incomplete deflate request body")
                    return out
                except zlib.error:
                    if wbits == -zlib.MAX_WBITS:
                        raise
            raise DecisionHTTPError(400, "invalid deflate request body")
        if enc == "zstd":
            try:
                import zstandard as zstd
            except ImportError:
                raise DecisionHTTPError(415, "zstd Content-Encoding requires the zstandard package") from None
            dctx = zstd.ZstdDecompressor()
            chunks: list[bytes] = []
            total = 0
            with dctx.stream_reader(raw) as reader:
                while True:
                    piece = reader.read(65536)
                    if not piece:
                        break
                    total += len(piece)
                    if total > limit:
                        raise DecisionHTTPError(413, f"decoded request body exceeds {limit >> 20} MiB")
                    chunks.append(piece)
            return b"".join(chunks)
    except DecisionHTTPError:
        raise
    except Exception as e:  # noqa: BLE001
        raise DecisionHTTPError(400, f"invalid {enc} request body: {e}") from None
    return raw


class DecisionCoTBudget:
    """Thread-safe sliding-window CoT escalation budget (AnyJev Tacit semantics).

    Slots are reserved under `_lock` BEFORE launching CoT generation so concurrent callers cannot
    overshoot `max_cot_share`, and quiet periods cannot bank budget beyond `cot_window`.
    """

    def __init__(self, max_cot_share: float = 0.2, cot_window: int = 1000):
        self.max_cot_share = float(max_cot_share)
        self.cot_window = max(0, int(cot_window))
        self._lock = threading.Lock()
        self._decisions = 0
        self._escalated = 0
        self._window: collections.deque[bool] = collections.deque(
            maxlen=self.cot_window if self.cot_window > 0 else None
        )

    def _window_allows_locked(self, extra_decision: int) -> bool:
        if self.max_cot_share < 0.0:
            return True
        if self.max_cot_share == 0.0:
            return False
        if self.cot_window > 0:
            win_len = min(self.cot_window, len(self._window) + extra_decision)
            if extra_decision and len(self._window) == self.cot_window:
                # Evict oldest entry when checking capacity for the incoming decision
                cur_esc = sum(1 for x in self._window if x) - (1 if self._window[0] else 0)
            else:
                cur_esc = sum(1 for x in self._window if x)
            cap = math.ceil(self.max_cot_share * win_len - 1e-9)
            return (cur_esc + 1) <= cap
        total = self._decisions + extra_decision
        cap = math.ceil(self.max_cot_share * total - 1e-9)
        return (self._escalated + 1) <= cap

    def record_one_forward(self) -> None:
        with self._lock:
            self._decisions += 1
            if self.cot_window > 0:
                self._window.append(False)

    def try_reserve_escalation(self) -> bool:
        """Atomically record a decision as escalated if within budget, else record as one-forward."""
        with self._lock:
            allowed = self._window_allows_locked(extra_decision=1)
            self._decisions += 1
            if allowed:
                self._escalated += 1
                if self.cot_window > 0:
                    self._window.append(True)
                return True
            if self.cot_window > 0:
                self._window.append(False)
            return False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cot_share = (self._escalated / self._decisions) if self._decisions > 0 else 0.0
            win_share = (
                (sum(1 for x in self._window if x) / len(self._window))
                if (self.cot_window > 0 and self._window) else None
            )
            return {
                "decisions": self._decisions,
                "escalated": self._escalated,
                "cot_share": round(cot_share, 6),
                "window_cot_share": round(win_share, 6) if win_share is not None else None,
            }


@dataclass(frozen=True)
class ReadoutResult:
    argmax_id: int
    argmax_lp: float
    cand_lps: dict[int, float]
    prompt_tokens: int
    cached_tokens: int
    readout_mode: str = "exact"


class BranchMemo:
    """Bounded thread-safe LRU cache for exact zero-decode decision readouts."""

    def __init__(self, max_entries: int = 8192):
        self.max_entries = max(0, int(max_entries))
        self._lock = threading.Lock()
        self._store: collections.OrderedDict[bytes, ReadoutResult] = collections.OrderedDict()

    @staticmethod
    def make_key(engine_gen: int, prompt_ids: list[int], allowed: list[int], img_keys: tuple[str, ...]) -> bytes:
        h = hashlib.sha256()
        h.update(f"g={engine_gen}|a={','.join(str(x) for x in allowed)}|i={','.join(img_keys)}|p=".encode("utf-8"))
        h.update(",".join(str(x) for x in prompt_ids).encode("ascii"))
        return h.digest()

    def get(self, key: bytes) -> ReadoutResult | None:
        if self.max_entries <= 0:
            return None
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: bytes, val: ReadoutResult) -> None:
        if self.max_entries <= 0:
            return
        with self._lock:
            self._store[key] = val
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


# ---------------------------------------------------------------------------- math helpers


def _logsumexp(vals: list[float]) -> float:
    if not vals:
        return -math.inf
    mx = max(vals)
    if not math.isfinite(mx):
        return mx
    return mx + math.log(sum(math.exp(v - mx) for v in vals))


def _softmax(logps: list[float]) -> list[float]:
    if not logps:
        return []
    lse = _logsumexp(logps)
    if not math.isfinite(lse):
        n = len(logps)
        return [1.0 / n] * n
    probs = [math.exp(v - lse) for v in logps]
    s = sum(probs)
    return [p / s for p in probs] if s > 0 else [1.0 / len(logps)] * len(logps)


def _margin_prob(probs: list[float]) -> float:
    if len(probs) <= 1:
        return 1.0
    s = sorted(probs, reverse=True)
    return max(0.0, s[0] - s[1])


def _margin_log(logps: list[float]) -> float:
    if len(logps) <= 1:
        return math.inf
    s = sorted(logps, reverse=True)
    return s[0] - s[1]


def spread_order(k: int) -> list[int]:
    """Van der Corput bit-reversal permutation on 0..k-1 (AnyJev adaptive shift order)."""
    if k <= 1:
        return [0] if k == 1 else []
    bits = (k - 1).bit_length()
    scored = []
    for i in range(k):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        scored.append((rev, i))
    scored.sort()
    return [i for _, i in scored]


# ---------------------------------------------------------------------------- codebook & dialect helpers


def _close_think_markers(svc) -> tuple[str, ...]:
    if getattr(svc, "nemochonk", False):
        return ("[/THINK]",)
    if getattr(svc, "hy4", False):
        return ("</think:opensource>",)
    if getattr(svc, "inkling", False):
        return ("<|end_message|>",)
    return ("</think>",)


def _close_think_text(svc) -> str:
    if getattr(svc, "nemochonk", False):
        return "\n[/THINK]"
    if getattr(svc, "hy4", False):
        return "\n</think:opensource>\n"
    if getattr(svc, "inkling", False):
        return "<|end_message|><|message_model|><|content_text|>"
    return "\n</think>\n\n"


def _boundary_tail(prompt_text: str) -> str:
    """Short plain-text suffix after the last control tag for Jeffan BPE-merge validation."""
    if not prompt_text:
        return ""
    last = max(prompt_text.rfind(">"), prompt_text.rfind("]"))
    tail = prompt_text[last + 1:] if last >= 0 else prompt_text[-16:]
    return tail[-16:]


def _single_token_id(tok, label: str, boundary_tail: str = "") -> int | None:
    ids = tok.encode(label, parse_special=False)
    if len(ids) != 1:
        return None
    if boundary_tail:
        base = tok.encode(boundary_tail, parse_special=False)
        joined = tok.encode(boundary_tail + label, parse_special=False)
        if joined != base + ids:
            return None
    return int(ids[0])


@dataclass
class LabelScheme:
    labels: list[str]
    # Single-level: token_groups[i] = list of equivalent single-token IDs for option i (e.g. ["yes", "Yes"]).
    token_groups: list[list[int]] | None = None
    # Multi-level trie: each option i maps to a tuple of token IDs (len >= 2).
    trie_paths: list[tuple[int, ...]] | None = None
    prompt_hint: str = ""


def build_choice_scheme(tok, n_options: int, boundary_tail: str = "") -> LabelScheme:
    if n_options < MIN_CHOICE_OPTIONS or n_options > MAX_CHOICE_OPTIONS:
        raise DecisionHTTPError(400, f"choice requires {MIN_CHOICE_OPTIONS}..{MAX_CHOICE_OPTIONS} options, got {n_options}")
    if n_options <= 26:
        letters = [chr(ord("A") + i) for i in range(n_options)]
        groups: list[list[int]] = []
        for ch in letters:
            tid = _single_token_id(tok, ch, boundary_tail)
            if tid is None:
                raise DecisionHTTPError(400, f"tokenizer cannot represent label {ch!r} cleanly as one token")
            groups.append([tid])
        return LabelScheme(labels=letters, token_groups=groups, prompt_hint="Reply with only the option letter.")

    # Wide choices (27..255): check whether digits 0..9 stay unmerged; if not, fall back to A0..Z9 (<=260) or AA..ZZ.
    digit_ids = [_single_token_id(tok, str(d), boundary_tail) for d in range(10)]
    digits_ok = all(x is not None for x in digit_ids)
    digits_unmerged = (
        digits_ok
        and tok.encode("00", parse_special=False) == [digit_ids[0], digit_ids[0]]
        and tok.encode("12", parse_special=False) == [digit_ids[1], digit_ids[2]]
    )
    if digits_unmerged:
        width = 2 if n_options <= 100 else 3
        labels = [f"{i:0{width}d}" for i in range(n_options)]
        paths = [tuple(int(digit_ids[int(c)]) for c in lab) for lab in labels]
        return LabelScheme(labels=labels, trie_paths=paths, prompt_hint="Reply with only the option code.")

    # Automatic 2-level A0..Z9 fallback for digit-grouping tokenizers (e.g. Tekken v15 / Mistral5 / Inkling2 / Muse).
    letter_ids = [_single_token_id(tok, chr(ord("A") + i), boundary_tail) for i in range(26)]
    if all(x is not None for x in letter_ids) and digits_ok:
        a0_ok = tok.encode("A0", parse_special=False) == [letter_ids[0], digit_ids[0]]
        if a0_ok:
            labels = []
            paths = []
            for i in range(n_options):
                li, di = divmod(i, 10)
                labels.append(f"{chr(ord('A') + li)}{di}")
                paths.append((int(letter_ids[li]), int(digit_ids[di])))
            return LabelScheme(labels=labels, trie_paths=paths, prompt_hint="Reply with only the two-character option code.")

    # Final fallback: 2-letter AA..ZZ trie (up to 676 options).
    if all(x is not None for x in letter_ids):
        labels = []
        paths = []
        for i in range(n_options):
            a, b = divmod(i, 26)
            labels.append(f"{chr(ord('A') + a)}{chr(ord('A') + b)}")
            paths.append((int(letter_ids[a]), int(letter_ids[b])))
        return LabelScheme(labels=labels, trie_paths=paths, prompt_hint="Reply with only the two-letter option code.")

    raise DecisionHTTPError(400, f"tokenizer cannot represent {n_options} distinct option labels cleanly")


def build_noul_scheme(tok, boundary_tail: str = "") -> LabelScheme:
    yes_ids = []
    for word in ("yes", "Yes"):
        tid = _single_token_id(tok, word, boundary_tail)
        if tid is not None and tid not in yes_ids:
            yes_ids.append(tid)
    no_ids = []
    for word in ("no", "No"):
        tid = _single_token_id(tok, word, boundary_tail)
        if tid is not None and tid not in no_ids:
            no_ids.append(tid)
    if yes_ids and no_ids:
        # Order: [false, true] so index 0=false/no, 1=true/yes
        return LabelScheme(labels=["no", "yes"], token_groups=[no_ids, yes_ids], prompt_hint="Answer yes or no only.")

    # Fallback for byte-level test tokenizers where "yes"/"no" are multi-token.
    y_ids = [tid for w in ("Y", "y") if (tid := _single_token_id(tok, w, boundary_tail)) is not None]
    n_ids = [tid for w in ("N", "n") if (tid := _single_token_id(tok, w, boundary_tail)) is not None]
    y_ids = list(dict.fromkeys(y_ids))
    n_ids = list(dict.fromkeys(n_ids))
    if y_ids and n_ids:
        return LabelScheme(labels=["N", "Y"], token_groups=[n_ids, y_ids], prompt_hint="Answer Y or N only.")
    raise DecisionHTTPError(400, "tokenizer cannot represent yes/no labels cleanly as single tokens")


def build_score_scheme(tok, n_levels: int, *, first_level: int = 0, boundary_tail: str = "") -> tuple[LabelScheme, list[int]]:
    if n_levels < 1 or n_levels > MAX_SCORE_LEVELS:
        raise DecisionHTTPError(400, f"score requires 1..{MAX_SCORE_LEVELS} levels, got {n_levels}")
    values = [first_level + i for i in range(n_levels)]
    str_vals = [str(v) for v in values]
    groups: list[list[int]] = []
    all_single = True
    for sv in str_vals:
        tid = _single_token_id(tok, sv, boundary_tail)
        if tid is None:
            all_single = False
            break
        groups.append([tid])
    if all_single:
        return (
            LabelScheme(labels=str_vals, token_groups=groups, prompt_hint="Reply with only the level number."),
            values,
        )
    # Fallback when first_level=1 and n_levels=10 ("10" is 2 tokens): label 0..9 in prompt, return 1..10 values.
    fallback_labels = [str(i) for i in range(n_levels)]
    fb_groups = []
    for sv in fallback_labels:
        tid = _single_token_id(tok, sv, boundary_tail)
        if tid is None:
            raise DecisionHTTPError(400, f"tokenizer cannot represent score label {sv!r} as one token")
        fb_groups.append([tid])
    return (
        LabelScheme(labels=fallback_labels, token_groups=fb_groups, prompt_hint="Reply with only the level number."),
        values,
    )


# ---------------------------------------------------------------------------- media & state normalization


@dataclass
class PreparedMedia:
    """Request-scoped media prepared once and reused across every question/shift readout."""
    sources: list[str] = field(default_factory=list)
    # In-process vision engines (ncx / hy4 / ling32 / inkling)
    inproc_paths: list[str] = field(default_factory=list)
    is_inkling: bool = False
    # Sidecar Vision encoder (core strata GENI)
    emb_path: Path | None = None
    img_keys: list[str] = field(default_factory=list)
    token_counts: list[int] = field(default_factory=list)
    content_hashes: list[str] = field(default_factory=list)

    def cache_tuple(self) -> tuple[str, ...]:
        if self.img_keys:
            return tuple(self.img_keys)
        return tuple(self.content_hashes)

    def cleanup(self) -> None:
        if self.emb_path is not None:
            try:
                Path(self.emb_path).unlink(missing_ok=True)
            except OSError:
                pass
            self.emb_path = None
        for p in self.inproc_paths:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        self.inproc_paths = []


def _extract_image_source(item: Any) -> str:
    if isinstance(item, str):
        if not item:
            raise DecisionHTTPError(400, "empty image source")
        if item.startswith("data:audio/"):
            raise DecisionHTTPError(501, "audio inputs are not supported")
        if item.startswith("data:video/"):
            raise DecisionHTTPError(501, "video inputs are not supported")
        return item
    if isinstance(item, dict):
        if item.get("file_id") is not None:
            raise DecisionHTTPError(400, "input_image.file_id is not supported")
        t = item.get("type")
        if t in ("input_audio", "audio"):
            raise DecisionHTTPError(501, "audio inputs are not supported")
        if t in ("input_video", "video", "video_url"):
            raise DecisionHTTPError(501, "video inputs are not supported")
        if "image_url" in item:
            iu = item["image_url"]
            url = iu.get("url") if isinstance(iu, dict) else iu
            if not isinstance(url, str) or not url:
                raise DecisionHTTPError(400, "image_url must be a non-empty string or {url: ...}")
            return _extract_image_source(url)
        if "url" in item and isinstance(item["url"], str):
            return _extract_image_source(item["url"])
        if "source" in item and isinstance(item["source"], dict):
            src = item["source"]
            if src.get("type") == "base64" and isinstance(src.get("data"), str):
                mt = src.get("media_type", "image/png")
                return _extract_image_source(f"data:{mt};base64,{src['data']}")
    raise DecisionHTTPError(400, "invalid image source entry")


def _render_state_and_images(state: Any, files: Any, images: Any) -> tuple[str, list[str]]:
    media: list[str] = []
    for label, arr in (("files", files), ("images", images)):
        if arr is None:
            continue
        if not isinstance(arr, list):
            raise DecisionHTTPError(400, f"{label} must be an array of image sources")
        for item in arr:
            media.append(_extract_image_source(item))

    if state is None:
        return "", media
    if isinstance(state, str):
        return state, media

    # Chat-message list or {"messages": [...]} state: extract any image_url parts and keep text.
    chat_msgs = None
    if isinstance(state, list) and state and all(isinstance(m, dict) and "role" in m for m in state):
        chat_msgs = state
    elif isinstance(state, dict) and isinstance(state.get("messages"), list) and set(state.keys()) <= {"messages"}:
        chat_msgs = state["messages"]

    if chat_msgs is not None:
        lines: list[str] = []
        for m in chat_msgs:
            role = str(m.get("role", "user"))
            content = m.get("content")
            if isinstance(content, str):
                lines.append(f"{role}: {content}")
            elif isinstance(content, list):
                tparts: list[str] = []
                for p in content:
                    if isinstance(p, dict):
                        pt = p.get("type")
                        if pt in ("text", "input_text"):
                            tparts.append(str(p.get("text") or ""))
                        elif pt in IMAGE_PARTS:
                            media.append(_extract_image_source(p))
                        elif pt in ("input_audio", "audio"):
                            raise DecisionHTTPError(501, "audio inputs are not supported")
                        elif pt in ("input_video", "video", "video_url"):
                            raise DecisionHTTPError(501, "video inputs are not supported")
                        else:
                            raise DecisionHTTPError(400, f"unsupported state content part type: {pt!r}")
                    elif isinstance(p, str):
                        tparts.append(p)
                lines.append(f"{role}: {''.join(tparts)}")
            elif content is None:
                lines.append(f"{role}:")
            else:
                lines.append(f"{role}: {json.dumps(content, separators=(',', ':'), ensure_ascii=False)}")
        return "\n".join(lines), media

    # Arbitrary JSON object or list
    return json.dumps(state, separators=(",", ":"), ensure_ascii=False), media


def _prepare_media_once(svc, sources: list[str], cancel, no_local_images_fn=None) -> PreparedMedia:
    pm = PreparedMedia(sources=list(sources))
    if not sources:
        return pm
    if no_local_images_fn is not None:
        fake_msgs = [{"role": "user", "content": [{"type": "image", "source": s} for s in sources]}]
        try:
            no_local_images_fn(fake_msgs)
        except ValueError as e:
            raise DecisionHTTPError(400, str(e)) from None
    if not svc.has_vision():
        raise DecisionHTTPError(501, "images require a model started with vision enabled")
    if svc.offline and any(s.startswith(("http://", "https://")) for s in sources):
        raise DecisionHTTPError(400, "offline mode cannot download an image URL; send a data: image instead")

    from serve import hy4_kind, inkling_kind, ling32_kind, nemochonk_kind
    from serve.server import Vision, combined_embeddings_path

    # In-process vision engines (NemoChonk ncx / Hy4 / Ling32 / Inkling)
    if svc.hy4 or svc.inkling or getattr(svc, "ling32", False) or getattr(svc, "nemochonk", False):
        kind_mod = (
            inkling_kind if svc.inkling else
            ling32_kind if getattr(svc, "ling32", False) else
            nemochonk_kind if getattr(svc, "nemochonk", False) else
            hy4_kind
        )
        if (getattr(svc.engine, "info", None) or {}).get("images") != 1:
            raise DecisionHTTPError(501, kind_mod.NO_IMAGES_REPLY)
        raw_hashes: list[str] = []

        def load_src(s: str) -> bytes:
            return Vision.download(s) if s.startswith(("http://", "https://")) else Vision.load(s)

        def normalize_and_hash(data: bytes) -> bytes:
            norm = Vision.normalize(data)
            raw_hashes.append(hashlib.sha256(norm).hexdigest()[:16])
            return norm

        try:
            pm.inproc_paths = kind_mod.write_images(sources, load_src, normalize_and_hash, cancel)
        except ValueError as e:
            raise DecisionHTTPError(400, str(e)) from None
        pm.is_inkling = bool(svc.inkling)
        pm.content_hashes = raw_hashes
        return pm

    # Sidecar Vision encoder (core strata GENI)
    if svc.vision is None:
        raise DecisionHTTPError(501, "this server was started without the vision encoder")
    try:
        fetched = [Vision.download(s) if s.startswith(("http://", "https://")) else s for s in sources]
    except ValueError as e:
        raise DecisionHTTPError(400, str(e)) from None

    with svc._turn(cancel), (svc.vision.batch() if hasattr(svc.vision, "batch") else _nullctx()):
        if not (hasattr(svc.vision, "all_cached") and svc.vision.all_cached(fetched)):
            svc._vision_up()
        encoded = (
            svc.vision.encode_all(fetched, cancel)
            if hasattr(svc.vision, "encode_all")
            else [svc.vision.encode(src) for src in fetched]
        )
    combined = combined_embeddings_path(svc.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
    pm.emb_path = combined
    pm.img_keys = [Path(p).stem[:16] for p, _ in encoded]
    pm.token_counts = [int(n_tok) for _, n_tok in encoded]
    write_temporary(combined, [p for p, _ in encoded])
    return pm


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _expand_sidecar_image_pads(svc, ids: list[int], token_counts: list[int]) -> list[int]:
    if not token_counts:
        return ids
    pad = svc.tok.encode(IMAGE_PAD, parse_special=True)[0]
    start = svc.tok.encode(VISION_START, parse_special=True)[0]
    literal = svc.tok.encode(IMAGE_PAD, parse_special=False)
    out: list[int] = []
    k = 0
    for j, t in enumerate(ids):
        if t == pad and j > 0 and ids[j - 1] == start:
            if k == len(token_counts):
                raise DecisionHTTPError(400, "the prompt and its images do not match")
            out.extend([pad] * token_counts[k])
            k += 1
        elif t == pad:
            out.extend(literal)
        else:
            out.append(t)
    if k != len(token_counts):
        raise DecisionHTTPError(400, "the prompt and its images do not match")
    return out


# ---------------------------------------------------------------------------- engine readout & CoT runner


def _check_engine_supports_readout(svc) -> None:
    """Verify the loaded engine supports exact LP readout (core strata, ncx with logprobs=1, MockEngine)."""
    from serve.server import MockEngine, refuse_for_split
    if isinstance(svc.engine, MockEngine):
        return
    try:
        refuse_for_split(svc.engine, {"logprobs": True, "top_logprobs": 0})
    except ValueError as e:
        raise DecisionHTTPError(400, str(e)) from None


def _lcp_len(lists: list[list[int]]) -> int:
    if len(lists) < 2:
        return 0
    lim = min(len(x) for x in lists) - 1  # leave >= 1 token to forward
    if lim <= 0:
        return 0
    first = lists[0]
    n = 0
    while n < lim:
        v = first[n]
        if any(x[n] != v for x in lists[1:]):
            break
        n += 1
    return n


@dataclass
class DecisionConfig:
    layout: str = "state_first"
    debias: str = "none"  # "none" | "l0" | "runoff"
    canonical_order: bool = False
    max_permutations: int | None = None
    combine: str = "logmean"  # "logmean" | "mean"
    prior: str = "none"  # "none" | "content_free" | "batch"
    prior_strength: float | None = None
    min_prior_n: int = 8
    adaptive_shifts: bool = False
    adaptive_min_shifts: int = 2
    adaptive_wave: int = 2
    adaptive_margin: float = 8.5
    recheck_margin: float = 0.0
    reasoning_margin: float = 0.0
    reasoning_budget: int = 1024
    thinking_mode: str = "skip"  # "skip" | "low"
    reasoning_effort: str | None = None
    # AnyJev /v1/decide specific escalation settings
    adaptive_cot: bool = False
    tau: float = 0.5
    cot_temp: float = 0.0
    cot_top_p: float = 1.0
    cot_top_k: int = 0
    append_answer_cue: bool = False


class DecisionRunner:
    """Executes decision reads against a Strata Service with prefix pinning, memoization, and CoT."""

    def __init__(self, svc, media: PreparedMedia, conv_messages: list[dict], conv_tools: list[dict] | None,
                 conv_kwargs: dict, cfg: DecisionConfig, cancel):
        self.svc = svc
        self.media = media
        self.conv_messages = conv_messages
        self.conv_tools = conv_tools
        self.conv_kwargs = dict(conv_kwargs)
        self.cfg = cfg
        self.cancel = cancel
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.pin_tokens = 0  # set once a multi-read batch computes its shared LCP

    def _fast_kwargs(self) -> dict:
        kw = {k: v for k, v in self.conv_kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "thinking_mode")}
        if getattr(self.svc, "hy4", False):
            kw["reasoning_effort"] = "no_think"
        elif getattr(self.svc, "inkling", False):
            kw["reasoning_effort"] = "none"
            kw["enable_thinking"] = False
        else:
            kw["enable_thinking"] = False
        return kw

    def _cot_kwargs(self) -> dict:
        kw = {k: v for k, v in self.conv_kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "thinking_mode")}
        effort = self.cfg.reasoning_effort or "low"
        kw["enable_thinking"] = True
        if effort != "none":
            kw["reasoning_effort"] = effort
        return kw

    def _make_messages(self, user_text: str, *, include_media: bool = True, cot: bool = False) -> list[dict]:
        sys_text = COT_SYSTEM_PROMPT if cot else SYSTEM_PROMPT
        msgs: list[dict] = []
        if self.conv_messages:
            msgs.extend(self.conv_messages)
            # Keep conversation prefix bit-identical to chat; place decision guidance inside the new user turn.
            prefix_user = f"{sys_text}\n\n{user_text}"
        else:
            msgs.append({"role": "system", "content": sys_text})
            prefix_user = user_text

        if include_media and self.media.sources:
            parts: list[dict] = [{"type": "image", "source": s} for s in self.media.sources]
            parts.append({"type": "text", "text": prefix_user})
            msgs.append({"role": "user", "content": parts})
        else:
            msgs.append({"role": "user", "content": prefix_user})
        return msgs

    def encode_prompt(self, user_text: str, *, include_media: bool = True, cot: bool = False) -> tuple[list[int], str]:
        msgs = self._make_messages(user_text, include_media=include_media, cot=cot)
        kw = self._cot_kwargs() if cot else self._fast_kwargs()
        rendered = self.svc.render_prompt(msgs, self.conv_tools, kw)
        ids = self.svc.encode_prompt(msgs, self.conv_tools, kw, store=False)
        if include_media and self.media.token_counts:
            ids = _expand_sidecar_image_pads(self.svc, ids, self.media.token_counts)
        return ids, rendered

    def _validate_ctx(self, ids: list[int], extra: int = 1) -> None:
        ctx = self.svc.reported_ctx()
        if ctx > 0 and len(ids) + extra + 8 > ctx:
            raise DecisionHTTPError(
                400,
                f"decision prompt ({len(ids)} tokens) exceeds context window ({ctx})",
                code="context_length_exceeded",
            )

    def readout_ids(self, prompt_ids: list[int], allowed: list[int], *, use_media: bool = True,
                    bypass_memo: bool = False, pin_tokens: int | None = None,
                    save_ckpt: bool = False) -> ReadoutResult:
        self._validate_ctx(prompt_ids, extra=1)
        unique_allowed = list(dict.fromkeys(int(x) for x in allowed))
        n_vocab = len(getattr(self.svc.tok, "tokens", ())) or None
        if n_vocab:
            for tid in unique_allowed:
                if tid < 0 or tid >= n_vocab:
                    raise DecisionHTTPError(400, f"candidate token id {tid} is outside vocabulary (0..{n_vocab - 1})")

        engine_gen = int(getattr(self.svc.engine, "gen", 0) or 0)
        img_tuple = self.media.cache_tuple() if use_media else ()
        memo: BranchMemo | None = getattr(self.svc, "decision_memo", None)
        mkey = BranchMemo.make_key(engine_gen, prompt_ids, unique_allowed, img_tuple)
        if memo is not None and not bypass_memo:
            hit = memo.get(mkey)
            if hit is not None:
                self.input_tokens += hit.prompt_tokens
                self.cached_tokens += hit.prompt_tokens
                return hit

        sampling: dict[str, Any] = {
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 0,
            "allowed_token_ids": unique_allowed,
            "strata_checkpoint": bool(save_ckpt),
        }
        eff_pin = self.pin_tokens if pin_tokens is None else pin_tokens
        if eff_pin and 0 < eff_pin < len(prompt_ids) - 1:
            sampling["strata_prefix"] = {"tokens": int(eff_pin)}

        emb_path = None
        if use_media and self.media.sources:
            if self.media.emb_path is not None:
                emb_path = str(self.media.emb_path)
                if self.media.img_keys:
                    sampling["strata_img_keys"] = list(self.media.img_keys)
            elif self.media.inproc_paths:
                key = "strata_inkling_images" if self.media.is_inkling else "strata_hy4_images"
                sampling[key] = list(self.media.inproc_paths)

        argmax_tok, raw_lps, last_meta = self.svc.readout_raw(
            prompt_ids, unique_allowed, sampling, self.cancel, embeddings=emb_path
        )
        argmax_lp = raw_lps.get(argmax_tok, -math.inf)
        # Missing candidates (e.g., if a fallback engine only returned top-k) get exact floor
        readout_mode = "exact"
        cand_lps: dict[int, float] = {}
        finite_vals = [v for v in raw_lps.values() if math.isfinite(v)]
        floor_lp = min(finite_vals) if finite_vals else -50.0
        for tid in unique_allowed:
            if tid in raw_lps and math.isfinite(raw_lps[tid]):
                cand_lps[tid] = raw_lps[tid]
            else:
                cand_lps[tid] = floor_lp
                readout_mode = "top_k"

        reused = int((last_meta or {}).get("reused") or 0)
        actual_prompt = max(len(prompt_ids), int((last_meta or {}).get("prompt_tokens") or 0))
        res = ReadoutResult(
            argmax_id=argmax_tok,
            argmax_lp=argmax_lp,
            cand_lps=cand_lps,
            prompt_tokens=actual_prompt,
            cached_tokens=reused,
            readout_mode=readout_mode,
        )
        self.input_tokens += actual_prompt
        self.cached_tokens += reused
        if memo is not None and not bypass_memo:
            memo.put(mkey, res)
        return res

    def eval_scheme(self, prompt_ids: list[int], scheme: LabelScheme, *, use_media: bool = True,
                    bypass_memo: bool = False, pin_tokens: int | None = None) -> dict[str, Any]:
        """Evaluate a single-level or multi-level trie LabelScheme against `prompt_ids`."""
        if scheme.token_groups is not None:
            flat = [tid for grp in scheme.token_groups for tid in grp]
            ro = self.readout_ids(prompt_ids, flat, use_media=use_media, bypass_memo=bypass_memo, pin_tokens=pin_tokens)
            opt_logps = [_logsumexp([ro.cand_lps[tid] for tid in grp]) for grp in scheme.token_groups]
            probs = _softmax(opt_logps)
            label_mass = min(1.0, sum(math.exp(lp) for lp in opt_logps if math.isfinite(lp)))
            best = max(range(len(probs)), key=lambda i: probs[i])
            return {
                "logps": opt_logps,
                "probs": probs,
                "best": best,
                "label_mass": label_mass,
                "confidence": probs[best] * label_mass,
                "margin": _margin_prob(probs),
                "log_margin": _margin_log(opt_logps),
                "argmax_is_label": ro.argmax_id in set(flat),
                "readout": ro.readout_mode,
            }

        assert scheme.trie_paths is not None
        # Recursive trie readout: root pass over unique prefix tokens, then 1-token extensions per branch.
        # Pin at the shared state boundary (or root prompt) while marking child reads disposable.
        n = len(scheme.trie_paths)
        opt_logps = [-math.inf] * n
        readout_mode = "exact"
        argmax_ok_map: dict[int, bool] = {}

        def walk(prefix_toks: list[int], indices: list[int], depth: int, parent_lp: float, parent_argmax_ok: bool) -> None:
            nonlocal readout_mode
            by_tok: dict[int, list[int]] = {}
            for idx in indices:
                t = scheme.trie_paths[idx][depth]
                by_tok.setdefault(t, []).append(idx)
            cands = list(by_tok.keys())
            cur_ids = prompt_ids + prefix_toks
            has_children = any(depth + 1 < len(scheme.trie_paths[idx]) for idx in indices)
            ro = self.readout_ids(
                cur_ids, cands, use_media=use_media, bypass_memo=bypass_memo,
                pin_tokens=pin_tokens, save_ckpt=has_children,
            )
            if ro.readout_mode != "exact":
                readout_mode = ro.readout_mode
            for tok_id, child_indices in by_tok.items():
                step_lp = parent_lp + ro.cand_lps[tok_id]
                step_ok = parent_argmax_ok and (ro.argmax_id == tok_id)
                if depth + 1 >= len(scheme.trie_paths[child_indices[0]]):
                    for idx in child_indices:
                        opt_logps[idx] = step_lp
                        argmax_ok_map[idx] = step_ok
                else:
                    walk(prefix_toks + [tok_id], child_indices, depth + 1, step_lp, step_ok)

        walk([], list(range(n)), 0, 0.0, True)
        probs = _softmax(opt_logps)
        label_mass = min(1.0, sum(math.exp(lp) for lp in opt_logps if math.isfinite(lp)))
        best = max(range(len(probs)), key=lambda i: probs[i])
        return {
            "logps": opt_logps,
            "probs": probs,
            "best": best,
            "label_mass": label_mass,
            "confidence": probs[best] * label_mass,
            "margin": _margin_prob(probs),
            "log_margin": _margin_log(opt_logps),
            "argmax_is_label": bool(argmax_ok_map.get(best, False)),
            "readout": readout_mode,
        }

    def run_cot_then_readout(self, user_text: str, scheme_builder, *, use_media: bool = True) -> tuple[dict[str, Any], int]:
        """Generate dialect-native CoT bounded by `reasoning_budget`, close if needed, then exact readout."""
        cot_ids, cot_rendered = self.encode_prompt(user_text, include_media=use_media, cot=True)
        budget = max(1, int(self.cfg.reasoning_budget))
        self._validate_ctx(cot_ids, extra=budget + 16)

        sampling: dict[str, Any] = {
            "temperature": self.cfg.cot_temp,
            "top_p": self.cfg.cot_top_p,
            "top_k": self.cfg.cot_top_k,
            "strata_checkpoint": False,
        }
        emb_path = None
        if use_media and self.media.sources:
            if self.media.emb_path is not None:
                emb_path = str(self.media.emb_path)
                if self.media.img_keys:
                    sampling["strata_img_keys"] = list(self.media.img_keys)
            elif self.media.inproc_paths:
                key = "strata_inkling_images" if self.media.is_inkling else "strata_hy4_images"
                sampling[key] = list(self.media.inproc_paths)

        markers = _close_think_markers(self.svc)
        thought_ids, closed, raw_text = self.svc.generate_until_markers(
            cot_ids, budget, sampling, self.cancel, markers=markers, embeddings=emb_path
        )
        self.input_tokens += len(cot_ids)
        self.output_tokens += len(thought_ids)

        tail_text = ""
        if not closed:
            tail_text += _close_think_text(self.svc)
        if self.cfg.append_answer_cue:
            tail_text += "\n\nAnswer:"

        suffix_ids = self.svc.tok.encode(tail_text, parse_special=True) if tail_text else []
        readout_prompt_ids = cot_ids + thought_ids + suffix_ids
        boundary = _boundary_tail(cot_rendered + raw_text + tail_text)
        scheme = scheme_builder(boundary)
        # Do not pin past the shared state boundary on disposable CoT continuations
        ev = self.eval_scheme(readout_prompt_ids, scheme, use_media=use_media, bypass_memo=True, pin_tokens=0)
        return ev, len(thought_ids)


# ---------------------------------------------------------------------------- question builders & debiasing


@dataclass
class ChoiceQuestion:
    qid: str
    instructions: str
    option_names: list[str]
    option_descs: list[str | None]
    option_values: list[Any]  # preserves boolean/string types for /v1/decisions


@dataclass
class NoulQuestion:
    qid: str
    instructions: str
    true_desc: str | None = None
    false_desc: str | None = None
    anyjev_yes_label: str = "Yes"
    anyjev_no_label: str = "No"


@dataclass
class ScoreQuestion:
    qid: str
    instructions: str
    levels: list[tuple[str, str | None]]  # [(label, desc)]
    first_level: int = 0


@dataclass
class BoxQuestion:
    qid: str
    instructions: str
    step: float
    aggregate: str  # "mode" | "mean" | "median"
    grid: list[float]


def _format_body(layout: str, instructions: str, state_text: str, question_block: str) -> str:
    inst_block = f"{instructions}\n\n" if instructions else ""
    state_block = f"State:\n{state_text}" if state_text else "State:\n(see attached media)"
    if layout == "schema_first":
        return f"{inst_block}{question_block}\n\n{state_block}"
    return f"{inst_block}{state_block}\n\n{question_block}"


def _choice_question_block(q: ChoiceQuestion, order: list[int], labels: list[str], hint: str) -> str:
    lines = [f"Question: {q.instructions}", "Options:"]
    for lab, orig_idx in zip(labels, order):
        name = q.option_names[orig_idx]
        desc = q.option_descs[orig_idx]
        lines.append(f"{lab}. {name}: {desc}" if desc else f"{lab}. {name}")
    lines.append(hint)
    return "\n".join(lines)


def _noul_question_block(q: NoulQuestion, hint: str, *, flip: bool = False) -> str:
    lines = [f"Question: {q.instructions}"]
    if q.true_desc or q.false_desc:
        if flip:
            if q.false_desc:
                lines.append(f"No: {q.false_desc}")
            if q.true_desc:
                lines.append(f"Yes: {q.true_desc}")
        else:
            if q.true_desc:
                lines.append(f"Yes: {q.true_desc}")
            if q.false_desc:
                lines.append(f"No: {q.false_desc}")
    lines.append(hint)
    return "\n".join(lines)


def _score_question_block(q: ScoreQuestion, labels: list[str], hint: str) -> str:
    lines = [f"Question: {q.instructions}", "Levels (lowest to highest):"]
    for lab, (name, desc) in zip(labels, q.levels):
        lines.append(f"{lab}. {name}: {desc}" if desc else f"{lab}. {name}")
    lines.append(hint)
    return "\n".join(lines)


def _eval_choice_l0(
    runner: DecisionRunner,
    q: ChoiceQuestion,
    req_instructions: str,
    state_text: str,
    *,
    use_media: bool = True,
    override_prior_logp: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a ChoiceQuestion with AnyJev L0 cyclic rotations + optional prior + adaptive waves."""
    k = len(q.option_names)
    cfg = runner.cfg
    if cfg.canonical_order:
        base_order = sorted(range(k), key=lambda i: (q.option_names[i], q.option_descs[i] or "", i))
    else:
        base_order = list(range(k))

    max_p = k if cfg.max_permutations is None else max(1, min(k, int(cfg.max_permutations)))
    shifts = spread_order(k)[:max_p] if (cfg.adaptive_shifts or max_p < k) else list(range(max_p))

    # Build probe boundary & label scheme once
    probe_block = _choice_question_block(q, base_order, [chr(ord("A") + i) for i in range(min(k, 26))] + ["00"] * max(0, k - 26), "")
    _, probe_rendered = runner.encode_prompt(_format_body(cfg.layout, req_instructions, state_text, probe_block), include_media=use_media)
    scheme = build_choice_scheme(runner.svc.tok, k, _boundary_tail(probe_rendered))

    # Pre-encode first two shifts to compute tight LCP pin across shifts (State + Question!)
    def encode_shift(s: int) -> tuple[list[int], list[int]]:
        disp_order = [base_order[(i + s) % k] for i in range(k)]
        qblock = _choice_question_block(q, disp_order, scheme.labels, scheme.prompt_hint)
        ids, _ = runner.encode_prompt(_format_body(cfg.layout, req_instructions, state_text, qblock), include_media=use_media)
        return ids, disp_order

    shift_pin = runner.pin_tokens
    encoded_cache: dict[int, tuple[list[int], list[int]]] = {}
    if len(shifts) >= 2:
        encoded_cache[shifts[0]] = encode_shift(shifts[0])
        encoded_cache[shifts[1]] = encode_shift(shifts[1])
        lcp_s = _lcp_len([encoded_cache[shifts[0]][0], encoded_cache[shifts[1]][0]])
        if lcp_s > shift_pin:
            shift_pin = lcp_s

    per_shift_logps: list[list[float]] = []
    per_shift_probs: list[list[float]] = []
    masses: list[float] = []
    argmax_hits: list[bool] = []
    readout_mode = "exact"

    wave_size = max(1, int(cfg.adaptive_wave)) if cfg.adaptive_shifts else len(shifts)
    min_shifts = max(1, min(len(shifts), int(cfg.adaptive_min_shifts))) if cfg.adaptive_shifts else len(shifts)

    idx_s = 0
    while idx_s < len(shifts):
        wave = shifts[idx_s:idx_s + wave_size]
        idx_s += len(wave)
        for s in wave:
            ids, disp_order = encoded_cache.get(s) or encode_shift(s)
            ev = runner.eval_scheme(ids, scheme, use_media=use_media, pin_tokens=shift_pin)
            if ev["readout"] != "exact":
                readout_mode = ev["readout"]
            # Un-permute back to caller's original option indices 0..k-1
            orig_logp = [-math.inf] * k
            orig_prob = [0.0] * k
            for slot_i, orig_i in enumerate(disp_order):
                orig_logp[orig_i] = ev["logps"][slot_i]
                orig_prob[orig_i] = ev["probs"][slot_i]
            per_shift_logps.append(orig_logp)
            per_shift_probs.append(orig_prob)
            masses.append(ev["label_mass"])
            argmax_hits.append(ev["argmax_is_label"])

        if cfg.adaptive_shifts and len(per_shift_logps) >= min_shifts and idx_s < len(shifts):
            cur_mean_lp = [sum(lp[i] for lp in per_shift_logps) / len(per_shift_logps) for i in range(k)]
            if _margin_log(cur_mean_lp) >= cfg.adaptive_margin:
                break

    # Combine shifts
    n_run = len(per_shift_logps)
    agg_logp = [sum(lp[i] for lp in per_shift_logps) / n_run for i in range(k)]

    # Apply zero-label prior (content_free or batch)
    prior_logp = override_prior_logp
    if prior_logp is None and cfg.prior == "content_free":
        prior_logp = _compute_content_free_prior(runner, q, req_instructions, scheme, base_order)
    if prior_logp is not None:
        strength = (
            cfg.prior_strength if cfg.prior_strength is not None else
            (1.0 if cfg.prior == "content_free" else 0.75)
        )
        agg_logp = [agg_logp[i] - strength * prior_logp[i] for i in range(k)]

    if cfg.combine == "mean" and prior_logp is None:
        probs = [sum(p[i] for p in per_shift_probs) / n_run for i in range(k)]
        s_p = sum(probs)
        probs = [p / s_p for p in probs] if s_p > 0 else [1.0 / k] * k
    else:
        probs = _softmax(agg_logp)

    label_mass = sum(masses) / len(masses) if masses else 0.0
    best = max(range(k), key=lambda i: probs[i])
    return {
        "logps": agg_logp,
        "probs": probs,
        "best": best,
        "label_mass": label_mass,
        "confidence": probs[best] * label_mass,
        "margin": _margin_prob(probs),
        "log_margin": _margin_log(agg_logp),
        "argmax_is_label": all(argmax_hits),
        "readout": readout_mode,
        "shifts_used": n_run,
    }


def _compute_content_free_prior(
    runner: DecisionRunner, q: ChoiceQuestion, req_instructions: str, scheme: LabelScheme, base_order: list[int]
) -> list[float]:
    k = len(q.option_names)
    qblock = _choice_question_block(q, base_order, scheme.labels, scheme.prompt_hint)
    acc = [0.0] * k
    for probe in CONTENT_FREE_PROBES:
        ids, _ = runner.encode_prompt(
            _format_body(runner.cfg.layout, req_instructions, probe, qblock),
            include_media=False,
        )
        ev = runner.eval_scheme(ids, scheme, use_media=False, pin_tokens=0)
        for slot_i, orig_i in enumerate(base_order):
            acc[orig_i] += ev["logps"][slot_i]
    return [v / len(CONTENT_FREE_PROBES) for v in acc]


def _eval_choice_runoff(
    runner: DecisionRunner, q: ChoiceQuestion, req_instructions: str, state_text: str, *, use_media: bool = True
) -> dict[str, Any]:
    """NInfer Runoff (arXiv 2610.18233): pointwise yes/no filter to 99% odds (min 3), then cyclic listings."""
    k = len(q.option_names)
    if k == 2:
        # 2-option Runoff collapses to 2 balanced cyclic shifts
        old_debias, old_maxp = runner.cfg.debias, runner.cfg.max_permutations
        runner.cfg.debias, runner.cfg.max_permutations = "l0", 2
        try:
            return _eval_choice_l0(runner, q, req_instructions, state_text, use_media=use_media)
        finally:
            runner.cfg.debias, runner.cfg.max_permutations = old_debias, old_maxp

    # Stage 1: pointwise yes/no per option
    probe_noul = NoulQuestion(qid=f"{q.qid}:pt", instructions=q.instructions)
    _, pr = runner.encode_prompt(
        _format_body("state_first", req_instructions, state_text, _noul_question_block(probe_noul, "")),
        include_media=use_media,
    )
    noul_scheme = build_noul_scheme(runner.svc.tok, _boundary_tail(pr))
    odds: list[float] = []
    masses: list[float] = []
    pt_ids_list: list[list[int]] = []
    for i in range(k):
        desc = f": {q.option_descs[i]}" if q.option_descs[i] else ""
        nq = NoulQuestion(
            qid=f"{q.qid}:pt:{i}",
            instructions=f"{q.instructions}\nDoes this option apply — {q.option_names[i]}{desc}?",
        )
        ids, _ = runner.encode_prompt(
            _format_body("state_first", req_instructions, state_text, _noul_question_block(nq, noul_scheme.prompt_hint)),
            include_media=use_media,
        )
        pt_ids_list.append(ids)
    pt_pin = max(runner.pin_tokens, _lcp_len(pt_ids_list))
    readout_mode = "exact"
    for ids in pt_ids_list:
        ev = runner.eval_scheme(ids, noul_scheme, use_media=use_media, pin_tokens=pt_pin)
        if ev["readout"] != "exact":
            readout_mode = ev["readout"]
        p_yes = ev["probs"][1]
        odds.append(p_yes / max(1.0 - p_yes, 1e-12))
        masses.append(ev["label_mass"])

    total_odds = sum(odds)
    norm_odds = [o / total_odds for o in odds] if total_odds > 0 else [1.0 / k] * k
    ranked = sorted(range(k), key=lambda i: norm_odds[i], reverse=True)
    shortlist: list[int] = []
    cum = 0.0
    for idx in ranked:
        shortlist.append(idx)
        cum += norm_odds[idx]
        if len(shortlist) >= 3 and cum >= 0.99:
            break

    # Stage 2: balanced cyclic comparison over shortlist
    sub_q = ChoiceQuestion(
        qid=f"{q.qid}:runoff",
        instructions=q.instructions,
        option_names=[q.option_names[i] for i in shortlist],
        option_descs=[q.option_descs[i] for i in shortlist],
        option_values=[q.option_values[i] for i in shortlist],
    )
    old_maxp, old_adapt, old_prior, old_comb = (
        runner.cfg.max_permutations, runner.cfg.adaptive_shifts, runner.cfg.prior, runner.cfg.combine
    )
    runner.cfg.max_permutations, runner.cfg.adaptive_shifts, runner.cfg.prior, runner.cfg.combine = (
        len(shortlist), False, "none", "logmean"
    )
    try:
        sub_ev = _eval_choice_l0(runner, sub_q, req_instructions, state_text, use_media=use_media)
    finally:
        runner.cfg.max_permutations, runner.cfg.adaptive_shifts, runner.cfg.prior, runner.cfg.combine = (
            old_maxp, old_adapt, old_prior, old_comb
        )

    shortlist_mass = sum(norm_odds[i] for i in shortlist)
    probs = list(norm_odds)
    for pos, orig_i in enumerate(shortlist):
        probs[orig_i] = sub_ev["probs"][pos] * shortlist_mass
    s_p = sum(probs)
    probs = [p / s_p for p in probs] if s_p > 0 else [1.0 / k] * k
    best = max(range(k), key=lambda i: probs[i])
    label_mass = sub_ev["label_mass"]
    logps = [math.log(max(p, 1e-30)) for p in probs]
    return {
        "logps": logps,
        "probs": probs,
        "best": best,
        "label_mass": label_mass,
        "confidence": probs[best] * label_mass,
        "margin": _margin_prob(probs),
        "log_margin": _margin_log(logps),
        "argmax_is_label": sub_ev["argmax_is_label"],
        "readout": readout_mode if sub_ev["readout"] == "exact" else sub_ev["readout"],
    }


def _eval_single_question(
    runner: DecisionRunner,
    q: ChoiceQuestion | NoulQuestion | ScoreQuestion,
    req_instructions: str,
    state_text: str,
    *,
    use_media: bool = True,
    bypass_memo: bool = False,
    record_budget: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one question (fast pass, optional debias, optional recheck, optional CoT)."""
    cfg = runner.cfg
    tok = runner.svc.tok
    cot_budget: DecisionCoTBudget | None = getattr(runner.svc, "decision_budget", None)

    def make_fast_prompt_and_scheme():
        if isinstance(q, ChoiceQuestion):
            k = len(q.option_names)
            order = list(range(k))
            probe_labels = [chr(ord("A") + i) for i in range(min(k, 26))] + ["00"] * max(0, k - 26)
            probe_text = _format_body(cfg.layout, req_instructions, state_text, _choice_question_block(q, order, probe_labels, ""))
            _, probe_rendered = runner.encode_prompt(probe_text, include_media=use_media)
            scheme = build_choice_scheme(tok, k, _boundary_tail(probe_rendered))
            user_text = _format_body(cfg.layout, req_instructions, state_text, _choice_question_block(q, order, scheme.labels, scheme.prompt_hint))
            return user_text, scheme, lambda b: build_choice_scheme(tok, k, b)
        if isinstance(q, NoulQuestion):
            probe_text = _format_body(cfg.layout, req_instructions, state_text, _noul_question_block(q, ""))
            _, probe_rendered = runner.encode_prompt(probe_text, include_media=use_media)
            scheme = build_noul_scheme(tok, _boundary_tail(probe_rendered))
            user_text = _format_body(cfg.layout, req_instructions, state_text, _noul_question_block(q, scheme.prompt_hint))
            return user_text, scheme, lambda b: build_noul_scheme(tok, b)
        assert isinstance(q, ScoreQuestion)
        k = len(q.levels)
        probe_text = _format_body(cfg.layout, req_instructions, state_text, _score_question_block(q, [str(i) for i in range(k)], ""))
        _, probe_rendered = runner.encode_prompt(probe_text, include_media=use_media)
        scheme, values = build_score_scheme(tok, k, first_level=q.first_level, boundary_tail=_boundary_tail(probe_rendered))
        user_text = _format_body(cfg.layout, req_instructions, state_text, _score_question_block(q, scheme.labels, scheme.prompt_hint))
        return user_text, scheme, lambda b: build_score_scheme(tok, k, first_level=q.first_level, boundary_tail=b)[0]

    user_text, scheme, scheme_builder = make_fast_prompt_and_scheme()

    # Direct thinking_mode="low" (always-think opt-in): skip fast pass and run CoT + post-think readout.
    if cfg.thinking_mode == "low":
        if record_budget and cot_budget is not None:
            cot_budget.try_reserve_escalation()
        ev, thought_toks = runner.run_cot_then_readout(user_text, scheme_builder, use_media=use_media)
        diag = {
            "label_mass": round(ev["label_mass"], 6),
            "argmax_is_label": bool(ev["argmax_is_label"]),
            "readout": ev["readout"],
            "reasoning": {"tokens": thought_toks},
        }
        return ev, diag

    # Fast pass (with optional debiasing)
    if isinstance(q, ChoiceQuestion) and cfg.debias == "l0":
        ev = _eval_choice_l0(runner, q, req_instructions, state_text, use_media=use_media)
    elif isinstance(q, ChoiceQuestion) and cfg.debias == "runoff":
        ev = _eval_choice_runoff(runner, q, req_instructions, state_text, use_media=use_media)
    elif isinstance(q, NoulQuestion) and cfg.debias == "l0":
        # 2 balanced orderings for noul
        t0 = _format_body(cfg.layout, req_instructions, state_text, _noul_question_block(q, scheme.prompt_hint, flip=False))
        t1 = _format_body(cfg.layout, req_instructions, state_text, _noul_question_block(q, scheme.prompt_hint, flip=True))
        id0, _ = runner.encode_prompt(t0, include_media=use_media)
        id1, _ = runner.encode_prompt(t1, include_media=use_media)
        pin_n = max(runner.pin_tokens, _lcp_len([id0, id1]))
        e0 = runner.eval_scheme(id0, scheme, use_media=use_media, bypass_memo=bypass_memo, pin_tokens=pin_n)
        e1 = runner.eval_scheme(id1, scheme, use_media=use_media, bypass_memo=bypass_memo, pin_tokens=pin_n)
        agg = [(e0["logps"][i] + e1["logps"][i]) * 0.5 for i in range(2)]
        probs = _softmax(agg)
        lm = 0.5 * (e0["label_mass"] + e1["label_mass"])
        best = max(range(2), key=lambda i: probs[i])
        ev = {
            "logps": agg, "probs": probs, "best": best, "label_mass": lm,
            "confidence": probs[best] * lm, "margin": _margin_prob(probs), "log_margin": _margin_log(agg),
            "argmax_is_label": e0["argmax_is_label"] and e1["argmax_is_label"],
            "readout": e0["readout"] if e1["readout"] == "exact" else e1["readout"],
        }
    else:
        ids, _ = runner.encode_prompt(user_text, include_media=use_media)
        ev = runner.eval_scheme(ids, scheme, use_media=use_media, bypass_memo=bypass_memo)

    # Optional solo recheck (bypasses memo and shared pin) when margin < recheck_margin
    if cfg.recheck_margin > 0.0 and ev["margin"] < cfg.recheck_margin:
        ids, _ = runner.encode_prompt(user_text, include_media=use_media)
        ev = runner.eval_scheme(ids, scheme, use_media=use_media, bypass_memo=True, pin_tokens=0)

    diag: dict[str, Any] = {
        "label_mass": round(ev["label_mass"], 6),
        "argmax_is_label": bool(ev["argmax_is_label"]),
        "readout": ev["readout"],
    }

    # Optional adaptive CoT escalation
    want_cot = False
    if cfg.reasoning_margin > 0.0 and ev["margin"] < cfg.reasoning_margin:
        want_cot = True
    elif cfg.adaptive_cot and ev["log_margin"] < cfg.tau:
        want_cot = True

    if want_cot:
        allowed = (cot_budget.try_reserve_escalation() if (record_budget and cot_budget is not None) else True)
        if allowed:
            one_pass_probs = list(ev["probs"])
            one_pass_margin = float(ev["margin"])
            one_pass_ev = dict(ev)
            cot_ev, thought_toks = runner.run_cot_then_readout(user_text, scheme_builder, use_media=use_media)
            diag["label_mass"] = round(cot_ev["label_mass"], 6)
            diag["argmax_is_label"] = bool(cot_ev["argmax_is_label"])
            diag["readout"] = cot_ev["readout"]
            diag["reasoning"] = {
                "tokens": thought_toks,
                "one_pass_probabilities": [round(p, 6) for p in one_pass_probs],
                "one_pass_margin": round(one_pass_margin, 6),
            }
            cot_ev["_escalated"] = True
            cot_ev["_first_pass"] = one_pass_ev
            cot_ev["_reasoning_tokens"] = thought_toks
            return cot_ev, diag
    else:
        if record_budget and cot_budget is not None:
            cot_budget.record_one_forward()

    return ev, diag


def _eval_box_question(
    runner: DecisionRunner, q: BoxQuestion, req_instructions: str, state_text: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a 4-edge normalized bounding box question (top, bottom, left, right)."""
    grid = q.grid
    n = len(grid)
    names = [f"{g:g}" for g in grid]
    edges_spec = (
        ("top", "top edge (0.0 is the top of the image, 1.0 is the bottom)"),
        ("bottom", "bottom edge (0.0 is the top of the image, 1.0 is the bottom)"),
        ("left", "left edge (0.0 is the left of the image, 1.0 is the right)"),
        ("right", "right edge (0.0 is the left of the image, 1.0 is the right)"),
    )
    uniform_mean_dist = sum(abs(g - 0.5) for g in grid) / n
    edges_out: dict[str, dict[str, Any]] = {}
    edge_confs: list[float] = []
    edge_diags: dict[str, Any] = {}
    chosen_vals: dict[str, float] = {}

    for edge_name, edge_desc in edges_spec:
        cq = ChoiceQuestion(
            qid=f"{q.qid}:{edge_name}",
            instructions=f"{q.instructions} — give the normalized {edge_desc}.",
            option_names=names,
            option_descs=[None] * n,
            option_values=grid,
        )
        ev, diag = _eval_single_question(runner, cq, req_instructions, state_text, use_media=True)
        probs = ev["probs"]
        modal_idx = max(range(n), key=lambda i: probs[i])
        modal = grid[modal_idx]
        mean_raw = sum(g * p for g, p in zip(grid, probs))
        # Snap mean to nearest grid point (ties to lower)
        mean_val = min(grid, key=lambda g: (abs(g - mean_raw), g))
        cum = 0.0
        median_val = grid[-1]
        for g, p in zip(grid, probs):
            cum += p
            if cum >= 0.5:
                median_val = g
                break
        exp_dist = sum(abs(g - modal) * p for g, p in zip(grid, probs))
        e_conf = max(0.0, min(1.0, 1.0 - (exp_dist / uniform_mean_dist))) if uniform_mean_dist > 0 else 1.0
        edge_confs.append(e_conf)
        edges_out[edge_name] = {
            "modal": modal,
            "mean": mean_val,
            "median": median_val,
            "probability": round(probs[modal_idx], 6),
            "moved": False,
        }
        chosen_vals[edge_name] = modal if q.aggregate == "mode" else mean_val if q.aggregate == "mean" else median_val
        edge_diags[edge_name] = diag

    # Sort crossed edge pairs
    if chosen_vals["top"] > chosen_vals["bottom"]:
        chosen_vals["top"], chosen_vals["bottom"] = chosen_vals["bottom"], chosen_vals["top"]
        edges_out["top"]["moved"] = edges_out["bottom"]["moved"] = True
    if chosen_vals["left"] > chosen_vals["right"]:
        chosen_vals["left"], chosen_vals["right"] = chosen_vals["right"], chosen_vals["left"]
        edges_out["left"]["moved"] = edges_out["right"]["moved"] = True

    answer = {
        "type": "box",
        "box": {
            "top": chosen_vals["top"],
            "bottom": chosen_vals["bottom"],
            "left": chosen_vals["left"],
            "right": chosen_vals["right"],
        },
        "confidence": round(min(edge_confs), 6),
        "aggregate": q.aggregate,
        "edges": edges_out,
    }
    return answer, edge_diags


# ---------------------------------------------------------------------------- config & request parsing


def _parse_common_config(req: dict, *, allow_anyjev: bool = False) -> DecisionConfig:
    cfg = DecisionConfig()
    layout = req.get("layout", "state_first")
    if layout not in ("state_first", "schema_first"):
        raise DecisionHTTPError(400, f"layout must be 'state_first' or 'schema_first', got {layout!r}")
    cfg.layout = layout

    runoff = req.get("runoff", False)
    if not isinstance(runoff, bool):
        raise DecisionHTTPError(400, "runoff must be a boolean")
    debias = req.get("debias")
    if debias is not None:
        if debias not in ("none", "l0", "runoff"):
            raise DecisionHTTPError(400, f"debias must be 'none', 'l0', or 'runoff', got {debias!r}")
        if runoff and debias != "runoff":
            raise DecisionHTTPError(400, "runoff=true conflicts with debias=" + repr(debias))
        cfg.debias = debias
    elif runoff:
        cfg.debias = "runoff"

    if cfg.debias == "runoff" and cfg.layout != "state_first":
        raise DecisionHTTPError(400, "runoff requires layout='state_first'")
    if req.get("conversation") is not None and cfg.layout != "state_first":
        raise DecisionHTTPError(400, "conversation requires layout='state_first'")

    co = req.get("canonical_order", False)
    if not isinstance(co, bool):
        raise DecisionHTTPError(400, "canonical_order must be a boolean")
    cfg.canonical_order = co

    mp = req.get("max_permutations")
    if mp is not None:
        if isinstance(mp, bool) or not isinstance(mp, int) or mp < 1:
            raise DecisionHTTPError(400, "max_permutations must be a positive integer")
        cfg.max_permutations = mp

    comb = req.get("combine", "logmean")
    if comb not in ("logmean", "mean"):
        raise DecisionHTTPError(400, "combine must be 'logmean' or 'mean'")
    cfg.combine = comb

    prior = req.get("prior", "none")
    if prior not in ("none", "content_free", "batch"):
        raise DecisionHTTPError(400, "prior must be 'none', 'content_free', or 'batch'")
    cfg.prior = prior

    ps = req.get("prior_strength")
    if ps is not None:
        if isinstance(ps, bool) or not isinstance(ps, (int, float)) or not math.isfinite(ps) or ps < 0.0:
            raise DecisionHTTPError(400, "prior_strength must be a non-negative finite number")
        cfg.prior_strength = float(ps)

    mpn = req.get("min_prior_n")
    if mpn is not None:
        if isinstance(mpn, bool) or not isinstance(mpn, int) or mpn < 2:
            raise DecisionHTTPError(400, "min_prior_n must be an integer >= 2")
        cfg.min_prior_n = mpn

    ash = req.get("adaptive_shifts", False)
    if not isinstance(ash, bool):
        raise DecisionHTTPError(400, "adaptive_shifts must be a boolean")
    cfg.adaptive_shifts = ash

    for k_name, attr, lo in (("adaptive_min_shifts", "adaptive_min_shifts", 1), ("adaptive_wave", "adaptive_wave", 1)):
        v = req.get(k_name)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise DecisionHTTPError(400, f"{k_name} must be an integer >= {lo}")
            setattr(cfg, attr, v)

    am = req.get("adaptive_margin")
    if am is not None:
        if isinstance(am, bool) or not isinstance(am, (int, float)) or not math.isfinite(am) or am < 0.0:
            raise DecisionHTTPError(400, "adaptive_margin must be a non-negative finite number")
        cfg.adaptive_margin = float(am)

    for k_name, attr in (("recheck_margin", "recheck_margin"), ("reasoning_margin", "reasoning_margin")):
        v = req.get(k_name, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= float(v) <= 1.0:
            raise DecisionHTTPError(400, f"{k_name} must be a number in 0..1")
        setattr(cfg, attr, float(v))

    rb = req.get("reasoning_budget", 1024)
    if isinstance(rb, bool) or not isinstance(rb, int) or not 1 <= rb <= 65536:
        raise DecisionHTTPError(400, "reasoning_budget must be an integer in 1..65536")
    cfg.reasoning_budget = rb

    tm = req.get("thinking_mode", "skip")
    if tm not in ("skip", "low"):
        raise DecisionHTTPError(400, "thinking_mode must be 'skip' or 'low'")
    cfg.thinking_mode = tm

    re_val = req.get("reasoning_effort")
    if re_val is not None:
        if re_val not in ("none", "low", "medium", "high", "max"):
            raise DecisionHTTPError(400, "reasoning_effort must be one of none, low, medium, high, max")
        cfg.reasoning_effort = re_val
        if re_val != "none" and "thinking_mode" not in req:
            cfg.thinking_mode = "low"

    if allow_anyjev:
        lvl = req.get("level")
        if lvl is not None:
            if lvl not in ("raw", "L0", "tacit"):
                raise DecisionHTTPError(400, "level must be 'raw', 'L0', or 'tacit'")
            if lvl == "L0" and debias is None:
                cfg.debias = "l0"
        adap = req.get("adaptive", False)
        if not isinstance(adap, bool):
            raise DecisionHTTPError(400, "adaptive must be a boolean")
        cfg.adaptive_cot = adap
        tau = req.get("tau", 0.5)
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau < 0.0:
            raise DecisionHTTPError(400, "tau must be a non-negative finite number")
        cfg.tau = float(tau)
        cmax = req.get("cot_max_tokens")
        if cmax is not None:
            if isinstance(cmax, bool) or not isinstance(cmax, int) or not 1 <= cmax <= 65536:
                raise DecisionHTTPError(400, "cot_max_tokens must be an integer in 1..65536")
            cfg.reasoning_budget = cmax
    return cfg


def _parse_conversation(conv: Any, no_local_images_fn=None) -> tuple[list[dict], list[dict] | None, dict, list[str]]:
    if conv is None:
        return [], None, {}, []
    if not isinstance(conv, dict) or not isinstance(conv.get("messages"), list) or not conv["messages"]:
        raise DecisionHTTPError(400, "conversation must be a chat completion object with a non-empty messages array")
    try:
        msgs, tools, kw = openai_to_messages(conv)
    except ValueError as e:
        raise DecisionHTTPError(400, f"conversation: {e}") from None
    if no_local_images_fn is not None:
        try:
            no_local_images_fn(msgs)
        except ValueError as e:
            raise DecisionHTTPError(400, str(e)) from None
    conv_imgs = images_of(msgs)
    return msgs, tools, kw, conv_imgs


def _parse_box_grid(criteria: Any) -> tuple[float, str, list[float]]:
    if criteria is None:
        criteria = {}
    if not isinstance(criteria, dict):
        raise DecisionHTTPError(400, "box criteria must be an object")
    unknown = set(criteria.keys()) - {"step", "aggregate"}
    if unknown:
        raise DecisionHTTPError(400, f"unknown box criteria field(s): {', '.join(sorted(unknown))}")
    step = criteria.get("step", 0.01)
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0.0 or step > 1.0:
        raise DecisionHTTPError(400, "box criteria.step must be a positive number <= 1.0")
    step_f = float(step)
    n_intervals = round(1.0 / step_f)
    if n_intervals < 1 or abs(n_intervals * step_f - 1.0) > 1e-6:
        raise DecisionHTTPError(400, f"box criteria.step ({step_f}) must evenly divide 1.0")
    n_points = n_intervals + 1
    if not 2 <= n_points <= MAX_CHOICE_OPTIONS:
        raise DecisionHTTPError(400, f"box criteria.step produces {n_points} grid points; must be in 2..{MAX_CHOICE_OPTIONS}")
    agg = criteria.get("aggregate", "mode")
    if agg not in ("mode", "mean", "median"):
        raise DecisionHTTPError(400, "box criteria.aggregate must be 'mode', 'mean', or 'median'")
    grid = [round(i * step_f, 6) for i in range(n_points)]
    return step_f, agg, grid


def _pin_shared_prefix(runner: DecisionRunner, questions: list, req_instructions: str, state_text: str) -> None:
    """Pre-compute the shared LCP token boundary across >=2 questions so Q2..M hit RESUME pin."""
    if len(questions) < 2 or runner.cfg.layout != "state_first":
        return
    samples: list[list[int]] = []
    for q in questions[:2]:
        if isinstance(q, ChoiceQuestion):
            qblock = f"Question: {q.instructions}\nOptions:\nA. {q.option_names[0]}"
        elif isinstance(q, NoulQuestion):
            qblock = f"Question: {q.instructions}\nAnswer yes or no only."
        elif isinstance(q, ScoreQuestion):
            qblock = f"Question: {q.instructions}\nLevels (lowest to highest):\n0. {q.levels[0][0]}"
        else:
            qblock = f"Question: {q.instructions}"
        ids, _ = runner.encode_prompt(_format_body("state_first", req_instructions, state_text, qblock))
        samples.append(ids)
    runner.pin_tokens = _lcp_len(samples)


# ---------------------------------------------------------------------------- Route 1: POST /v1/systemone


_SYSTEMONE_FIELDS = frozenset({
    "model", "state", "questions", "instructions", "files", "images", "conversation",
    "chat_template_kwargs", "layout", "runoff", "debias", "canonical_order", "max_permutations",
    "combine", "prior", "prior_strength", "adaptive_shifts", "adaptive_min_shifts", "adaptive_wave",
    "adaptive_margin", "recheck_margin", "reasoning_margin", "reasoning_budget",
    "thinking_mode", "reasoning_effort",
})


def handle_systemone(svc, req: dict, cancel, no_local_images_fn=None) -> dict:
    _check_engine_supports_readout(svc)
    if "audio" in req or "videos" in req:
        raise DecisionHTTPError(501, "audio and video fields are not supported")
    if "joint" in req:
        raise DecisionHTTPError(400, "joint reads are not supported")
    unknown = set(req.keys()) - _SYSTEMONE_FIELDS
    if unknown:
        raise DecisionHTTPError(400, f"unknown field(s): {', '.join(sorted(unknown))}")

    ctk = req.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, dict):
            raise DecisionHTTPError(400, "chat_template_kwargs must be an object")
        if ctk.get("enable_thinking") is True and req.get("thinking_mode") != "low":
            raise DecisionHTTPError(400, "thinking via chat_template_kwargs is refused; use thinking_mode='low' or reasoning_margin")

    cfg = _parse_common_config(req)
    instructions = req.get("instructions") or ""
    if not isinstance(instructions, str):
        raise DecisionHTTPError(400, "instructions must be a string")

    conv_msgs, conv_tools, conv_kw, conv_imgs = _parse_conversation(req.get("conversation"), no_local_images_fn)
    state_text, state_imgs = _render_state_and_images(req.get("state"), req.get("files"), req.get("images"))
    all_imgs = conv_imgs + state_imgs
    if not state_text and not all_imgs and not conv_msgs:
        raise DecisionHTTPError(400, "at least one of state, images/files, or conversation is required")

    raw_qs = req.get("questions")
    if not isinstance(raw_qs, dict) or not raw_qs:
        raise DecisionHTTPError(400, "questions must be a non-empty object")

    parsed: list[tuple[str, ChoiceQuestion | NoulQuestion | ScoreQuestion | BoxQuestion]] = []
    read_count = 0
    for qid, spec in raw_qs.items():
        if not isinstance(qid, str) or not qid or not isinstance(spec, dict):
            raise DecisionHTTPError(400, f"question {qid!r} must be an object")
        q_unknown = set(spec.keys()) - {"type", "instructions", "criteria"}
        if q_unknown:
            raise DecisionHTTPError(400, f"question {qid!r} has unknown field(s): {', '.join(sorted(q_unknown))}")
        qtype = spec.get("type")
        qinst = spec.get("instructions")
        if not isinstance(qinst, str) or not qinst.strip():
            raise DecisionHTTPError(400, f"question {qid!r} requires non-empty instructions")
        crit = spec.get("criteria")

        if qtype == "choice":
            if not isinstance(crit, dict) or not MIN_CHOICE_OPTIONS <= len(crit) <= MAX_CHOICE_OPTIONS:
                raise DecisionHTTPError(400, f"question {qid!r}: choice criteria must be an object of {MIN_CHOICE_OPTIONS}..{MAX_CHOICE_OPTIONS} options")
            names, descs = [], []
            for k, v in crit.items():
                if not isinstance(k, str) or not k:
                    raise DecisionHTTPError(400, f"question {qid!r}: option names must be non-empty strings")
                if v is not None and not isinstance(v, str):
                    raise DecisionHTTPError(400, f"question {qid!r}: option description for {k!r} must be string or null")
                names.append(k)
                descs.append(v)
            parsed.append((qid, ChoiceQuestion(qid, qinst, names, descs, list(names))))
            read_count += 1
        elif qtype == "noul":
            td = fd = None
            if crit is not None:
                if not isinstance(crit, dict) or not set(crit.keys()) <= {"true", "false"}:
                    raise DecisionHTTPError(400, f"question {qid!r}: noul criteria must be null or {{'true'?: str, 'false'?: str}}")
                td, fd = crit.get("true"), crit.get("false")
                if (td is not None and not isinstance(td, str)) or (fd is not None and not isinstance(fd, str)):
                    raise DecisionHTTPError(400, f"question {qid!r}: noul criteria descriptions must be strings")
            parsed.append((qid, NoulQuestion(qid, qinst, td, fd)))
            read_count += 1
        elif qtype == "score":
            if not isinstance(crit, list) or not 1 <= len(crit) <= MAX_SCORE_LEVELS:
                raise DecisionHTTPError(400, f"question {qid!r}: score criteria must be a list of 1..{MAX_SCORE_LEVELS} descriptions")
            levels = []
            for i, d in enumerate(crit):
                if not isinstance(d, str):
                    raise DecisionHTTPError(400, f"question {qid!r}: score level {i} must be a string")
                levels.append((str(i), d))
            parsed.append((qid, ScoreQuestion(qid, qinst, levels, first_level=0)))
            read_count += 1
        elif qtype == "box":
            if not all_imgs:
                raise DecisionHTTPError(400, f"question {qid!r}: box requires an image in files, images, state, or conversation")
            step_f, agg, grid = _parse_box_grid(crit)
            parsed.append((qid, BoxQuestion(qid, qinst, step_f, agg, grid)))
            read_count += 4
        else:
            raise DecisionHTTPError(400, f"question {qid!r}: unsupported type {qtype!r} (expected choice, noul, score, or box)")

    if read_count > MAX_QUESTIONS:
        raise DecisionHTTPError(400, f"request exceeds maximum of {MAX_QUESTIONS} question reads (got {read_count})")

    media = _prepare_media_once(svc, all_imgs, cancel, no_local_images_fn)
    try:
        runner = DecisionRunner(svc, media, conv_msgs, conv_tools, conv_kw, cfg, cancel)
        _pin_shared_prefix(runner, [q for _, q in parsed], instructions, state_text)
        answers: dict[str, Any] = {}
        diagnostics: dict[str, Any] = {}

        for qid, q in parsed:
            if isinstance(q, BoxQuestion):
                ans, diag = _eval_box_question(runner, q, instructions, state_text)
                answers[qid] = ans
                diagnostics[qid] = diag
                continue

            ev, diag = _eval_single_question(runner, q, instructions, state_text)
            diagnostics[qid] = diag
            if isinstance(q, ChoiceQuestion):
                probs_map = {name: round(ev["probs"][i], 6) for i, name in enumerate(q.option_names)}
                answers[qid] = {
                    "type": "choice",
                    "choice": q.option_names[ev["best"]],
                    "probabilities": probs_map,
                    "confidence": round(ev["confidence"], 6),
                    "margin": round(ev["margin"], 6),
                }
            elif isinstance(q, NoulQuestion):
                p_false, p_true = ev["probs"][0], ev["probs"][1]
                answers[qid] = {
                    "type": "noul",
                    "noul": round(p_true, 6),
                    "probabilities": {"false": round(p_false, 6), "true": round(p_true, 6)},
                    "confidence": round(ev["confidence"], 6),
                    "margin": round(ev["margin"], 6),
                }
            else:
                assert isinstance(q, ScoreQuestion)
                probs = ev["probs"]
                if len(q.levels) == 1:
                    score_val = 0.0
                    probs_map = {"0": 1.0}
                    margin_val = 1.0
                    conf_val = ev["label_mass"]
                else:
                    score_val = sum(i * p for i, p in enumerate(probs))
                    probs_map = {str(i): round(p, 6) for i, p in enumerate(probs)}
                    margin_val = ev["margin"]
                    conf_val = ev["confidence"]
                answers[qid] = {
                    "type": "score",
                    "score": round(score_val, 6),
                    "legend": {str(i): desc for i, (_, desc) in enumerate(q.levels)},
                    "probabilities": probs_map,
                    "confidence": round(conf_val, 6),
                    "margin": round(margin_val, 6),
                }

        return {
            "model": svc.model,
            "answers": answers,
            "diagnostics": diagnostics,
            "usage": {
                "input_tokens": runner.input_tokens,
                "cached_tokens": runner.cached_tokens,
                "output_tokens": runner.output_tokens,
            },
        }
    finally:
        media.cleanup()


# ---------------------------------------------------------------------------- Route 2: POST /v1/decisions (OpenAI shape)


_DECISIONS_FIELDS = frozenset({
    "model", "input", "questions", "instructions", "conversation", "safety_identifier",
    "layout", "runoff", "debias", "canonical_order", "max_permutations", "combine", "prior",
    "prior_strength", "adaptive_shifts", "adaptive_min_shifts", "adaptive_wave", "adaptive_margin",
    "recheck_margin", "reasoning_margin", "reasoning_budget", "thinking_mode", "reasoning_effort",
})


def _parse_decisions_input(inp: Any) -> tuple[str, list[str]]:
    if inp is None:
        return "", []
    if isinstance(inp, str):
        return inp, []
    if not isinstance(inp, list):
        raise DecisionHTTPError(400, "input must be a string or an array of user messages")
    lines: list[str] = []
    imgs: list[str] = []
    for m in inp:
        if not isinstance(m, dict):
            raise DecisionHTTPError(400, "input message must be an object")
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            lines.append(f"{role}: {content}")
        elif isinstance(content, list):
            tparts: list[str] = []
            for p in content:
                if not isinstance(p, dict):
                    raise DecisionHTTPError(400, "input content part must be an object")
                pt = p.get("type")
                if pt in ("input_text", "text"):
                    tparts.append(str(p.get("text") or ""))
                elif pt in ("input_image", "image_url", "image"):
                    imgs.append(_extract_image_source(p))
                elif pt in ("input_audio", "audio"):
                    raise DecisionHTTPError(501, "audio inputs are not supported")
                elif pt in ("input_video", "video", "video_url"):
                    raise DecisionHTTPError(501, "video inputs are not supported")
                else:
                    raise DecisionHTTPError(400, f"unsupported input content part type: {pt!r}")
            lines.append(f"{role}: {''.join(tparts)}")
        else:
            raise DecisionHTTPError(400, "input message content must be string or array")
    return "\n".join(lines), imgs


def handle_decisions(svc, req: dict, cancel, no_local_images_fn=None) -> dict:
    _check_engine_supports_readout(svc)
    if req.get("stream") is True:
        raise DecisionHTTPError(400, "streaming is not supported on /v1/decisions")
    if req.get("tools"):
        raise DecisionHTTPError(400, "tools are not supported on /v1/decisions")
    unknown = set(req.keys()) - _DECISIONS_FIELDS
    if unknown:
        raise DecisionHTTPError(400, f"unknown field(s): {', '.join(sorted(unknown))}")

    cfg = _parse_common_config(req)
    instructions = req.get("instructions") or ""
    if not isinstance(instructions, str):
        raise DecisionHTTPError(400, "instructions must be a string")

    conv_msgs, conv_tools, conv_kw, conv_imgs = _parse_conversation(req.get("conversation"), no_local_images_fn)
    state_text, inp_imgs = _parse_decisions_input(req.get("input"))
    all_imgs = conv_imgs + inp_imgs
    if not state_text and not all_imgs and not conv_msgs:
        raise DecisionHTTPError(400, "input or conversation is required")

    raw_qs = req.get("questions")
    if not isinstance(raw_qs, list) or not 1 <= len(raw_qs) <= MAX_QUESTIONS:
        raise DecisionHTTPError(400, f"questions must be an array of 1..{MAX_QUESTIONS} objects")

    parsed: list[tuple[str | None, ChoiceQuestion | NoulQuestion | ScoreQuestion]] = []
    for idx, spec in enumerate(raw_qs):
        if not isinstance(spec, dict):
            raise DecisionHTTPError(400, f"questions[{idx}] must be an object")
        qtype = spec.get("type")
        qname = spec.get("name")
        if qname is not None and not isinstance(qname, str):
            raise DecisionHTTPError(400, f"questions[{idx}].name must be string or null")
        qinst = spec.get("instructions")
        if not isinstance(qinst, str) or not qinst.strip():
            raise DecisionHTTPError(400, f"questions[{idx}] requires non-empty instructions")
        qid = qname or f"q{idx}"
        if qtype == "predicate":
            parsed.append((qname, NoulQuestion(qid, qinst)))
        elif qtype == "choice":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not MIN_CHOICE_OPTIONS <= len(choices) <= MAX_CHOICE_OPTIONS:
                raise DecisionHTTPError(400, f"questions[{idx}].choices must have {MIN_CHOICE_OPTIONS}..{MAX_CHOICE_OPTIONS} items")
            names, descs, vals = [], [], []
            for j, c in enumerate(choices):
                if not isinstance(c, dict) or "value" not in c:
                    raise DecisionHTTPError(400, f"questions[{idx}].choices[{j}] must have a 'value' field")
                val = c["value"]
                if not isinstance(val, (str, bool)):
                    raise DecisionHTTPError(400, f"questions[{idx}].choices[{j}].value must be string or boolean")
                desc = c.get("description")
                if desc is not None and not isinstance(desc, str):
                    raise DecisionHTTPError(400, f"questions[{idx}].choices[{j}].description must be string or null")
                names.append("true" if val is True else "false" if val is False else val)
                descs.append(desc)
                vals.append(val)
            parsed.append((qname, ChoiceQuestion(qid, qinst, names, descs, vals)))
        elif qtype == "score":
            lvls = spec.get("levels")
            if not isinstance(lvls, list) or not 2 <= len(lvls) <= MAX_SCORE_LEVELS:
                raise DecisionHTTPError(400, f"questions[{idx}].levels must have 2..{MAX_SCORE_LEVELS} items")
            levels = []
            for j, lv in enumerate(lvls):
                if not isinstance(lv, dict) or not isinstance(lv.get("label"), str):
                    raise DecisionHTTPError(400, f"questions[{idx}].levels[{j}] requires string 'label'")
                desc = lv.get("description")
                if desc is not None and not isinstance(desc, str):
                    raise DecisionHTTPError(400, f"questions[{idx}].levels[{j}].description must be string or null")
                levels.append((lv["label"], desc))
            parsed.append((qname, ScoreQuestion(qid, qinst, levels, first_level=0)))
        else:
            raise DecisionHTTPError(400, f"questions[{idx}]: unsupported type {qtype!r} (expected predicate, choice, or score)")

    media = _prepare_media_once(svc, all_imgs, cancel, no_local_images_fn)
    try:
        runner = DecisionRunner(svc, media, conv_msgs, conv_tools, conv_kw, cfg, cancel)
        _pin_shared_prefix(runner, [q for _, q in parsed], instructions, state_text)
        answers: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        for qname, q in parsed:
            ev, diag = _eval_single_question(runner, q, instructions, state_text)
            diagnostics.append(diag)
            if isinstance(q, NoulQuestion):
                answers.append({
                    "type": "predicate",
                    "name": qname,
                    "probability": round(ev["probs"][1], 6),
                    "margin": round(ev["margin"], 6),
                })
            elif isinstance(q, ChoiceQuestion):
                answers.append({
                    "type": "choice",
                    "name": qname,
                    "choice": q.option_values[ev["best"]],
                    "probabilities": [
                        {"value": q.option_values[i], "probability": round(ev["probs"][i], 6)}
                        for i in range(len(q.option_values))
                    ],
                    "confidence": round(ev["confidence"], 6),
                    "margin": round(ev["margin"], 6),
                })
            else:
                assert isinstance(q, ScoreQuestion)
                score_val = sum(i * p for i, p in enumerate(ev["probs"]))
                answers.append({
                    "type": "score",
                    "name": qname,
                    "score": round(score_val, 6),
                    "probabilities": [
                        {"value": i, "label": q.levels[i][0], "probability": round(ev["probs"][i], 6)}
                        for i in range(len(q.levels))
                    ],
                    "confidence": round(ev["confidence"], 6),
                    "margin": round(ev["margin"], 6),
                })

        return {
            "object": "decision",
            "model": svc.model,
            "answers": answers,
            "diagnostics": diagnostics,
            "usage": {
                "input_tokens": runner.input_tokens,
                "cached_tokens": runner.cached_tokens,
                "output_tokens": runner.output_tokens,
            },
        }
    finally:
        media.cleanup()


# ---------------------------------------------------------------------------- Route 3: POST /v1/decide & GET /v1/stats (AnyJev shape)


def _parse_decide_item(item: dict, no_local_images_fn=None) -> tuple[DecisionConfig, ChoiceQuestion | NoulQuestion | ScoreQuestion, list[str], str, list[dict], list[dict] | None, dict, list[str]]:
    if not isinstance(item, dict):
        raise DecisionHTTPError(400, "decide item must be a JSON object")
    q_text = item.get("question")
    if not isinstance(q_text, str) or not q_text.strip():
        raise DecisionHTTPError(400, "question must be a non-empty string")
    kind = item.get("kind", "choice")
    if kind not in ("choice", "yes_no", "noul", "score"):
        raise DecisionHTTPError(400, f"kind must be choice, yes_no, noul, or score; got {kind!r}")

    cfg = _parse_common_config(item, allow_anyjev=True)
    conv_msgs, conv_tools, conv_kw, conv_imgs = _parse_conversation(item.get("conversation"), no_local_images_fn)
    state_text, state_imgs = _render_state_and_images(item.get("state", ""), item.get("files"), item.get("images"))
    all_imgs = conv_imgs + state_imgs

    q: ChoiceQuestion | NoulQuestion | ScoreQuestion
    options: list[str]
    if kind in ("yes_no", "noul"):
        raw_opts = item.get("options")
        if raw_opts is None:
            options = ["Yes", "No"]
        else:
            if not isinstance(raw_opts, list) or len(raw_opts) != 2 or not all(isinstance(x, str) and x for x in raw_opts):
                raise DecisionHTTPError(400, "yes_no/noul options must be a 2-element list of non-empty strings")
            options = list(raw_opts)
        q = NoulQuestion("decide", q_text, anyjev_yes_label=options[0], anyjev_no_label=options[1])
    elif kind == "choice":
        raw_opts = item.get("options")
        if not isinstance(raw_opts, list) or not MIN_CHOICE_OPTIONS <= len(raw_opts) <= MAX_CHOICE_OPTIONS:
            raise DecisionHTTPError(400, f"choice requires {MIN_CHOICE_OPTIONS}..{MAX_CHOICE_OPTIONS} options")
        if not all(isinstance(x, str) and x for x in raw_opts) or len(set(raw_opts)) != len(raw_opts):
            raise DecisionHTTPError(400, "choice options must be distinct non-empty strings")
        options = list(raw_opts)
        q = ChoiceQuestion("decide", q_text, options, [None] * len(options), list(options))
    else:
        raw_opts = item.get("options")
        if not isinstance(raw_opts, list) or not 2 <= len(raw_opts) <= MAX_SCORE_LEVELS:
            raise DecisionHTTPError(400, f"score requires 2..{MAX_SCORE_LEVELS} ordered level descriptions")
        if not all(isinstance(x, str) and x for x in raw_opts):
            raise DecisionHTTPError(400, "score options must be non-empty strings")
        first_level = item.get("first_level", 1)
        if first_level not in (0, 1) or isinstance(first_level, bool):
            raise DecisionHTTPError(400, "first_level must be 0 or 1")
        options = list(raw_opts)
        q = ScoreQuestion("decide", q_text, [(str(first_level + i), d) for i, d in enumerate(options)], first_level=first_level)
    return cfg, q, options, state_text, conv_msgs, conv_tools, conv_kw, all_imgs


def _format_decide_pass(q, options: list[str], e: dict[str, Any]) -> dict[str, Any]:
    if isinstance(q, NoulQuestion):
        p_yes, p_no = e["probs"][1], e["probs"][0]
        best_idx = 0 if p_yes >= p_no else 1
        return {
            "answer": options[best_idx],
            "index": best_idx,
            "probs": {options[0]: round(p_yes, 6), options[1]: round(p_no, 6)},
            "margin": round(e["log_margin"] if math.isfinite(e["log_margin"]) else 0.0, 6),
            "route": "one_forward",
        }
    best_idx = e["best"]
    return {
        "answer": options[best_idx],
        "index": best_idx,
        "probs": {opt: round(e["probs"][i], 6) for i, opt in enumerate(options)},
        "margin": round(e["log_margin"] if math.isfinite(e["log_margin"]) else 0.0, 6),
        "route": "one_forward",
    }


def _decide_single_item(svc, item: dict, cancel, no_local_images_fn=None) -> dict[str, Any]:
    cfg, q, options, state_text, conv_msgs, conv_tools, conv_kw, all_imgs = _parse_decide_item(item, no_local_images_fn)
    media = _prepare_media_once(svc, all_imgs, cancel, no_local_images_fn)
    try:
        runner = DecisionRunner(svc, media, conv_msgs, conv_tools, conv_kw, cfg, cancel)
        ev, diag = _eval_single_question(runner, q, "", state_text)
        out = _format_decide_pass(q, options, ev)
        if ev.get("_escalated") or cfg.thinking_mode == "low":
            out["route"] = "cot"
            out["reasoning_tokens"] = int(ev.get("_reasoning_tokens") or (diag.get("reasoning") or {}).get("tokens") or 0)
            if ev.get("_first_pass") is not None:
                out["first_pass"] = _format_decide_pass(q, options, ev["_first_pass"])
        out["confidence"] = round(ev["confidence"], 6)
        out["label_mass"] = round(ev["label_mass"], 6)
        out["argmax_is_label"] = bool(ev.get("argmax_is_label", False))
        return out
    finally:
        media.cleanup()


def handle_decide(svc, req: dict, cancel, no_local_images_fn=None) -> dict:
    _check_engine_supports_readout(svc)
    if "items" in req:
        items = req["items"]
        if not isinstance(items, list) or not items:
            raise DecisionHTTPError(400, "items must be a non-empty array")
        if len(items) > MAX_QUESTIONS:
            raise DecisionHTTPError(400, f"batch exceeds maximum of {MAX_QUESTIONS} items")
        shared = {k: v for k, v in req.items() if k != "items"}
        merged_items = [
            {**shared, **it} if isinstance(it, dict) else it
            for it in items
        ]
        # Two-pass execution when batch prior or adaptive CoT prioritization is requested:
        # 1) Fast pass for every item (suppressing CoT so batch prior + lowest-margin ordering apply globally).
        # 2) Apply within-batch prior subtraction for groups with >= min_prior_n items.
        # 3) Escalate lowest-margin items first under the sliding-window CoT cap.
        parsed_items = [_parse_decide_item(it, no_local_images_fn) for it in merged_items]
        need_two_pass = any(
            (cfg.prior == "batch" or cfg.adaptive_cot or cfg.reasoning_margin > 0.0) and cfg.thinking_mode != "low"
            for cfg, *_ in parsed_items
        )
        if not need_two_pass:
            return {"decisions": [_decide_single_item(svc, it, cancel, no_local_images_fn) for it in merged_items]}

        cot_budget: DecisionCoTBudget | None = getattr(svc, "decision_budget", None)
        fast_evs: list[dict[str, Any]] = []
        fast_diags: list[dict[str, Any]] = []
        # Run fast pass for all items (temporarily disabling CoT escalation so we can prioritize globally)
        for cfg, q, options, state_text, conv_msgs, conv_tools, conv_kw, all_imgs in parsed_items:
            media = _prepare_media_once(svc, all_imgs, cancel, no_local_images_fn)
            try:
                fast_cfg = DecisionConfig(**cfg.__dict__)
                fast_cfg.adaptive_cot = False
                fast_cfg.reasoning_margin = 0.0
                if fast_cfg.prior == "batch":
                    fast_cfg.prior = "none"
                runner = DecisionRunner(svc, media, conv_msgs, conv_tools, conv_kw, fast_cfg, cancel)
                ev, diag = _eval_single_question(runner, q, "", state_text, record_budget=False)
                fast_evs.append(ev)
                fast_diags.append(diag)
            finally:
                media.cleanup()

        # Phase 2: apply within-batch prior for groups sharing (type, question, options) with len >= min_prior_n
        groups: dict[tuple, list[int]] = {}
        for idx, (cfg, q, options, *_) in enumerate(parsed_items):
            if cfg.prior == "batch" and cfg.thinking_mode != "low":
                gkey = (type(q).__name__, q.instructions, tuple(options))
                groups.setdefault(gkey, []).append(idx)
        for idxs in groups.values():
            cfg0 = parsed_items[idxs[0]][0]
            if len(idxs) < cfg0.min_prior_n:
                continue
            k = len(fast_evs[idxs[0]]["logps"])
            mean_lp = [sum(fast_evs[i]["logps"][j] for i in idxs) / len(idxs) for j in range(k)]
            strength = cfg0.prior_strength if cfg0.prior_strength is not None else 0.75
            for i in idxs:
                adj = [fast_evs[i]["logps"][j] - strength * mean_lp[j] for j in range(k)]
                probs = _softmax(adj)
                best = max(range(k), key=lambda j: probs[j])
                lm = fast_evs[i]["label_mass"]
                fast_evs[i] = {
                    **fast_evs[i],
                    "logps": adj,
                    "probs": probs,
                    "best": best,
                    "confidence": probs[best] * lm,
                    "margin": _margin_prob(probs),
                    "log_margin": _margin_log(adj),
                }

        # Phase 3: lowest-margin-first CoT escalation under sliding-window budget
        need_cot_idxs: list[int] = []
        for idx, (cfg, *_) in enumerate(parsed_items):
            ev = fast_evs[idx]
            if cfg.thinking_mode == "low":
                continue
            if (cfg.reasoning_margin > 0.0 and ev["margin"] < cfg.reasoning_margin) or (cfg.adaptive_cot and ev["log_margin"] < cfg.tau):
                need_cot_idxs.append(idx)
        need_cot_idxs.sort(key=lambda i: fast_evs[i]["log_margin"])
        escalated_set: set[int] = set()
        for idx in range(len(parsed_items)):
            if idx not in need_cot_idxs and cot_budget is not None:
                cot_budget.record_one_forward()
        for idx in need_cot_idxs:
            allowed = cot_budget.try_reserve_escalation() if cot_budget is not None else True
            if allowed:
                escalated_set.add(idx)

        results: list[dict[str, Any]] = []
        for idx, (cfg, q, options, state_text, conv_msgs, conv_tools, conv_kw, all_imgs) in enumerate(parsed_items):
            ev = fast_evs[idx]
            diag = fast_diags[idx]
            if idx in escalated_set:
                media = _prepare_media_once(svc, all_imgs, cancel, no_local_images_fn)
                try:
                    runner = DecisionRunner(svc, media, conv_msgs, conv_tools, conv_kw, cfg, cancel)
                    tok = svc.tok
                    if isinstance(q, ChoiceQuestion):
                        k = len(q.option_names)
                        order = list(range(k))
                        scheme = build_choice_scheme(tok, k)
                        utext = _format_body(cfg.layout, "", state_text, _choice_question_block(q, order, scheme.labels, scheme.prompt_hint))
                        sbuilder = lambda b, _k=k: build_choice_scheme(tok, _k, b)
                    elif isinstance(q, NoulQuestion):
                        scheme = build_noul_scheme(tok)
                        utext = _format_body(cfg.layout, "", state_text, _noul_question_block(q, scheme.prompt_hint))
                        sbuilder = lambda b: build_noul_scheme(tok, b)
                    else:
                        k = len(q.levels)
                        scheme, _ = build_score_scheme(tok, k, first_level=q.first_level)
                        utext = _format_body(cfg.layout, "", state_text, _score_question_block(q, scheme.labels, scheme.prompt_hint))
                        sbuilder = lambda b, _k=k, _fl=q.first_level: build_score_scheme(tok, _k, first_level=_fl, boundary_tail=b)[0]
                    cot_ev, thought_toks = runner.run_cot_then_readout(utext, sbuilder, use_media=True)
                    out = _format_decide_pass(q, options, cot_ev)
                    out["route"] = "cot"
                    out["reasoning_tokens"] = thought_toks
                    out["first_pass"] = _format_decide_pass(q, options, ev)
                    out["confidence"] = round(cot_ev["confidence"], 6)
                    out["label_mass"] = round(cot_ev["label_mass"], 6)
                    out["argmax_is_label"] = bool(cot_ev.get("argmax_is_label", False))
                    results.append(out)
                finally:
                    media.cleanup()
            else:
                out = _format_decide_pass(q, options, ev)
                if cfg.thinking_mode == "low":
                    out["route"] = "cot"
                    out["reasoning_tokens"] = int((diag.get("reasoning") or {}).get("tokens") or 0)
                out["confidence"] = round(ev["confidence"], 6)
                out["label_mass"] = round(ev["label_mass"], 6)
                out["argmax_is_label"] = bool(ev.get("argmax_is_label", False))
                results.append(out)
        return {"decisions": results}
    return _decide_single_item(svc, req, cancel, no_local_images_fn)


def handle_stats(svc) -> dict:
    budget: DecisionCoTBudget | None = getattr(svc, "decision_budget", None)
    if budget is None:
        return {"decisions": 0, "escalated": 0, "cot_share": 0.0, "window_cot_share": None}
    return budget.stats()
