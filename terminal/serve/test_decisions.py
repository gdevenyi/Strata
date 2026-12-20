"""Tests for universal typed decision endpoints: POST /v1/systemone, POST /v1/decisions,
POST /v1/decide, and GET /v1/stats (`serve/server_parts/decisions.py`).

Run: python -m pytest terminal/serve/test_decisions.py
"""
from __future__ import annotations

import base64
import gzip
import json
import math
import os
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend, nemochonk_dialect, nemochonk_kind
from serve.frontend import ChatTemplate
from serve.server import (
    ByteTokenizer,
    LPLines,
    MockEngine,
    Service,
    StrataEngine,
    serve,
)
from serve.server_parts.decisions import (
    BranchMemo,
    DecisionCoTBudget,
    DecisionHTTPError,
    build_choice_scheme,
    decode_content_encoding,
    spread_order,
)

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
NEMOCHONK_TEMPLATE = ChatTemplate(ROOT / "data" / "nemochonk-chat_template.jinja")
MOCK_NCX = ROOT / "tools" / "nemochonk_mock_engine.py"


def _tiny_png_b64() -> str:
    """Valid 2x2 RGBA PNG data URL (no Pillow needed)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 2 for _ in range(2))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class DecisionTokenizer(ByteTokenizer):
    """ByteTokenizer extended with single-token words ('yes', 'Yes', 'no', 'No') and thinking tags."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "[THINK]", "[/THINK]", "[INST]", "[/INST]", "<s>", "</s>", "[IMG]"]
    WORDS = ("yes", "Yes", "no", "No")

    def __init__(self, *, group_digits: bool = False):
        super().__init__()
        self.group_digits = group_digits
        self._word_base = 256 + len(self.SPECIALS)
        self._word_to_id = {w: self._word_base + i for i, w in enumerate(self.WORDS)}
        self._id_to_word = {v: k for k, v in self._word_to_id.items()}
        self._pair_id = self._word_base + len(self.WORDS)
        self.tokens = [chr(i) if i < 128 else f"<{i}>" for i in range(256)] + list(self.SPECIALS) + list(self.WORDS) + ["00"]

    def encode(self, text: str, parse_special: bool = True, plain=()) -> list[int]:
        if not parse_special:
            if text in self._word_to_id:
                return [self._word_to_id[text]]
            if self.group_digits and text in ("00", "12"):
                return [self._pair_id]
            for w, wid in self._word_to_id.items():
                if text.endswith(w) and len(text) > len(w):
                    return super().encode(text[:-len(w)], parse_special=False, plain=plain) + [wid]
        return super().encode(text, parse_special=parse_special, plain=plain)

    def token_bytes(self, token: int) -> bytes:
        if token in self._id_to_word:
            return self._id_to_word[token].encode("utf-8")
        if token == self._pair_id:
            return b"00"
        if token >= 256 and token - 256 < len(self.SPECIALS):
            return self.SPECIALS[token - 256].encode("utf-8")
        return bytes([token & 0xFF])

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(int(t)) for t in ids).decode("utf-8", "replace")


class DecisionMockEngine(MockEngine):
    """MockEngine emitting exact FP64 full-vocab `LP` lines driven by a programmable scorer callback.

    `scorer(prompt_text, allowed_ids, sampling) -> (argmax_tok, {tok_id: full_vocab_logprob})`
    For CoT calls (`max_new > 1`), replays `cot_reply` text.
    """

    def __init__(self, tok, scorer, *, cot_reply: str = "Let me check.\n</think>A", max_context: int = 16384):
        super().__init__(tok, "A", max_context=max_context)
        self.scorer = scorer
        self.cot_reply = cot_reply
        self.calls: list[dict] = []
        self.gen = 1
        self.last: dict = {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        text = self.tok.decode(ids)
        rec = {
            "ids": list(ids),
            "text": text,
            "max_new": max_new,
            "sampling": dict(sampling or {}),
            "embeddings": embeddings,
        }
        self.calls.append(rec)
        self.last_prompt = list(ids)
        self.lp_lines = LPLines(cancel)

        if max_new == 1 and (sampling or {}).get("logprobs"):
            allowed = list((sampling or {}).get("allowed_token_ids") or [])
            argmax_tok, lp_map = self.scorer(text, allowed, sampling or {})
            chosen_lp = lp_map[argmax_tok]
            alts = " ".join(f"{tid}:{lp_map[tid]:.6f}" for tid in allowed if tid != argmax_tok and tid in lp_map)
            line = f"LP {chosen_lp:.6f}" + (f" {alts}" if alts else "")
            self.lp_lines.append((argmax_tok, line))
            self.last = {"reused": int(((sampling or {}).get("strata_prefix") or {}).get("tokens") or 0)}
            yield argmax_tok
            return

        # CoT generation path
        reply_ids = self.tok.encode(self.cot_reply, parse_special=True)
        self.last = {"reused": 0}
        for t in reply_ids[:max_new]:
            if cancel.is_set():
                return
            yield t


class FakeSidecarVision:
    """In-memory mock of Strata's sidecar Vision encoder (GENI) that counts encodes."""

    def __init__(self, tmp_dir: Path, n_tokens: int = 4):
        self.dir = tmp_dir
        self.n_tokens = n_tokens
        self.encode_calls = 0

    def encode_all(self, sources, cancel=None):
        self.encode_calls += 1
        out = []
        for i, src in enumerate(sources):
            p = self.dir / f"img{i:013d}.bin"
            p.write_bytes(b"\x00" * 64)
            out.append((str(p), self.n_tokens))
        return out

    def encode(self, src):
        return self.encode_all([src])[0]


def _start_server(svc: Service):
    srv = serve(svc, "127.0.0.1", 0)
    port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, port


def _http_post(port: int, path: str, body: dict | bytes, headers: dict | None = None) -> tuple[int, dict]:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _http_get(port: int, path: str) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# ---------------------------------------------------------------------------- Unit Tests


class DecisionUnitTests(unittest.TestCase):
    def test_spread_order_van_der_corput(self):
        self.assertEqual(spread_order(1), [0])
        self.assertEqual(spread_order(2), [0, 1])
        self.assertEqual(spread_order(4), [0, 2, 1, 3])
        self.assertEqual(sorted(spread_order(7)), list(range(7)))

    def test_cot_budget_sliding_window_and_stats(self):
        b = DecisionCoTBudget(max_cot_share=0.2, cot_window=5)
        # First decision: ceil(0.2 * 1) = 1 -> allowed
        self.assertTrue(b.try_reserve_escalation())
        # Next 4 decisions inside window of 5: ceil(0.2 * w) == 1 -> blocked
        for _ in range(4):
            self.assertFalse(b.try_reserve_escalation())
        st = b.stats()
        self.assertEqual((st["decisions"], st["escalated"]), (5, 1))
        self.assertAlmostEqual(st["cot_share"], 0.2, places=6)
        self.assertAlmostEqual(st["window_cot_share"], 0.2, places=6)
        # 6th decision evicts the 1st (True) -> window now has 0 Trues -> allowed again!
        self.assertTrue(b.try_reserve_escalation())
        self.assertEqual(b.stats()["escalated"], 2)

    def test_content_encoding_decode_and_errors(self):
        payload = b'{"hello":"world"}'
        self.assertEqual(decode_content_encoding(gzip.compress(payload), "gzip", 1024), payload)
        self.assertEqual(decode_content_encoding(gzip.compress(payload), "x-gzip", 1024), payload)
        self.assertEqual(decode_content_encoding(zlib.compress(payload), "deflate", 1024), payload)
        try:
            import zstandard as zstd
            self.assertEqual(decode_content_encoding(zstd.ZstdCompressor().compress(payload), "zstd", 1024), payload)
        except ImportError:
            pass
        with self.assertRaises(DecisionHTTPError) as cm:
            decode_content_encoding(payload, "gzip, deflate", 1024)
        self.assertEqual(cm.exception.status, 415)
        with self.assertRaises(DecisionHTTPError) as cm:
            decode_content_encoding(payload, "br", 1024)
        self.assertEqual(cm.exception.status, 415)
        with self.assertRaises(DecisionHTTPError) as cm:
            decode_content_encoding(b"not-gzip", "gzip", 1024)
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(DecisionHTTPError) as cm:
            decode_content_encoding(gzip.compress(b"x" * 2048), "gzip", 1024)
        self.assertEqual(cm.exception.status, 413)

    def test_wide_codebook_digits_vs_a0_z9_fallback(self):
        # Non-digit-grouping tokenizer -> 00..29 digit trie
        tok_plain = DecisionTokenizer(group_digits=False)
        sc1 = build_choice_scheme(tok_plain, 30)
        self.assertIsNotNone(sc1.trie_paths)
        self.assertEqual(sc1.labels[0], "00")
        self.assertEqual(sc1.labels[29], "29")

        # Digit-grouping tokenizer (e.g. Tekken v15) -> automatic A0..Z9 2-level trie!
        tok_grp = DecisionTokenizer(group_digits=True)
        sc2 = build_choice_scheme(tok_grp, 30)
        self.assertIsNotNone(sc2.trie_paths)
        self.assertEqual(sc2.labels[0], "A0")
        self.assertEqual(sc2.labels[9], "A9")
        self.assertEqual(sc2.labels[10], "B0")
        self.assertEqual(sc2.labels[29], "C9")
        self.assertEqual(len(sc2.trie_paths[0]), 2)

    def test_nemochonk_sampling_keys_and_refuse_gating(self):
        # Legacy nemochonk (no caps in INFO): strips logprobs/pin/ckpt and refuses logprobs
        legacy_keys = StrataEngine.sampling_keys(
            {"logprobs": True, "allowed_token_ids": [65, 66], "strata_prefix": {"tokens": 20}, "strata_checkpoint": False},
            nemochonk=True,
        )
        self.assertEqual(legacy_keys, "")
        legacy_eng = type("E", (), {"nemochonk_engine": True, "info": {"images": 0}})()
        with self.assertRaises(ValueError):
            nemochonk_kind.refuse(legacy_eng, {"logprobs": True})

        # Updated ncx (INFO logprobs=1 pin=1 ckpt_key=1): forwards all keys and passes refuse()
        caps = {"logprobs": 1, "pin": 1, "ckpt_key": 1}
        ncx_keys = StrataEngine.sampling_keys(
            {"logprobs": True, "allowed_token_ids": [65, 66], "strata_prefix": {"tokens": 20}, "strata_checkpoint": False},
            nemochonk=True,
            nemochonk_caps=caps,
        )
        self.assertIn("ckpt=0", ncx_keys)
        self.assertIn("pin=20", ncx_keys)
        self.assertIn("logprobs=0", ncx_keys)
        self.assertIn("allowed=65,66", ncx_keys)
        ncx_eng = type("E", (), {"nemochonk_engine": True, "info": caps})()
        nemochonk_kind.refuse(ncx_eng, {"logprobs": True})  # must not raise


# ---------------------------------------------------------------------------- HTTP E2E Tests


class DecisionHttpTests(unittest.TestCase):
    def _make_svc(self, scorer, *, tok=None, template=TEMPLATE, cot_reply="Reasoning.\n</think>A",
                  vision=None, nemochonk: bool = False):
        tok = tok or DecisionTokenizer()
        eng = DecisionMockEngine(tok, scorer, cot_reply=cot_reply)
        svc = Service(eng, tok, template, model_name="test-model", vision=vision)
        if nemochonk:
            prev = frontend._FAMILY
            svc.nemochonk = True
            svc.set_family("nemochonk")
            self.addCleanup(frontend.use_family, prev)
        return svc, eng

    def test_systemone_choice_noul_score_and_prefix_pin_and_memo(self):
        tok = DecisionTokenizer()
        id_a, id_b = ord("A"), ord("B")
        id_yes, id_no = tok.encode("yes", False)[0], tok.encode("no", False)[0]
        id_Yes, id_No = tok.encode("Yes", False)[0], tok.encode("No", False)[0]
        id_0, id_1, id_2 = ord("0"), ord("1"), ord("2")

        def scorer(text, allowed, sampling):
            if id_a in allowed:
                # Non-label mass = 0.25 (so label_mass = 0.75, verifying raw un-renormalized LP!)
                return id_a, {id_a: math.log(0.60), id_b: math.log(0.15)}
            if id_yes in allowed:
                return id_yes, {id_yes: math.log(0.50), id_Yes: math.log(0.30), id_no: math.log(0.10), id_No: math.log(0.05)}
            return id_2, {id_0: math.log(0.05), id_1: math.log(0.25), id_2: math.log(0.60)}

        svc, eng = self._make_svc(scorer, tok=tok)
        srv, port = _start_server(svc)
        try:
            body = {
                "state": {"ticket": "Charged twice for order #42."},
                "questions": {
                    "team": {
                        "type": "choice",
                        "instructions": "Which team handles this?",
                        "criteria": {"billing": "payments", "shipping": "deliveries"},
                    },
                    "urgent": {"type": "noul", "instructions": "Needs reply within an hour?"},
                    "tone": {"type": "score", "instructions": "How upset?", "criteria": ["calm", "annoyed", "furious"]},
                },
            }
            code, res = _http_post(port, "/v1/systemone", body)
            self.assertEqual(code, 200, res)
            self.assertEqual(res["usage"]["output_tokens"], 0)
            self.assertEqual(res["answers"]["team"]["choice"], "billing")
            self.assertAlmostEqual(res["answers"]["team"]["probabilities"]["billing"], 0.8, places=5)
            self.assertAlmostEqual(res["diagnostics"]["team"]["label_mass"], 0.75, places=5)
            self.assertAlmostEqual(res["answers"]["team"]["confidence"], 0.60, places=5)
            self.assertTrue(res["diagnostics"]["team"]["argmax_is_label"])
            # noul sums yes + Yes (0.80) vs no + No (0.15) -> 0.80 / 0.95
            self.assertAlmostEqual(res["answers"]["urgent"]["noul"], 0.80 / 0.95, places=4)
            # score expected value = (0*0.05 + 1*0.25 + 2*0.60) / 0.90 = 1.45 / 0.90
            self.assertAlmostEqual(res["answers"]["tone"]["score"], 1.45 / 0.90, places=4)
            # Every multi-question call carries pin > 0 and ckpt=0!
            self.assertEqual(len(eng.calls), 3)
            for c in eng.calls:
                self.assertFalse(c["sampling"].get("strata_checkpoint"))
                self.assertGreater(c["sampling"].get("strata_prefix", {}).get("tokens", 0), 0)

            # Second identical request hits BranchMemo -> 0 new engine calls!
            code2, res2 = _http_post(port, "/v1/v1/systemone", gzip.compress(json.dumps(body).encode("utf-8")),
                                     headers={"Content-Encoding": "gzip"})
            self.assertEqual(code2, 200)
            self.assertEqual(res2["answers"], res["answers"])
            self.assertEqual(len(eng.calls), 3)

            # recheck_margin=1.0 bypasses memo and forces fresh solo reads
            code3, _ = _http_post(port, "/v1/systemone", {**body, "recheck_margin": 1.0})
            self.assertEqual(code3, 200)
            self.assertEqual(len(eng.calls), 6)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_systemone_wide_choice_a0_z9_trie(self):
        # Digit-grouping tokenizer with 30 choices -> A0..C9 2-level trie; pick option 13 ("B3")!
        tok = DecisionTokenizer(group_digits=True)
        id_b, id_3 = ord("B"), ord("3")

        def scorer(text, allowed, sampling):
            # Depth 0: A, B, C
            if ord("A") in allowed:
                return id_b, {tid: (math.log(0.85) if tid == id_b else math.log(0.05)) for tid in allowed}
            # Depth 1: digits 0..9; boost '3' after 'B'
            if text.endswith("B"):
                return id_3, {tid: (math.log(0.90) if tid == id_3 else math.log(0.01)) for tid in allowed}
            return allowed[0], {tid: math.log(0.08) for tid in allowed}

        svc, eng = self._make_svc(scorer, tok=tok)
        srv, port = _start_server(svc)
        try:
            criteria = {f"opt_{i:02d}": f"option {i}" for i in range(30)}
            code, res = _http_post(port, "/v1/systemone", {
                "state": "Pick option 13",
                "questions": {"pick": {"type": "choice", "instructions": "Choose best", "criteria": criteria}},
            })
            self.assertEqual(code, 200, res)
            self.assertEqual(res["answers"]["pick"]["choice"], "opt_13")
            self.assertTrue(res["diagnostics"]["pick"]["argmax_is_label"])
            # 1 root read + 3 branch reads (A, B, C) = 4 reads total
            self.assertEqual(len(eng.calls), 4)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_l0_debiasing_cancels_position_bias_and_adaptive_shifts(self):
        # Simulate a model with huge additive +2.0 position bias on slot A, while true semantic score is
        # +0.8 for "billing" and 0.0 for "shipping" and "other".
        pos_bias = {ord("A"): 2.0, ord("B"): 0.0, ord("C"): -0.5}
        sem_score = {"billing": 0.8, "shipping": 0.0, "other": -0.2}

        def scorer(text, allowed, sampling):
            # Parse displayed slot -> option name from prompt lines "A. <name>"
            lps = {}
            for line in text.splitlines():
                if len(line) >= 4 and line[1:3] == ". " and ord(line[0]) in allowed:
                    ch = line[0]
                    name = line[3:].split(":", 1)[0].strip()
                    lps[ord(ch)] = pos_bias.get(ord(ch), 0.0) + sem_score.get(name, 0.0) - 3.0
            best = max(lps, key=lambda t: lps[t])
            return best, lps

        svc, eng = self._make_svc(scorer)
        srv, port = _start_server(svc)
        try:
            # Order 1: shipping first (slot A) -> without debiasing, position bias falsely picks shipping!
            q1 = {"state": "Invoice error", "question": "Route ticket?", "options": ["shipping", "billing", "other"]}
            code_raw, res_raw = _http_post(port, "/v1/decide", q1)
            self.assertEqual(code_raw, 200)
            self.assertEqual(res_raw["answer"], "shipping")  # fooled by slot A bias

            # With L0 cyclic shifts (3 shifts), position bias cancels identically in BOTH caller orders!
            q2 = {"state": "Invoice error", "question": "Route ticket?", "options": ["other", "shipping", "billing"]}
            code_l1, res_l1 = _http_post(port, "/v1/decide", {**q1, "level": "L0", "canonical_order": True})
            code_l2, res_l2 = _http_post(port, "/v1/decide", {**q2, "level": "L0", "canonical_order": True})
            self.assertEqual((code_l1, code_l2), (200, 200))
            self.assertEqual(res_l1["answer"], "billing")
            self.assertEqual(res_l2["answer"], "billing")
            self.assertAlmostEqual(res_l1["probs"]["billing"], res_l2["probs"]["billing"], places=5)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_adaptive_shifts_early_stop(self):
        # Huge margin (+12 nats) on slot matching "winner" -> adaptive_shifts stops after first wave (2 of 5 shifts)
        def scorer(text, allowed, sampling):
            lps = {}
            for line in text.splitlines():
                if len(line) >= 4 and line[1:3] == ". " and ord(line[0]) in allowed:
                    name = line[3:].strip()
                    lps[ord(line[0])] = -0.01 if name == "winner" else -12.5
            best = max(lps, key=lambda t: lps[t])
            return best, lps

        svc, eng = self._make_svc(scorer)
        srv, port = _start_server(svc)
        try:
            code, res = _http_post(port, "/v1/decide", {
                "state": "clear case",
                "question": "Pick winner",
                "options": ["a", "b", "winner", "d", "e"],
                "level": "L0",
                "adaptive_shifts": True,
                "adaptive_wave": 2,
                "adaptive_min_shifts": 2,
                "adaptive_margin": 8.5,
            })
            self.assertEqual(code, 200)
            self.assertEqual(res["answer"], "winner")
            self.assertEqual(len(eng.calls), 2)  # stopped early after 2 shifts instead of 5!
        finally:
            srv.shutdown()
            srv.server_close()

    def test_runoff_shortlist_and_openai_decisions_route(self):
        tok = DecisionTokenizer()
        id_yes, id_no = tok.encode("yes", False)[0], tok.encode("no", False)[0]
        id_Yes, id_No = tok.encode("Yes", False)[0], tok.encode("No", False)[0]

        def scorer(text, allowed, sampling):
            if id_yes in allowed:
                # Pointwise runoff stage: rate "gold" high, "silver"/"bronze" medium, "junk" tiny
                p_yes = 0.90 if "gold" in text else 0.50 if ("silver" in text or "bronze" in text) else 0.001
                return (id_yes if p_yes >= 0.5 else id_no), {
                    id_yes: math.log(p_yes * 0.9), id_Yes: math.log(p_yes * 0.1),
                    id_no: math.log((1 - p_yes) * 0.9), id_No: math.log((1 - p_yes) * 0.1),
                }
            # Pairwise/shortlist stage: prefer "gold"
            lps = {}
            for line in text.splitlines():
                if len(line) >= 4 and line[1:3] == ". " and ord(line[0]) in allowed:
                    name = line[3:].split(":", 1)[0].strip()
                    lps[ord(line[0])] = -0.1 if name == "gold" else -2.0
            best = max(lps, key=lambda t: lps[t])
            return best, lps

        svc, eng = self._make_svc(scorer, tok=tok)
        srv, port = _start_server(svc)
        try:
            code, res = _http_post(port, "/v1/decisions", {
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "Pure 24k bullion"}]}],
                "runoff": True,
                "safety_identifier": "ignored-ok",
                "questions": [
                    {
                        "type": "choice",
                        "name": "metal",
                        "instructions": "Identify metal",
                        "choices": [
                            {"value": "junk"}, {"value": "silver"}, {"value": "gold"}, {"value": "bronze"},
                        ],
                    },
                    {
                        "type": "choice",
                        "name": "flag",
                        "instructions": "Is authentic?",
                        "choices": [{"value": True}, {"value": False}],
                    },
                    {"type": "predicate", "name": "valuable", "instructions": "Is it valuable?"},
                ],
            })
            self.assertEqual(code, 200, res)
            self.assertEqual(res["object"], "decision")
            self.assertEqual(res["answers"][0]["choice"], "gold")
            # Boolean values preserved on /v1/decisions!
            self.assertIsInstance(res["answers"][1]["choice"], bool)
            self.assertEqual(res["answers"][2]["type"], "predicate")
            self.assertEqual(len(res["diagnostics"]), 3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_nemochonk_skip_vs_low_and_adaptive_cot_with_budget_cap(self):
        # Verify NemoChonk default thinking_mode="skip" ends prompt with [THINK][/THINK],
        # while thinking_mode="low" / adaptive CoT generates thinking stopped at [/THINK] (NOT </think>)!
        def scorer(text, allowed, sampling):
            # Post-CoT readout sees our generated thought; fast pass has narrow margin (0.1 nats) to trigger CoT!
            if "Thought done." in text:
                return ord("B"), {ord("A"): math.log(0.05), ord("B"): math.log(0.90)}
            return ord("A"), {ord("A"): math.log(0.48), ord("B"): math.log(0.45)}

        svc, eng = self._make_svc(
            scorer,
            template=NEMOCHONK_TEMPLATE,
            cot_reply="[THINK]Thought done.[/THINK]",
            nemochonk=True,
        )
        svc.decision_budget = DecisionCoTBudget(max_cot_share=0.5, cot_window=2)
        srv, port = _start_server(svc)
        try:
            # 1) Default thinking_mode="skip": prompt ends with [THINK][/THINK], 0 output tokens
            code1, res1 = _http_post(port, "/v1/systemone", {
                "state": "Ambiguous ticket",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"x": None, "y": None}}},
            })
            self.assertEqual(code1, 200, res1)
            self.assertEqual(res1["usage"]["output_tokens"], 0)
            self.assertTrue(eng.calls[0]["text"].endswith("[THINK][/THINK]"))

            # 2) Adaptive CoT on /v1/decide: fast pass margin < tau -> escalates to CoT, stops on [/THINK], flips to y!
            code2, res2 = _http_post(port, "/v1/decide", {
                "state": "Ambiguous ticket 2",
                "question": "Pick",
                "options": ["x", "y"],
                "adaptive": True,
                "tau": 0.5,
            })
            self.assertEqual(code2, 200, res2)
            self.assertEqual(res2["route"], "cot")
            self.assertEqual(res2["answer"], "y")
            self.assertEqual(res2["first_pass"]["answer"], "x")
            self.assertGreater(res2["reasoning_tokens"], 0)

            # 3) Budget cap (max_cot_share=0.5, window=2): 2nd consecutive escalation is capped!
            code3, res3 = _http_post(port, "/v1/decide", {
                "state": "Ambiguous ticket 3",
                "question": "Pick",
                "options": ["x", "y"],
                "adaptive": True,
                "tau": 0.5,
            })
            self.assertEqual(code3, 200)
            self.assertEqual(res3["route"], "one_forward")

            # 4) GET /v1/stats reflects exact counts
            st_code, stats = _http_get(port, "/v1/stats")
            self.assertEqual(st_code, 200)
            self.assertEqual(stats["decisions"], 3)
            self.assertEqual(stats["escalated"], 1)

            # 5) Explicit thinking_mode="low" runs CoT directly on /v1/systemone
            code4, res4 = _http_post(port, "/v1/systemone", {
                "state": "Direct low effort",
                "thinking_mode": "low",
                "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"x": None, "y": None}}},
            })
            self.assertEqual(code4, 200, res4)
            self.assertEqual(res4["answers"]["q"]["choice"], "y")
            self.assertGreater(res4["usage"]["output_tokens"], 0)
            self.assertIn("reasoning", res4["diagnostics"]["q"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vision_reuse_box_and_conversation_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            vision = FakeSidecarVision(Path(td), n_tokens=4)

            def scorer(text, allowed, sampling):
                # For box edges: pick top=0.80, bottom=0.20 (crossed -> must sort!), left=0.10, right=0.90
                # Grid step=0.2 -> 6 points: A=0.0, B=0.2, C=0.4, D=0.6, E=0.8, F=1.0
                if "top edge" in text:
                    pick = ord("E")
                elif "bottom edge" in text:
                    pick = ord("B")
                elif "left edge" in text:
                    pick = ord("B")
                elif "right edge" in text:
                    pick = ord("F")
                else:
                    pick = allowed[0]
                return pick, {tid: (math.log(0.85) if tid == pick else math.log(0.02)) for tid in allowed}

            svc, eng = self._make_svc(scorer, vision=vision)
            srv, port = _start_server(svc)
            try:
                code, res = _http_post(port, "/v1/systemone", {
                    "images": [_tiny_png_b64()],
                    "conversation": {"messages": [{"role": "user", "content": "Looking at checkout page"}, {"role": "assistant", "content": "Ready."}]},
                    "questions": {
                        "btn": {"type": "box", "instructions": "Locate checkout button", "criteria": {"step": 0.2, "aggregate": "mode"}},
                        "ok": {"type": "choice", "instructions": "Visible?", "criteria": {"yes_vis": None, "no_vis": None}},
                    },
                })
                self.assertEqual(code, 200, res)
                # Encoded ONCE across all 5 reads (4 box edges + 1 choice)!
                self.assertEqual(vision.encode_calls, 1)
                self.assertEqual(len(eng.calls), 5)
                # Crossed top(0.8)/bottom(0.2) sorted to top=0.2, bottom=0.8 with moved=True!
                box = res["answers"]["btn"]["box"]
                self.assertEqual(box, {"top": 0.2, "bottom": 0.8, "left": 0.2, "right": 1.0})
                self.assertTrue(res["answers"]["btn"]["edges"]["top"]["moved"])
                self.assertTrue(res["answers"]["btn"]["edges"]["bottom"]["moved"])
                self.assertFalse(res["answers"]["btn"]["edges"]["left"]["moved"])
                # Conversation history present in rendered prompt
                self.assertIn("Looking at checkout page", eng.calls[0]["text"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_batch_prior_and_error_codes(self):
        # 8-item batch with uniform bias toward A; item 7 has slightly stronger signal for B -> batch prior flips it!
        def scorer(text, allowed, sampling):
            if "target_b" in text:
                return ord("A"), {ord("A"): -0.30, ord("B"): -0.50}
            return ord("A"), {ord("A"): -0.10, ord("B"): -2.50}

        svc, _ = self._make_svc(scorer)
        srv, port = _start_server(svc)
        try:
            items = [{"state": f"case_{i}", "question": "Classify", "options": ["a", "b"]} for i in range(7)]
            items.append({"state": "target_b", "question": "Classify", "options": ["a", "b"]})
            code, res = _http_post(port, "/v1/decide", {"items": items, "prior": "batch", "prior_strength": 1.0})
            self.assertEqual(code, 200, res)
            self.assertEqual(res["decisions"][0]["answer"], "a")
            self.assertEqual(res["decisions"][7]["answer"], "b")

            # Validation & status codes
            c400, _ = _http_post(port, "/v1/systemone", {"state": "x", "unknown_field": 1, "questions": {"q": {"type": "noul", "instructions": "y"}}})
            self.assertEqual(c400, 400)
            c501a, _ = _http_post(port, "/v1/systemone", {"state": "x", "audio": [], "questions": {"q": {"type": "noul", "instructions": "y"}}})
            self.assertEqual(c501a, 501)
            c501v, _ = _http_post(port, "/v1/systemone", {"images": [_tiny_png_b64()], "questions": {"q": {"type": "noul", "instructions": "y"}}})
            self.assertEqual(c501v, 501)
            c415, _ = _http_post(port, "/v1/systemone", b"{}", headers={"Content-Encoding": "gzip, deflate"})
            self.assertEqual(c415, 415)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_nemochonk_mock_subprocess_e2e_logprobs_and_pin(self):
        """Real subprocess StrataEngine <-> nemochonk_mock_engine.py (NEMOCHONK_MOCK_LOGPROBS=1) E2E."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rec_path = td_p / "gens.txt"
            script_path = td_p / "script.json"
            script_path.write_text(json.dumps([ord("A")]), encoding="utf-8")
            if os.name == "nt":
                exe = td_p / "strata-nemochonk.bat"
                exe.write_text(f'@echo off\r\n"{sys.executable}" "{MOCK_NCX}" %*\r\n', encoding="utf-8")
            else:
                exe = td_p / "strata-nemochonk"
                exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{MOCK_NCX}" "$@"\n', encoding="utf-8")
                exe.chmod(0o755)
            env = {**os.environ, "NEMOCHONK_MOCK_LOGPROBS": "1"}
            eng = StrataEngine(
                str(exe),
                ["--model", "dummy.strata", "--ctx", "4096",
                 "--script", str(script_path), "--record", str(rec_path)],
                cwd=str(ROOT),
                env=env,
            )
            try:
                self.assertTrue(eng.nemochonk_engine)
                self.assertEqual(eng.info.get("logprobs"), 1)
                self.assertEqual(eng.info.get("pin"), 1)
                tok = DecisionTokenizer()
                svc = Service(eng, tok, NEMOCHONK_TEMPLATE, model_name="nemochonk-ultra")
                prev = frontend._FAMILY
                svc.nemochonk = True
                svc.set_family("nemochonk")
                self.addCleanup(frontend.use_family, prev)
                srv, port = _start_server(svc)
                try:
                    code, res = _http_post(port, "/v1/systemone", {
                        "state": "Shared NemoChonk state text " * 10,
                        "questions": {
                            "q1": {"type": "choice", "instructions": "First?", "criteria": {"alpha": None, "beta": None}},
                            "q2": {"type": "choice", "instructions": "Second?", "criteria": {"gamma": None, "delta": None}},
                        },
                    })
                    self.assertEqual(code, 200, res)
                    self.assertEqual(res["answers"]["q1"]["choice"], "alpha")
                    self.assertEqual(res["answers"]["q2"]["choice"], "gamma")
                    self.assertEqual(res["usage"]["output_tokens"], 0)
                    self.assertIn("cached_tokens", res["usage"])
                    gen_lines = rec_path.read_text(encoding="utf-8").strip().splitlines()
                    self.assertEqual(len(gen_lines), 2)
                    for gl in gen_lines:
                        self.assertTrue(gl.startswith("GEN 1 "), gl)
                        self.assertIn("logprobs=0", gl)
                        self.assertIn("allowed=65,66", gl)
                        self.assertIn("ckpt=0", gl)
                        self.assertIn("pin=", gl)
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                eng.close()

    def test_decide_cot_no_colon_cue_and_trie_root_ckpt(self):
        """Regression: /v1/decide CoT reads right after [/THINK] (no ':A' BPE clash) and trie root saves ckpt."""
        tok = DecisionTokenizer(group_digits=True)
        # Simulate Tekken v15 merging ':A' so an appended 'Answer:' cue would fail _single_token_id
        orig_encode = tok.encode
        def _encode_colon_merge(text: str, parse_special: bool = True) -> list[int]:
            if ":A" in text and not parse_special:
                return [999]
            return orig_encode(text, parse_special=parse_special)
        tok.encode = _encode_colon_merge

        seen_ckpts: list[bool] = []
        def _scorer(_text, allowed, sampling):
            seen_ckpts.append(bool(sampling.get("strata_checkpoint")))
            lps = {tid: (-0.01 if tid == allowed[0] else -10.0) for tid in allowed}
            return allowed[0], lps

        eng = DecisionMockEngine(tok, _scorer, cot_reply="thinking step[/THINK]")
        svc = Service(eng, tok, NEMOCHONK_TEMPLATE, model_name="nemochonk-ultra")
        prev = frontend._FAMILY
        svc.nemochonk = True
        svc.set_family("nemochonk")
        self.addCleanup(frontend.use_family, prev)
        srv, port = _start_server(svc)
        try:
            code, res = _http_post(port, "/v1/decide", {
                "context": "Bat and ball.",
                "question": "Ball cost?",
                "options": ["$0.05", "$0.10"],
                "thinking_mode": "low",
            })
            self.assertEqual(code, 200, res)
            self.assertEqual(res["route"], "cot")
            self.assertTrue(res["argmax_is_label"])
            self.assertGreater(res["label_mass"], 0.9)

            seen_ckpts.clear()
            code2, res2 = _http_post(port, "/v1/systemone", {
                "state": "Pick city_00.",
                "questions": {
                    "dest": {
                        "type": "choice",
                        "instructions": "City?",
                        "criteria": {f"city_{i:02d}": None for i in range(30)},
                    }
                },
            })
            self.assertEqual(code2, 200, res2)
            self.assertIn("cached_tokens", res2["usage"])
            self.assertTrue(seen_ckpts[0], "trie depth-0 root must save checkpoint for depth-1 branches")
            self.assertTrue(all(not c for c in seen_ckpts[1:]), "trie depth-1 leaves must stay ckpt=0")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
