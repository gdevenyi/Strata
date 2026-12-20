# Typed Decision Endpoints

Strata can use the loaded chat model as a zero-decode classifier and probability readout engine without loading a second model.

## Endpoints

| API | Route | Notes |
|---|---|---|
| TypeSafe / System One | `POST /v1/systemone` (alias `/v1/v1/systemone`) | `choice` (2–255), `noul`, `score` (1–10), `box` (4-edge image grid); accepts plain JSON or `Content-Encoding: gzip`, `x-gzip`, `deflate`, or `zstd` |
| OpenAI Decisions | `POST /v1/decisions` (alias `/v1/v1/decisions`) | `predicate`, `choice` (string or boolean values), `score` |
| AnyJev Decision Gateway | `POST /v1/decide` (alias `/v1/v1/decide`) | Single item or `{"items": [...]}` batch; `choice`, `yes_no`/`noul`, `score` |
| Decision Escalation Stats | `GET /v1/stats` | Total decisions, CoT escalations, cumulative and sliding-window CoT share |

## How it works

Each question is rendered through the loaded model's chat template with thinking off by default (`thinking_mode: "skip"`). On always-think models such as NemoChonk-Nano-95B-A7B, `"skip"` closes an empty `[THINK][/THINK]` block before reading the label so the first token's probability lands on the answer labels rather than `[THINK]`.

The engine evaluates only the prompt (0 decode steps past prefill) and computes exact FP64 full-vocabulary `log_softmax` over the candidate label token IDs (`LP` line). This preserves:

- `probabilities`: softmax over the candidate labels,
- `label_mass`: total full-vocabulary probability placed on the candidate labels,
- `confidence`: chosen label probability multiplied by `label_mass`,
- `margin`: gap between the top two options,
- `argmax_is_label`: whether the model's unconstrained top token is one of the labels.

Multi-question requests and multi-rotation debiasing passes compute the longest common token prefix (`pin=N`) and mark disposable queries with `ckpt=0`, so the shared state (and conversation history or images) is prefilled once and reused across every question. Exact repeated reads hit an in-memory 8,192-entry LRU memo cache (`--decision-memo-size`).

## Example

```bash
curl http://127.0.0.1:8080/v1/systemone -H "Content-Type: application/json" -d '{
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {"billing": "payments and refunds", "shipping": "deliveries"}
    },
    "urgent": {
      "type": "noul",
      "instructions": "Does the customer need a reply within the hour?"
    },
    "tone": {
      "type": "score",
      "instructions": "How upset is the customer?",
      "criteria": ["calm", "annoyed", "furious"]
    }
  }
}'
```

## Options

- **`debias`: `"none"` (default), `"l0"`, or `"runoff"`** (`runoff: true` is an alias for `"runoff"`):
  - `"l0"` runs cyclic option rotations (with optional `canonical_order`, `max_permutations`, `adaptive_shifts`, `adaptive_wave`, `adaptive_margin`, `combine: "logmean"|"mean"`, and `prior: "none"|"content_free"|"batch"`).
  - `"runoff"` scores each option pointwise as yes/no, keeps the top 99% odds shortlist (at least 3), and compares the shortlist across balanced rotations.
- **`thinking_mode`: `"skip"` (default) or `"low"`** (or `reasoning_effort`): `"low"` runs model-native thinking first, closes the dialect's thinking block if needed (`[/THINK]` on NemoChonk, `</think>` on Qwen/Ling-3.2), and reads exact label probabilities right after it.
- **Adaptive CoT escalation:** set `reasoning_margin` (`0..1`) and `reasoning_budget` (`1..65536`) on `/v1/systemone` and `/v1/decisions`, or `adaptive: true` and `tau` on `/v1/decide`. Server-wide escalation share is bounded by `--decision-max-cot-share` (default `0.2`, `<0` disables) over `--decision-cot-window` (default `1000`, `0` = cumulative), or `STRATA_DECISION_MAX_COT_SHARE` / `STRATA_DECISION_COT_WINDOW`.
- **`conversation`:** pass an OpenAI chat request object (`messages`, optional `tools`) with `layout: "state_first"` to reuse a live chat prefix directly from the engine cache.
- **Wide choices (27–255 options) and `box`:** uses multi-digit tries when digits stay unmerged, and automatically falls back to a 2-level `A0..Z9` trie on digit-grouping tokenizers (such as NemoChonk's Tekken v15).

## Engine support

Supported in v1 on:

- Core `strata` (`Qwen3.8-Flash-Next`, `Qwen3.6-35B-A3B`, `Qwen3.5`, `Gyro`; CUDA, HIP, Metal, CPU, SYCL), including `--parallel` (`max_tokens=1` admission) and `--replicas`,
- NemoChonk `.strata` pack runtime (`ncx`, advertising `logprobs=1 pin=1 ckpt_key=1`).

Engines that do not advertise `logprobs=1` return HTTP `400` cleanly.
