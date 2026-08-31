# Prompt-only Catan — implementation plan

**Status:** contract for a **parallel** workstream (not Phase 2/3).  
**Does not replace** QLoRA SFT, Gate B, GRPO, or Gate C.  
**Does not train weights.**  
**Updated:** 2026-08-31

Companion contracts: [`SCOPE.md`](SCOPE.md) §2 / §3.2, [`EVAL_PROTOCOL.md`](EVAL_PROTOCOL.md) §2.4, [`SEED_REGISTRY.md`](SEED_REGISTRY.md), [`TEACHER_POV.md`](TEACHER_POV.md), [`ARCHITECTURE.md`](ARCHITECTURE.md) §5.

Ticket index: [`tickets/BACKLOG.md`](tickets/BACKLOG.md) (26–32).

---

## Problem Statement

The project’s headline path trains a 9B model to play Catan. That is slow, GPU-rental-bound, and still in Phase 2. Separately, we already have a live play loop (`LLMPlayer` → OpenAI-compatible HTTP → JSON action index → `first_legal`) that does **not** require a trained adapter.

We do not yet have a first-class way to:

1. Point that loop at an off-the-shelf instruct / frontier model and **know the model is actually choosing**.
2. Improve play with prompts, retries, and optional scaffolding **without touching** the canonical SFT renderer.
3. Publish numbers that are comparable to Gate B / Gate C **without being mistaken for them**.
4. Use a prompted seat as a **baseline opponent** for the trained 9B later.

Prior art already did the naive version: [catan-bench](https://github.com/vmmadathil/catan-bench) (turn-by-turn frontier prompting on Catanatron) and [HexMachina](https://arxiv.org/abs/2506.04651) (frontier model rewrites player *code*). Both are interesting. Neither is implemented here as a measured, POV-safe, resume-safe workstream.

## Solution

Add a **prompt-only play profile** next to the existing SFT path:

- Same engine, same `LLMPlayer` seam, same arena fixtures, same `first_legal` last-resort.
- A **separate** play-prompt family (`PLAY_PROMPT_VERSION`) so SFT parity stays byte-identical.
- A **retry-on-illegal** decide loop so silent `first_legal` cannot launder skill.
- A **provider-aware** client (timeouts, 429 backoff, token/cost caps, no key logging).
- **Runged probes** (1 game → 8 games → 40 games → optional 200) with abort criteria.
- Optional later rungs: high-leverage hybrid, few-shot from `expert-v1`, engine tools.
- HexMachina-style code evolution stays **out of this workstream**.

From the user’s perspective: “Point `catan-prompt-only` at Claude / GPT / Gemini / a hosted instruct model, watch a game, get a protocol-shaped JSON report that says whether the *model* played, and never confuse that report with Gate B.”

---

## What we are trying to achieve

These are the **only** success criteria for this workstream. They are not Gate B / Gate C.

| ID | Goal | Why it exists | Fulfilled if… |
|---|---|---|---|
| **P1** | **Play complete legal games** against the bot ladder without crashing | Plumbing must work before any skill claim | Finished games; engine never sees an illegal action (retry or `first_legal`) |
| **P2** | **The model is the player** | catan-bench looked like it “worked” while fallback / mechanical errors carried games | After retries, `parse_rate_model` and `legality_rate_model` are high; `fallback_rate` is low; reports split retry vs fallback |
| **P3** | **Honest skill snapshot vs WeightedRandom** | Same-table 4p win-share is the only WR claim this repo allows | 40-game `ladder-4p` (or 200 if cost-justified) with Wilson CIs; `win_share_gap[candidate,weightedrandom]` published; **not** labeled Gate B |
| **P4** | **Comparable baseline for the trained 9B** | SCOPE already calls frontier prompting an “interesting comparison, not a success criterion” | Same fixtures / seeds / POV / fallback policy as SFT evals; `candidate_kind: prompt-only` |
| **P5** | **Watchable, debuggable play** | Failure taxonomy needs raw completions, not just win rate | Spectate + per-decision log (prompt id, raw text, parse error, retries, tokens, latency) |
| **P6** | **Bounded cost and blast radius** | Frontier APIs can burn hundreds of dollars on a mistaken 200-game ladder | Hard `$` / token / game caps; resume-safe writes; CI never calls a real API or downloads 9B |
| **P7** | **Do not contaminate training** | Canonical renderer + `PROMPT_VERSION` + holdout seeds are Phase-1/2 locks | Play prompts never used as SFT labels; `eval_holdout` never used as few-shot; no `PROMPT_VERSION` bump unless the *canonical* renderer changes |

### Explicit non-goals (this workstream)

| Non-goal | Why |
|---|---|
| Beat AlphaBeta / clear Gate C | Turn-by-turn prompting did not do this in catan-bench; HexMachina did it by evolving *code*. Different project. |
| Clear Gate B | Gate B is an SFT promotion gate. A prompted Claude that beats WR is a **comparison**, not an SFT exit. |
| Train or continue-train any weights | No SFT, no GRPO, no LoRA on the prompted model. |
| Replace the 9B path | SCOPE G2 stays: a self-contained cheap-to-serve model. Prompt-only is the opposite cost shape. |
| Player-to-player natural-language trading | Catanatron has no domestic negotiation (SCOPE §12.5 / R6). Maritime only. |
| Native Anthropic / Gemini SDKs in v1 | OpenAI-compatible HTTP only (OpenAI, OpenRouter, LiteLLM, Groq, vLLM, Azure-compatible). Native adapters later. |
| HexMachina / self-modifying player code | Out of scope (sandbox, GPL, eval identity). See §Out of Scope. |
| Untrained Qwen3.5-9B as the hero player | 9B zero-shot will mostly exercise `first_legal`. Use it only as a negative control. |
| Claiming “LLMs can play Catan” from parse rate | Smoke parse/legality is not skill (EVAL_PROTOCOL, AGENTS.md). |

---

## Will it fulfill that?

Honest prediction, given catan-bench, HexMachina, and **this repo’s current loop**.

### P1 — complete legal games — **yes**

Already true today: `LLMPlayer` never returns an illegal action. The engine stays up. Ticket 16 + mock serve + `catan-play-endpoint` proved this on CPU.

**Gap:** games complete even when the model never chose. P1 alone is worthless as skill evidence.

### P2 — the model is the player — **yes, if we build the retry loop; no, if we ship today’s loop**

Today: one completion → parse fail or out-of-range → immediate `first_legal`. `max_tokens=128`. Structured schema says `rationale` while the parser reads `reasoning`. Frontier models that “think” then emit JSON get truncated. A 40-game WR number from this loop would be **partly first_legal**.

**Fulfillment condition:** retries (default 2) with the parser error fed back; `max_tokens` default 512 for prompt-only; parse `reasoning` *or* `rationale`; count `retry_count` separately from `fallback_count`. Promote a probe to “skill snapshot” only if post-retry legality ≥ **0.95** (P1 plumbing) and fallback after retries ≤ **0.10**. If a model cannot clear that on 8 games, **stop** — do not spend on 40.

This is the highest-leverage code change in the whole plan.

### P3 — honest WR snapshot — **maybe; 40 games can tell, 8 cannot**

| Outcome | What it means | What we do |
|---|---|---|
| Candidate win share **>** WR, fallback ≤ 10%, turns not ~163 | Prompt-only is a real baseline | Optional 200-game comparison on `ladder_sft_gate` (still not Gate B) |
| Win share ≈ Random, or fallback high | Model is not playing Catan; it is formatting poorly or locally greedy | Stop. Fix prompts/retries, or accept “prompt-only is a weak baseline” |
| Win share > WR but avg turns ≫ bot norms | Classic catan-bench failure (stall / no plan B) | Publish turns + action histogram; do **not** call it skilled |
| Win share > WR only because `first_legal` is strong on this fixture | Laundered skill | Disqualify if fallback > 10% |

**Will a prompted frontier model beat WeightedRandom on `ladder-4p`?** Unknown. catan-bench’s write-up says narrow mechanical errors and 163-turn games. Our numbered legal-action list + retries should beat *their* format failures. That is not the same as beating WR. **Do not promise P3.** Promise a *measured* P3.

40 finished 4p games is a **snapshot** (Wilson intervals will be wide). It is enough to decide whether a 200-game spend is justified. It is **not** enough to claim “beats WR” in the Gate B sense.

### P4 — baseline for the 9B — **yes, by construction**

Same `ladder-4p` / `ab-4p` seats, same seed registry names, same POV, same last-resort `first_legal`. The trained adapter and the prompted seat become two `candidate_kind` values on the same fixture identity. This is the one goal that is **almost free** once P1–P2 exist.

### P5 — debuggable — **yes, if we log decisions; no, if we only keep MatchStats**

Current counters are five integers. That cannot drive a taxonomy (ticket 18’s cousin). Prompt-only **must** persist per-decision rows (even when the game is not recorded as a v2 training trajectory).

### P6 — bounded cost — **yes, only with hard caps**

Order-of-magnitude (one LLM seat, others bots):

| Assumption | Value |
|---|---|
| Model calls / game | 50–100 (ROLL already auto-played; discards/robber/trades add) |
| Input tokens / call | ~2.0–3.5k (canonical) or ~3–6k (play-prompt + few-shot) |
| Output tokens / call | 128 today; 200–600 with reasoning |
| Wall clock / game | 3–15 min depending on provider latency |
| 8 games | hundreds of thousands of tokens; dollars on Haiku/mini; tens on a flagship |
| 40 games | low tens (cheap model) to low hundreds (flagship) of dollars |
| 200 games | often a bad buy unless P3 at 40 was clearly positive |

Without a `$` cap and a per-game timeout, P6 fails. CI must stay mock-only.

### P7 — no training contamination — **yes, if play prompts are a different module**

Hard rule: **do not** change `render_system_prompt` / `render_user_prompt` for prompt-only skill. Those are SFT-locked. A new `play/prompts.py` (or `data/play_renderer.py`) with `PLAY_PROMPT_VERSION` keeps P7. Few-shot may read `expert-v1` / `train_main` only — never `eval_holdout`.

### Goals this workstream will **not** fulfill (even if every ticket ships)

- SCOPE **G2** (beat pinned AlphaBeta with a 9B).
- A cheap forever-after serving story (API $ per decision, forever).
- Human-style table talk / deals.
- HexMachina’s 54% vs AlphaBeta (that was evolved code, not a seated LLM).

**Bottom line:** this plan **will** fulfill “we can sit an off-the-shelf LLM at a Catanatron table, prove it chose, and publish an honest baseline.” It **will not** fulfill “we skipped training and still get a self-contained champion.” If the hidden goal is Gate C without GPU, **stop here** — pick HexMachina-style evolution or keep SFT/GRPO.

---

## User Stories

1. As a researcher, I want to point the existing player at a frontier API without training, so that I can see whether prompting is even in the same league as WeightedRandom.
2. As a researcher, I want retry-on-illegal instead of instant `first_legal`, so that fallback cannot masquerade as model skill.
3. As a researcher, I want parse / legality / retry / fallback counted separately, so that I know who played.
4. As a researcher, I want `max_tokens` high enough for JSON-after-reasoning, so that thinking models are not truncated mid-object.
5. As a researcher, I want a play-prompt family that I can change freely, so that I am not forced to bump SFT `PROMPT_VERSION`.
6. As a researcher, I want play prompts to stay POV-safe, so that a prompted model does not play a different (fully observed) game than the 9B.
7. As a researcher, I want phase-specific addenda (placement, robber/7, maritime, endgame), so that one generic rules blob is not the only strategy signal.
8. As a researcher, I want few-shot examples from expert trajectories of the same phase / action class, so that the model sees legal JSON and decent policy without weight updates.
9. As a researcher, I want those few-shots to be POV-safe and never drawn from `eval_holdout`, so that I do not leak privileged hands or contaminate later holdout evals.
10. As a researcher, I want to auto-play singleton and pure-`ROLL` decisions, so that I do not pay an API call for a forced roll.
11. As a researcher, I want an optional high-leverage mode (LLM only on placement / robber / build / dev / non-trivial trade), so that cost drops without pretending END_TURN needs GPT-4.
12. As a researcher, I want optional engine tools (`what_if`, VF score) later, so that the model can check a candidate without my training a value head — and I want reports to declare that oracle.
13. As an operator, I want OpenAI-compatible `base_url` + `model` + `api_key` from env, so that OpenAI, OpenRouter, LiteLLM, and vLLM all work.
14. As an operator, I want 429 / 5xx / timeout retries with backoff and `Retry-After`, so that a blip does not first_legal an opening settlement.
15. As an operator, I want a hard cost cap and a token cap, so that a 200-game flagship ladder cannot start by accident.
16. As an operator, I want per-game and per-match timeouts, so that a hung provider cannot sit on a GPU-less machine overnight.
17. As an operator, I want crash-safe resume of a ladder (append-only shard + skip finished seeds), so that a laptop sleep does not waste $40.
18. As an operator, I want every report to record provider, model id, pin/date, prompt versions, decoding, retry policy, and seed range, so that numbers are reproducible.
19. As an operator, I want CI to use only the mock server, so that PRs never need API keys or 9B downloads.
20. As a spectator, I want `catan-spectate` to accept the play profile and higher `max_tokens`, so that I can watch a prompted game the same way I watch SFT.
21. As a debugger, I want a per-decision JSONL (raw completion, error, retries, tokens, latency, action type), so that I can build a prompt-only failure taxonomy.
22. As a debugger, I want the parser to accept `reasoning` and `rationale`, markdown fences, and leading prose, so that provider quirks do not all become fallbacks.
23. As a debugger, I want out-of-range / non-int / missing-action / empty-content / refusal to be distinct error codes, so that I know what to fix.
24. As an evaluator, I want prompt-only to run on `ladder-4p` and `ab-4p` seat lists, so that comparison to SFT is apples-to-apples.
25. As an evaluator, I want prompt-only **not** to write `gate: B` or `promoted: true`, so that nobody promotes an API bill to Stage-1 exit.
26. As an evaluator, I want “beats WR” to remain same-table win-share, so that a 30% 4p win rate is not celebrated.
27. As an evaluator, I want unfinished games (1000-turn cap) counted separately, so that stalling is visible.
28. As an evaluator, I want avg turns and an action-type histogram, so that “no plan B” and “never monopoly” show up.
29. As an evaluator, I want a cheap-model plumbing probe before a flagship spend, so that I debug JSON before I debug strategy.
30. As an evaluator, I want an untrained 9B negative-control recipe, so that I can show first_legal-heavy play vs a frontier seat.
31. As a later-phase researcher, I want the prompted seat to be a `candidate_player` the SFT arena already accepts, so that “9B vs Claude-prompted” is a fixture, not a rewrite.
32. As a license-conscious operator, I want a written warning that game states go to a third-party API and Catanatron is GPL-3.0, so that I do not accidentally publish a combined artifact or leak eval seeds to a provider that trains on logs.
33. As a security-conscious operator, I want API keys never written to reports, replays, or traces, so that `outputs/` is publishable.
34. As an agent working the backlog, I want this workstream ticketed separately from 17–21, so that I do not drop Gate B to prompt Claude.

---

## Implementation Decisions

### D1 — Parallel workstream, not a phase takeover

- Phase 2 (ticket 17) stays the training headline.
- Prompt-only tickets are 26+.
- Reports use `"protocol_version": "v1"`, `"workstream": "prompt-only"`, `"candidate_kind": "prompt-only"`.
- Never set Gate B / Gate C promotion flags from this path.

### D2 — One decide seam: `LLMPlayer`

Do not create a second Catanatron `Player` for v1. Extend `LLMPlayer`:

- Existing: `complete_fn` or `base_url`, `first_legal`, ROLL/singleton auto-play, eval counters.
- Add: `max_retries` (default **2** extra attempts after the first failure), `max_tokens` (prompt-only default **512**), `play_prompt` flag, richer counters (`retry_count`, `error_hist`, `prompt_tokens`, `completion_tokens`, `latency_ms`).
- SFT / Gate B callers keep today’s defaults (`max_retries=0`, `max_tokens=128`, canonical renderer) so ticket 17 numbers stay comparable.

### D3 — Last-resort fallback stays `first_legal`

Locked (SCOPE §12.12). Prompt-only **does not** change the last-resort action. It changes **when** we resort to it. After retries are exhausted, `first_legal` still keeps the game alive. Skill metrics must treat that decision as a fallback.

### D4 — Canonical renderer is frozen for this workstream

- `PROMPT_VERSION` / `render_system_prompt` / `render_user_prompt` change only if SFT play text must change (existing rule: bump + parity tests).
- Prompt-only skill work uses `render_play_system_prompt` / `render_play_user_prompt` and `PLAY_PROMPT_VERSION`.
- Default probe **A** still uses the canonical renderer (fair vs SFT). Richer play prompts are probe **B+**.
- CI: existing `test_prompt_parity.py` must stay green without modification of expected canonical bytes.

### D5 — Play-prompt contents (v1)

Play system prompt may add, on top of the canonical rules + static board + POV:

- A short **strategy card** (pip diversity, 8/6 blocking, hand ≤7 before roll, city vs third settlement when ore/wheat is the bottleneck, maritime before drowning in one resource).
- **Phase addenda** selected from `state.current_prompt` / action-type mix: `placement`, `robber_or_seven`, `maritime`, `dev_card`, `endgame` (highest VP ≥ 7 or ≥ vps-3).
- Output contract unchanged: `{"action": <int>, "reasoning": "<short>"}`.
- No opponent private hands. No “you may look at the full Game.”

### D6 — Parser hardening (shared, SFT-safe)

`parse_action_response` stays the single parser. Additive, not breaking:

- Accept `reasoning` **or** `rationale` (today’s guided schema says `rationale`; renderer says `reasoning` — this mismatch is a known footgun).
- Keep embedded-JSON extraction; add markdown-fence strip (` ```json `).
- Coerce JSON numbers that are integral floats (`3.0` → 3); reject non-integral floats.
- Distinct errors: `json_parse_failed`, `missing_action`, `action_not_int`, `action_out_of_range`, `empty_content`, `content_not_text` (array/tool payload), `refused`.
- Do **not** accept action *names* (`"BUILD_SETTLEMENT"`) in v1 — that invites hallucinated nodes. Index only.
- Greedy `\{.*\}` can swallow two objects; prefer the **last** JSON object that contains `"action"` (models often narrate then emit JSON).

### D7 — Retry transcript

On parse/range failure, the next `complete` call is **not** a blank re-sample. Append a user turn:

> Your previous reply was invalid (`<error>`). `action` must be an integer in `[0, N)`. Reply with ONLY `{"action": <int>, "reasoning": "<short>"}`.

Keep the original system + original user. Do not accumulate unbounded history (cap at first prompt + last error, or first + last two errors). Temperature stays 0.0 on headline probes so retries are deterministic given the error text.

### D8 — HTTP client

- Stay on OpenAI-compatible `POST {base_url}/chat/completions`.
- `api_key` from `--api-key` or `CATAN_LLM_API_KEY` / `OPENAI_API_KEY`; never persist.
- Timeouts: connect 10s, read **60s** default (overridable); per-decision wall clock includes retries.
- Retry transport: 429 / 502 / 503 / 504 and timeouts, exponential backoff (1s, 2s, 4s, …) honoring `Retry-After`, max 4 transport retries **per attempt**.
- After transport retries fail: that *attempt* fails → decide-loop retry or `first_legal`.
- Structured JSON: keep ticket-16 degrade (if `response_format` 400s, retry unconstrained once).
- Empty `choices[0].message.content` is `empty_content`, not a crash.
- Some providers return `content` as a list of parts; concatenate text parts; if none, `content_not_text`.

### D9 — Auto-play vs high-leverage

Always auto-play (no model call, no counters):

- `len(playable_actions) == 1`
- every action is `ROLL`

**High-leverage mode** (opt-in, later ticket): call the model only if the set contains one of: initial placement (`BUILD_SETTLEMENT` / `BUILD_ROAD` during setup), `MOVE_ROBBER`, `PLAY_KNIGHT_CARD`, `PLAY_MONOPOLY`, `PLAY_YEAR_OF_PLENTY`, `PLAY_ROAD_BUILDING`, `BUY_DEVELOPMENT_CARD`, `BUILD_CITY`, `BUILD_SETTLEMENT` (main game), non-`END_TURN` maritime / discard when there are ≥3 options. Otherwise `first_legal` **or** a tiny heuristic (prefer `END_TURN` over a random 4:1 if both present — specify in the ticket; default `first_legal` to avoid a second policy). Reports must set `"hybrid": "high-leverage"`.

### D10 — Few-shot retrieval (later)

- Source: `expert-v1` train split / `train_main` trajectories only.
- Key: `(phase, action_type_of_teacher)` — not `game_id`.
- Inject 2–4 examples: user excerpt + assistant JSON. Truncate board text in examples if needed.
- POV-safe check on every injected string.
- Refuse to start if the retrieval corpus intersects `eval_holdout` seeds.
- Context budget: play prompt + examples must stay under a documented cap (8k tokens v1). If over, drop examples, never drop the live action list.

### D11 — Tools (later, declared oracles)

If added: `legal_actions` (already in prompt), `what_if(index)` applying a copy of `Game`, `value_function_score` using Catanatron’s VF. Reports must list tools. Depth-2 AlphaBeta-as-tool is a **teacher oracle** — allowed, but the seat is no longer “prompt-only LLM.” Name it `prompt+ab-tool`.

### D12 — Eval fixtures and seeds

| Probe | Games | VPs | Seeds | Purpose |
|---|---:|---:|---|---|
| P0 plumbing | 1 | 6 | `prompt_only_probe` or `dev_adhoc` | Finish + counters; unpublished if `dev_adhoc` |
| P1 format | 8 | 8 | `prompt_only_probe` | Post-retry legality ≥ 0.95 or **abort** |
| P2 snapshot | 40 | 10 | `prompt_only_probe` (contiguous) | Skill snapshot; Wilson will be wide |
| P3 comparison | 200 | 10 | **`ladder_sft_gate`** | Same games as Gate B; label prompt-only; **not** Gate B |
| Optional AB look | 40 | 10 | `prompt_only_ab` | Not Gate C; curiosity only |

New registry rows (this PR): `prompt_only_probe`, `prompt_only_ab`. Do **not** invent ad-hoc ranges in scripts.

Seat lists stay `ladder-4p` / `ab-4p`. Seat rotation unchanged (`game_i % n_seats`).

### D13 — Report shape

Extend the existing arena JSON (do not invent a second schema). Additional fields:

```text
workstream: "prompt-only"
candidate.kind: "prompt-only"
candidate.model / provider / base_url_host (never key)
candidate.play_prompt_version
candidate.canonical_prompt_version   # still recorded
decoding.max_tokens / temperature / max_retries
results.retry_rate
results.error_hist
results.action_type_hist
results.cost_usd_est / prompt_tokens / completion_tokens
results.hybrid                       # null | "high-leverage"
results.tools                        # []
promotion.gate_b: false
promotion.gate_c: false
```

Per-decision JSONL (sidecar, not the arena summary): one object per model call with `seed`, `turn`, `phase`, `n_actions`, `raw`, `error`, `retries`, `fallback`, `action_type`, tokens, latency.

### D14 — Cost / abort / resume

- CLI requires `--max-usd` **or** `--i-accept-unbounded-cost` (hidden, tests only).
- Also `--max-games`, `--max-tokens`, `--game-timeout-s`.
- Abort writes a partial report with `"aborted": true` and reason (`cost`, `tokens`, `timeout`, `format_floor`).
- Resume: append-only per-game JSONL; skip seeds already finished; never truncate (same spirit as ticket 03).

### D15 — CLI

Prefer one entrypoint `catan-prompt-only` (thin wrapper around `run_fixture` + `LLMPlayer`) rather than overloading `catan-gate-b`. Reuse `catan-spectate` flags (`--max-tokens`, `--play-prompt`, `--max-retries`). `catan-play-endpoint` gets the same flags for one-off games.

### D16 — Provider pin

Every published report records `model` string **and** a retrieved `system_fingerprint` / API `created` if present. Recommend pinning OpenRouter/OpenAI snapshot models, not floating aliases (`gpt-4o` vs a dated id). Document that floating aliases make P3 unreproducible.

### D17 — Security / license

- Strip `Authorization` from any debug dump.
- Docs warn: third-party APIs may log prompts; do not send holdout if the provider trains on logs (operator choice).
- Catanatron remains an external GPL-3.0 dependency; prompted play does not relicense it.
- No subprocess execution of model-written Python in this workstream.

### D18 — Testing seams (highest existing seams)

| Seam | Why it is enough |
|---|---|
| `parse_action_response` | Format / fence / last-JSON / field alias |
| `LLMPlayer.decide` via `complete_fn` | Retry transcript, counters, auto-play, fallback |
| `chat_complete` with a fake HTTP handler | 429 backoff, degrade, empty content |
| `run_fixture(..., candidate_player=llm)` | Report identity + mock ladder |
| POV asserts on play-prompt strings | Same detectors as ticket 07 |
| Seed registry parse | New range rows |

No new network in CI. No new GPU.

---

## Edge cases and failure modes

### Completions and parsing

1. **Prose then JSON** — extract last `{"action": ...}` object.
2. **Markdown fences** — strip before `json.loads`.
3. **Two JSON objects** — last one with `action` wins; first is often a scratchpad.
4. **Truncated JSON** (`max_tokens`) — `json_parse_failed`; retry asking for shorter reasoning; if persistent, raise `max_tokens` once (operator flag) rather than silently fallback.
5. **`rationale` vs `reasoning`** — accept both.
6. **`action` as string `"3"`** — `int()` succeeds; keep.
7. **`action` as `3.2`** — reject `action_not_int`.
8. **Negative index / `len(actions)`** — `action_out_of_range`; retry lists the range.
9. **Action name or node id** — reject; do not fuzzy-match in v1.
10. **Empty / null content** — `empty_content`.
11. **Content array / tool_calls** — concatenate text or `content_not_text`.
12. **Provider refusal / safety** — `refused`; fallback after retries (do not crash the game).
13. **Unicode / smart quotes** — parser should tolerate `“`/`”` around JSON if cheap; otherwise error and retry.
14. **BOM / leading whitespace** — strip.
15. **JSON with comments / trailing commas** — fail parse; retry “strict JSON”.
16. **Thinking / reasoning models** (o-series, Qwen-thinking) — JSON after a long chain; 128 tokens will fail; 512 may still fail; operator may set 1024; still require a parseable object.

### Decide loop and game integrity

17. **Singleton / ROLL auto-play** — must not increment model-call counters (EVAL_PROTOCOL §4.1).
18. **Seat rotation** — same `LLMPlayer` instance, `color` mutated, `reset_state()` clears system cache (already). Play-prompt cache must clear too.
19. **System cache vs robber** — static board in system is OK; robber belongs in the user/dynamic blob. Do not put robber-only in a cached system prompt.
20. **`reset_state` between games** — counters consumed by arena; leftover retry transcript must die.
21. **Empty `playable_actions`** — should not happen; if it does, raise (engine bug), do not call the API.
22. **Discard half (hand > 7)** — large legal sets; models pick illegal combinations; retries matter; histogram this action type.
23. **Initial placement** — highest-leverage; `first_legal` here is devastating; optional “must-retry-3× on placement” later if P2 fails on placement errors.
24. **Robber on desert / own tile / 0-card steal** — legal set already excludes some; model may still pick a legal-but-terrible steal; that is skill, not parse.
25. **Dev bought this turn** — not in legal set; model may “play knight” in reasoning while selecting END_TURN — OK if index is legal.
26. **`TURNS_LIMIT` (1000)** — unfinished; do not award a win; high avg turns is a stall flag (catan-bench 163 vs bot ~70).
27. **Exception inside `complete_fn`** — today’s loop fallbacks immediately; keep that after transport retries; increment `error_hist["transport"]`.
28. **Retry storm** — `max_retries` * transport retries * 80 calls/game can explode latency; enforce per-decision wall clock (e.g. 90s) then fallback.
29. **Temperature > 0 + retries** — non-reproducible headline; lock 0.0 for published probes.
30. **High-leverage hybrid misclassification** — calling `first_legal` on a 12-way maritime set is a policy; document the predicate in the report.

### HTTP / providers

31. **429** — backoff + `Retry-After`; count toward cost time, not toward parse failure until exhausted.
32. **401 / 403** — abort the **match** (not first_legal a whole ladder with a bad key).
33. **404 model** — abort match with a clear error.
34. **Timeout** — transport retry; then decide retry; then fallback.
35. **TLS / proxy** — urllib may fail in some envs; document; do not add a second HTTP stack in v1.
36. **HTTP/2 or streaming** — v1 is non-streaming; ignore `stream=true`.
37. **`response_format` 400** — existing degrade; set `degraded: true`.
38. **Provider changes field names** (`output_text`, `message.content` null with `reasoning`) — treat as `empty_content` and document in taxonomy.
39. **Clock skew / `created` missing** — fingerprint optional; model string required.
40. **Base URL with or without `/v1`** — today we append `/chat/completions`; document “pass `…/v1`”; if a user passes `…/v1/chat/completions`, fail with a hint (double path is a common bug).
41. **Trailing slash** — already `rstrip("/")`.
42. **Multiple seats hitting one RPM budget** — v1 is one LLM seat; if we later do LLM vs LLM, serialize or share a limiter.

### Cost, resume, ops

43. **Cost estimator wrong** — use operator `--usd-per-1m-in` / `--usd-per-1m-out` defaults per known model table; if unknown, require explicit rates or refuse to enforce `--max-usd`.
44. **Abort mid-game** — finish or forfeit that game as unfinished; do not write a fake winner.
45. **Resume after abort** — skip completed seeds only; in-progress game is unfinished and replayed.
46. **Partial JSONL write** — write tmp + replace, or append a full line then fsync (ticket 03 pattern).
47. **API key in argv** — process lists leak; prefer env vars; docs say so; still support `--api-key` for local.
48. **Reports committed with keys** — grep CI for `sk-` / `Bearer` in `outputs/` is optional; at least never write the key field.
49. **Floating model alias** — warn in the report (`"alias_unpinned": true` if model matches a denylist of floaters).

### Eval honesty

50. **Absolute WR > 50% in 4p** — forbidden claim (EVAL_PROTOCOL §4.5).
51. **Using `ladder_sft_gate` then calling it Gate B** — report schema forbids `promotion.gate_b`.
52. **Training on prompt-only logs** — not in this workstream; if someone later SFTs on them, that is a new ticket and must not include holdout.
53. **Few-shot from holdout or UUID split** — refuse.
54. **Privileged few-shot** (teacher rationale that cites hidden hands) — POV gate drops the example.
55. **Comparing to SFT on different VPs / maps** — headline prompt-only P3 uses BASE / 10 VP like Gate B.
56. **MINI silent fallback** — still fail-loud (ticket 02).
57. **Two-player “easier” ladder** — diagnostic only; never the published skill claim.
58. **Untrained 9B looks “OK” via first_legal** — negative-control report must show fallback rate; if high, the WR is not the 9B’s.

### Product / legal

59. **Provider trains on our eval seeds** — operator warning; prefer providers with no-train APIs for published P3.
60. **GPL combined distribution** — keep engine as a dependency; don’t vendor Catanatron into an MIT wheel because we added prompts.
61. **Model-written code execution** — out of scope (injection, GPL combine, non-reproducible seats).

---

## Testing Decisions

Good tests assert **external behaviour** at the seams in D18: given a completion string or HTTP fixture, what action is returned and what counters / report fields change. Do not assert private helper names.

| Area | Prior art | New cases |
|---|---|---|
| Parser | `tests/test_parser.py` | fences, last-of-two JSON, `rationale`, `3.0` vs `3.2`, empty |
| Player | `tests/test_llm_player.py` | retry then success; retry then fallback; retry counters; 401 does not apply here (`complete_fn`); per-decision timeout |
| POV | `tests/test_teacher_pov.py` | play-prompt + few-shot strings |
| Serving | `tests/test_serving.py` | 429 then 200; empty content; `/v1` double-path hint if implemented |
| Arena | `tests/test_arena.py` | `workstream` / `promotion.gate_b is false`; retry_rate present |
| Seeds | `tests/test_seed_registry.py` | new ranges parse and do not overlap |
| Parity | `tests/test_prompt_parity.py` | **unchanged** canonical bytes |

CI: mock server only; no HF 9B; no live API.

Manual (owner machine, not CI): P0 one game against a cheap model; then P1 eight games.

---

## Out of Scope

- Any weight update (SFT / GRPO / DPO / continued pretrain).
- Changing Gate B or Gate C thresholds.
- Native Anthropic Messages / Gemini `generateContent` clients (use a compatible proxy).
- HexMachina-style self-modifying `Player` code, including sandboxed `exec`.
- Domestic player-to-player trade chat.
- Multi-agent debate (planner vs critic) in v1.
- Elo across a pool of prompted models (optional later).
- Using prompt-only logs as SFT data (separate, later, never holdout).
- Claiming HexMachina’s AlphaBeta number as a target for this workstream.

---

## Delivery rungs (what to build, in order)

Each rung is abortable. Do not spend on rung *n+1* if rung *n* fails its floor.

| Rung | Ticket(s) | Demo | Abort if |
|---|---|---|---|
| **0. Contract** | 26 (this plan) | Spec + seeds + protocol note + backlog | — |
| **1. Model-is-the-player loop** | 27, 29 | Mock: bad JSON then good JSON → no fallback; live: 1 game `vps=6` | Cannot finish a game; keys leak into reports |
| **2. Play prompts** | 28 | Spectate with `--play-prompt`; POV tests green; canonical parity untouched | Play prompt leaks hands |
| **3. Arena + cost** | 30 | `catan-prompt-only --games 2` on mock writes protocol JSON + JSONL | Missing `workstream` / cost cap |
| **4. P1 format floor** | 30 + owner API | 8 games, legality ≥ 0.95 after retries | Floor miss → fix parser/prompt, do not snapshot |
| **5. P2 snapshot** | owner API | 40 × `ladder-4p` @ 10 VP | Cost cap; or fallback > 10% |
| **6. Hybrid (optional)** | 31 | Same 8-game probe, ≥3× fewer calls | Hybrid predicate hides all robber/placement calls |
| **7. Few-shot (optional)** | 32 | 8-game A/B vs no few-shot | Holdout leakage or context overflow |
| **8. Tools / HexMachina** | not ticketed | — | Out of this plan |

Rung 5 is the **last rung this plan commits to**. 6–7 are optional if P3 looks interesting. 8 is a different destination.

---

## Further Notes

- **Why not just `catan-play-endpoint` today?** It works for a demo. It cannot answer P2–P4: `max_tokens=128`, no retries, no cost cap, no `workstream` field, no play-prompt version, no decision JSONL.
- **Why a new CLI?** `catan-gate-b` is an SFT promotion tool. Overloading it is how prompt-only numbers get screenshot as Gate B.
- **Relationship to ticket 18 (failure taxonomy):** prompt-only JSONL is useful input for a *prompt* taxonomy; ticket 18 stays blocked on SFT Gate B logs. Do not merge the two artifacts.
- **Relationship to SCOPE §2 non-goal:** “Beating frontier LLMs is not a success criterion” still holds. This plan *measures* them so the 9B has a comparison, not so a Claude win rate can replace G2.
- **If 40 games are a wash:** write a short report (“prompt-only did not beat WR; fallback/turns/histogram”) and stop. That still fulfills P4 (the 9B’s baseline is “frontier prompting was weak here”).
- **If 40 games look strong:** only then spend on 200 × `ladder_sft_gate` and, if desired, tickets 31–32.

---

## Spec checklist (for implementers)

- [ ] `LLMPlayer` retries are off by default (SFT-safe).
- [ ] Prompt-only defaults: `max_retries=2`, `max_tokens=512`, temperature 0.0.
- [ ] `first_legal` is last resort only; counted as fallback.
- [ ] Canonical `PROMPT_VERSION` unchanged unless renderer text changes.
- [ ] `PLAY_PROMPT_VERSION` on every play-prompt report.
- [ ] POV gates on play prompts and few-shots.
- [ ] No `eval_holdout` in retrieval.
- [ ] Reports set `workstream=prompt-only` and `promotion.gate_b=false`.
- [ ] `--max-usd` required for live ladders.
- [ ] CI: mock only.
- [ ] Seeds only from `SEED_REGISTRY.md`.
