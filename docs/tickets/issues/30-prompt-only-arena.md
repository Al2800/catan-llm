# 30 — Prompt-only arena CLI + cost/abort + resume

**What to build:** A `catan-prompt-only` entrypoint that seats an HTTP (or
`complete_fn`) model on `ladder-4p` / `ab-4p`, writes protocol-shaped JSON with
`workstream: prompt-only` and `promotion.gate_b/c: false`, appends per-decision
JSONL, enforces `--max-usd` (or an explicit unbounded opt-in), and resumes
finished seeds after a crash. CI covers this with the mock server only.

**Blocked by:** 27, 29

**Status:** blocked

**Phase:** parallel (prompt-only)

- [ ] Seeds only from `prompt_only_probe` / `prompt_only_ab` / `ladder_sft_gate`
      (comparison) / `dev_adhoc` (unpublished)
- [ ] Report includes retry_rate, error_hist, action_type_hist, token/cost fields
- [ ] `--max-usd` required for live ladders; abort writes `aborted: true`
- [ ] Append-only per-game shard; skip finished seeds on resume
- [ ] Mock-server CI; no live API; no 9B download
- [ ] Owner recipe: 1-game P0 then 8-game P1 format floor documented
