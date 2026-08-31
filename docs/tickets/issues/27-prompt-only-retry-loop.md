# 27 — Retry-on-illegal decide loop

**What to build:** When a completion is unparseable or the action index is out
of range, `LLMPlayer` retries with the parser error (default two extra attempts
on the prompt-only profile) and only then uses `first_legal`. Eval counters
split retries from fallbacks so a game that “finished” cannot hide who played.
SFT / Gate B callers keep today’s one-shot behaviour (`max_retries=0`).

**Blocked by:** 26 (done)

**Status:** ready-for-agent

**Phase:** parallel (prompt-only)

- [ ] Prompt-only defaults: `max_retries=2`, `max_tokens=512`; SFT path unchanged
- [ ] Parser accepts `reasoning` or `rationale`, markdown fences, last JSON
      object with `action`, integral floats; rejects names and non-integral floats
- [ ] Distinct error codes; retry user-turn includes the error and legal range
- [ ] Counters: `retry_count` / `error_hist` in addition to parse / legal / fallback
- [ ] Tests at `parse_action_response` and `LLMPlayer.decide` (`complete_fn` only)
- [ ] Last-resort fallback remains `first_legal`
