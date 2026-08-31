# 29 — Provider-aware play client

**What to build:** The OpenAI-compatible client used by prompt-only play
survives real provider behaviour: 429/`Retry-After`, 5xx, timeouts, empty
content, structured-output degrade, and a hard abort on 401/403/404. Token
usage is captured when the API returns it. API keys never appear in reports or
replays.

**Blocked by:** 26 (done)

**Status:** ready-for-agent

**Phase:** parallel (prompt-only)

- [ ] Transport retries with backoff; 401/403/404 abort the match (not silent fallback)
- [ ] Empty / non-text content mapped to parser errors, not crashes
- [ ] Hint if `base_url` already includes `/chat/completions`
- [ ] Keys from env preferred; never written to JSON artifacts
- [ ] Unit tests with a fake HTTP handler (no live network in CI)
