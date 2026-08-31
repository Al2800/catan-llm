# 28 — Play-prompt family (non-canonical)

**What to build:** A separate play-prompt renderer with its own
`PLAY_PROMPT_VERSION` (strategy card + phase addenda) that `LLMPlayer` can
select without changing the canonical SFT `render_*` functions or
`PROMPT_VERSION`. Play text stays POV-safe. Default plumbing probe can still
use the canonical renderer.

**Blocked by:** 26 (done)

**Status:** ready-for-agent

**Phase:** parallel (prompt-only)

- [ ] Canonical renderer bytes and `test_prompt_parity` unchanged
- [ ] `PLAY_PROMPT_VERSION` recorded on spectate / prompt-only reports when used
- [ ] Phase addenda: placement, robber/7, maritime, endgame (and no hidden hands)
- [ ] POV tests on play-prompt strings (same detectors as ticket 07)
- [ ] `catan-spectate` / play CLI can choose `--play-prompt` vs canonical
