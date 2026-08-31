# 26 — Prompt-only contract (spec, seeds, protocol)

**What to build:** Land the prompt-only workstream as a **parallel** contract: a
normative plan, disjoint seed ranges, an eval-protocol diagnostic section, and
backlog wiring — without claiming Gate B/C or changing the SFT renderer.

**Blocked by:** None — can start immediately

**Status:** done (2026-08-31) — spec + seeds + protocol note in the same change

**Phase:** parallel (prompt-only)

- [x] [`docs/PROMPT_ONLY.md`](../../PROMPT_ONLY.md) states goals P1–P7, honest
      fulfillment, edge cases, and delivery rungs
- [x] Seed ranges `prompt_only_probe` and `prompt_only_ab` allocated in
      [`SEED_REGISTRY.md`](../../SEED_REGISTRY.md)
- [x] [`EVAL_PROTOCOL.md`](../../EVAL_PROTOCOL.md) §2.4 documents prompt-only
      diagnostics and forbids Gate B/C labels
- [x] Tickets 27–32 exist and appear on the backlog frontier / blocked list
