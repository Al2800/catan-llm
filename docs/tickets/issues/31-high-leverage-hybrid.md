# 31 — High-leverage hybrid seat

**What to build:** An opt-in mode that spends model calls only on
high-leverage decisions (setup placement, robber/knight, city/settlement, dev
cards, non-trivial trades/discards) and uses the locked `first_legal` (or a
documented tiny heuristic) elsewhere. Reports set `hybrid: high-leverage` and
still count who decided.

**Blocked by:** 27, 30

**Status:** blocked

**Phase:** parallel (prompt-only)

- [ ] Predicate documented and recorded on the report
- [ ] Placement and robber are never silently auto-played
- [ ] Call count drops vs full-decide on the same 8-game mock/live probe
- [ ] Fallback / retry accounting still honest
