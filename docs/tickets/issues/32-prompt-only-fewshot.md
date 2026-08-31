# 32 — Few-shot retrieval from expert-v1

**What to build:** Optional 2–4 POV-safe few-shot examples (same phase /
action class) injected into the play prompt from the **train** expert corpus
only. Refuse to start if retrieval would touch `eval_holdout`. Drop examples
before dropping the live action list when the context cap is exceeded.

**Blocked by:** 28, 30

**Status:** blocked

**Phase:** parallel (prompt-only)

- [ ] Corpus is train-split / `train_main` only; holdout intersection aborts
- [ ] Every injected string passes the existing POV leak detectors
- [ ] Context cap documented; action list never truncated to keep examples
- [ ] 8-game A/B vs no few-shot is possible from the same CLI
