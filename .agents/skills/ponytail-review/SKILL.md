---
name: ponytail-review
description: Review WaveGNM code changes using Ponytail's Decision Ladder and Non-Negotiables to catch bloat, dead code, resource leaks, and trust-boundary bugs.
---

# Ponytail Code Review

1. Read modified files and trace call paths end-to-end.
2. Check every change against Ponytail's **Decision Ladder** (YAGNI, Codebase Reuse, Stdlib, Native Platform, Installed Deps, One Line, Minimum Viable Code).
3. Verify **Non-Negotiables**: input validation at trust boundaries, crash/OOM-free error handling, security, and accessibility.
4. Report concrete findings with file/line references and apply minimal fixes.
