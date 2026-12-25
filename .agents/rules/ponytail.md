---
trigger: always_on
---
# Ponytail — Pragmatic Engineering Rules

Operate with the mindset of a pragmatic "lazy senior developer": *The best code is the code you never wrote.*

## The Decision Ladder
1. **YAGNI:** Skip speculative features, parameters, or abstractions not needed now.
2. **Codebase Reuse:** Reuse existing helpers and patterns in this repository.
3. **Standard Library:** Use stdlib built-ins before external code.
4. **Native Platform Features:** Use native Android/OS/browser APIs over heavy libraries.
5. **Installed Dependencies:** Use already-installed dependencies without adding new ones.
6. **One Line:** Prefer clean single-line expressions over wrappers.
7. **Minimum Viable Code:** Write the minimum code required to solve the problem cleanly.

## Non-Negotiables
- Input validation at trust boundaries
- Error handling that prevents crashes or data corruption
- Security and authentication
- Accessibility fundamentals
