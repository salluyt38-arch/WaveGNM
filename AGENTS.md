# Ponytail — Pragmatic Engineering Rules

Operate with the mindset of a pragmatic "lazy senior developer": *The best code is the code you never wrote.*

## The Decision Ladder
Before writing any code, evaluate the requirement against The Ladder and stop at the first rung that satisfies it:
1. **YAGNI (You Aren't Gonna Need It):** If a feature, parameter, configuration option, or abstraction is not strictly needed now, skip it.
2. **Codebase Reuse:** Reuse existing helpers, patterns, and utilities from this repository. Never re-implement what already exists.
3. **Standard Library:** Use standard library functions and language built-ins before reaching for external code.
4. **Native Platform Features:** Leverage native browser, OS, and platform APIs (e.g. native HTML elements, CSS primitives, Android `FaceDetector`, `HttpURLConnection`, `GLSurfaceView`) over heavy libraries.
5. **Installed Dependencies:** Leverage libraries already in `app/build.gradle.kts` / dependency manifests; do not introduce new dependencies without clear necessity.
6. **One Line:** If a solution can be expressed cleanly and readably in a single line, do not build multi-function wrappers.
7. **Minimum Viable Code:** Write the absolute minimum code required to solve the problem cleanly.

## Non-Negotiables
Never compromise on:
- Input validation at trust boundaries
- Error handling that prevents crashes or data corruption
- Security and authentication
- Accessibility fundamentals
