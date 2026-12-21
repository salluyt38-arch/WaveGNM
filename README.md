# WaveGNM

On-device 3D Generative Anthropometric Head (**google/GNM v4**) Android app built with **Kotlin, Jetpack Compose, OpenGL ES 2.0, CameraX, Google ML Kit Face Detection, and LiteRT (TFLite)**.

## Features
- **Live 3D:** Front/back camera face tracking with ML Kit + optional 729-point `google/glr-v4` (`edge_xxs`, ~33 MB) TFLite landmarks, driving real-time 17,821-vertex GNM Head pose (yaw/pitch/roll), eye blinks, brow raise, smile, and jaw open.
- **Photo / Video Reconstructor:** Downsampled photo & multi-frame video reconstruction (shared identity + peak expression) with landmark overlay preview, Identity/Expression sliders, and `.obj` 3D mesh export.
- **Wave Talk:** Real-time microphone audio with adaptive noise-floor gating & speech-band articulation driving jaw, lips, tongue, and head nod.

## Play Store Compliance
- 100% on-device inference (no user data leaves the device).
- Lightweight base AAB (~8 MB) with on-demand `edge_xxs` TFLite download & `TFL3`/SHA-256 verification.
- See [PRIVACY_POLICY.md](PRIVACY_POLICY.md) and [PLAY_STORE_CHECKLIST.md](PLAY_STORE_CHECKLIST.md).
