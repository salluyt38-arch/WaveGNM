# Play Store Release Checklist for WaveGNM

1. **App Bundle (AAB) & Target SDK:**
   - `targetSdk = 35`, `compileSdk = 36`, `minSdk = 26`.
   - 64-bit ABIs enabled (`arm64-v8a`, `x86_64`).
   - Build signed release AAB via `./gradlew bundleRelease`.
2. **App Size Compliance:**
   - Base APK/AAB stays lightweight (~10-15 MB) because the 33 MB `google/glr-v4` (`edge_xxs`) TFLite model is downloaded on-demand into `filesDir/models/` instead of exceeding Play Store's 200 MB base AAB limit.
3. **Data Safety & Permissions:**
   - Host `PRIVACY_POLICY.md` on a public URL (e.g., GitHub Pages) and link it in Play Console.
   - In Play Console **Data Safety**, declare that **no user data is collected or shared** (all camera/mic/media inference runs locally on-device).
4. **License Compliance:**
   - `google/GNM` and `google/glr-v4` are licensed under **Apache 2.0**, which is fully compatible with commercial and free Play Store distribution.
