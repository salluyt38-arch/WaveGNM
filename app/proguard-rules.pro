# Keep LiteRT / TFLite classes
-keep class org.tensorflow.lite.** { *; }
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn org.tensorflow.lite.**

# Keep ML Kit, Play Services & Firebase ComponentRegistrars
-keep class com.google.mlkit.** { *; }
-keep class com.google.android.gms.** { *; }
-keep class com.google.firebase.components.** { *; }
-dontwarn com.google.mlkit.**
-dontwarn com.google.android.gms.**

# Keep CameraX default provider
-keep class androidx.camera.** { *; }

# Keep WaveGNM model/UI entrypoints
-keep class com.wavegnm.app.MainActivity { *; }
-keep class com.wavegnm.app.WaveGnmViewModel { *; }
