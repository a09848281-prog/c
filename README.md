# NightDelay Cam

Android local-camera prototype for the Galaxy A22 5G project.

## Current build: v0.1.0

Implemented in this first runnable milestone:

- Camera2 back-camera capture.
- Delayed-only preview with a selectable 5–30 second delay.
- Target frame-rate selection (15, 20, 24 or 30 FPS); the camera may negotiate a different supported AE range.
- Manual LED/torch toggle when the camera reports flash support.
- Local JPEG frame ring buffer with age, byte and frame-count limits.
- No Internet permission and no cloud upload.

## Not implemented yet

These are intentionally not presented as working features in v0.1.0:

- AI denoise, detail enhancement and the 0–100 AI strength control.
- Multi-frame stacking, motion compensation and advanced night enhancement.
- Manual ISO / shutter controls and adaptive exposure tuning.
- Original / Enhanced / Both MP4 recording, audio recording and MediaStore export.
- Timeline seeking, pause, rewind and fast-forward.

The current camera pipeline converts Camera2 YUV frames to JPEG and stores them in a bounded in-memory queue. This is a prototype path, not the final low-latency H.264 pipeline. JPEG conversion can reduce sustained frame rate and the byte cap can shorten the effective retained duration on complex scenes.

## Build

The GitHub Actions workflow runs unit tests and builds the debug APK on every push to main, and can also be started manually.

The workflow uses Java 17, Android SDK 35, Gradle 8.9 and Android Gradle Plugin 8.7.3.

Build command on an Android SDK machine with Gradle 8.9:

~~~bash
gradle --no-daemon clean testDebugUnitTest assembleDebug
~~~

APK output:

~~~text
app/build/outputs/apk/debug/app-debug.apk
~~~

GitHub Actions uploads the APK as the artifact NightDelayCam-debug-apk.

## Device validation required

Compilation does not prove camera compatibility or sustained performance on a Galaxy A22 5G. Validate camera stream sizes, AE FPS ranges, torch behavior, thermal throttling, actual delay accuracy and memory use on the target device before treating this as a release build.
