# NightDelay Cam v1.0.0 — code audit

Date: 2026-12-20  
Scope: Kotlin sources, Camera2 lifecycle, delay-buffer accounting, AI image pipeline, MediaCodec/MediaMuxer recording, CI workflow, and JVM unit tests.  
Target device: Galaxy A22 5G. No physical-device run was available during this audit; hardware-specific items are marked as risks requiring device validation.

## Findings (20)

| # | Severity | Finding | Status |
|---:|---|---|---|
| 1 | High | CI requested the removed Android SDK `tools` package, so the workflow stopped before compilation. | Fixed: use supported setup action and platform-tools package. |
| 2 | High | ScrollView used a property name not exposed by the Android Kotlin API. | Fixed: call `setFillViewport(true)`. |
| 3 | High | Bitmap paint used the wrong filtering flag constant. | Fixed: use `FILTER_BITMAP_FLAG`. |
| 4 | High | Frame selection used `Sequence.takeLast`, which is not available for Kotlin sequences. | Fixed: collect as a list before taking the tail. |
| 5 | Medium | Java deque peek operations were dereferenced without null handling; compiler warnings identified the paths. | Fixed: guard nullable deque results. |
| 6 | High | Timestamp was taken after JPEG conversion rather than at camera frame arrival, skewing the configured delay under load. | Fixed: use Camera2 real-time sensor timestamps when available and elapsed-realtime fallback otherwise. |
| 7 | Critical | Temporal stacking reduced every enhanced frame to 320×180, discarding original fine detail before AI and recording. | Fixed: use thumbnails only for alignment; fuse at source-camera resolution. |
| 8 | Medium | A failed JPEG decode could make thumbnail indices refer to the wrong original frame. | Fixed: retain source-index mapping for decoded thumbnails. |
| 9 | High | AI input always squeezed frames into 512×288, distorting non-16:9 camera outputs. | Fixed: aspect-preserving fit and letterbox for the square model tensor. |
| 10 | High | Upscaling the 512×288 neural output alone softened texture in the final image. | Mitigated: re-inject high-frequency detail from the full-resolution source after inference. |
| 11 | High | Bitmap scaling can return the original Bitmap; unconditional recycle could invalidate an image still owned by the caller. | Fixed: recycle only distinct Bitmap instances. |
| 12 | Medium | Original and enhanced frames need separate retention and accounting so AI output cannot overwrite the source. | Fixed: store both and include both byte arrays in the buffer limit. |
| 13 | Medium | Preview alternated between raw and enhanced frames while AI inference was throttled, causing visible brightness flicker. | Fixed: hold the last valid enhanced frame until another enhanced frame is ready. |
| 14 | High | Enhanced/Both recording could silently fall back to raw frames when AI output was not ready. | Fixed: only enqueue frames with completed enhancement for those recording modes. |
| 15 | Critical | Slow video encoding could allow queued frame copies to grow without bound and exhaust memory. | Fixed: cap pending video frames at three and drop excess frames. |
| 16 | Critical | Audio capture could enqueue PCM chunks faster than the encoder drained them, growing memory use. | Fixed: bounded five-chunk PCM queue with explicit drop handling. |
| 17 | High | AAC timestamps initially started at zero rather than the actual microphone start relative to recorder creation. | Fixed: add the measured audio-start offset to AAC presentation timestamps. |
| 18 | High | Dropped PCM chunks could compress the audio timeline and cause later samples to drift out of sync. | Fixed: assign sample-based timestamps before queueing, preserving gaps when chunks are dropped. |
| 19 | Critical | Pending audio samples were capped too low for a 30-second delayed-preview pre-roll, which could discard the beginning of the audio track. | Fixed: enlarge the pending muxer queue to retain the full maximum-delay pre-roll. |
| 20 | Critical | Encoder EOS was attempted only once; if no input buffer was immediately available, the MP4 could be finalized before the encoder drained. | Fixed: retry EOS queueing, drain until EOS, and reject incomplete output. |

## Additional safeguards

- Camera resources are closed on disconnect, error, and session-configuration failure.
- Camera callbacks use bounded ImageReader acquisition and always close acquired Image instances.
- Delay frames are rejected if timestamps are duplicate or out of order.
- The delay buffer has byte, age, and frame-count limits.
- Timeline playback clamps its cursor when old frames are evicted.
- Manual exposure controls are disabled when Camera2 reports no manual sensor capability.
- Recorder output is deleted if finalization fails or no delayed frame was recorded.
- Audio permission is requested only when microphone recording is selected.
- Camera and microphone stop when the activity leaves the foreground; no hidden background capture is used.

## Remaining limitations / device checks

1. Global translation alignment handles camera shift but not all parallax, rotation, or independently moving objects. Some ghosting can remain in complex scenes.
2. AI inference cadence is adaptive (typically every 4–12 camera frames). Enhanced preview/recording therefore has a lower, variable frame rate on slow devices; Original mode retains the camera frame cadence.
3. The delay buffer is capped at about 100 MB. High-noise or high-motion scenes may not retain the full 30 seconds; the UI reports the actual buffer duration.
4. The H.264 encoder is configured for 1280×720. Device codec capabilities and sustained thermal performance must be tested on the actual Galaxy A22 5G.
5. Manual ISO, shutter duration, FPS, and torch behavior depend on the device's Camera2 capability report.
6. CI verifies compilation, unit tests, model checksum and APK packaging. It does not validate camera quality, microphone sync, thermal throttling, or MP4 playback on the target phone.
