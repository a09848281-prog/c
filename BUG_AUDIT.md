# NightDelay Cam — Static Bug Audit

Audit scope: Android source, Camera2 lifecycle, delay buffer, temporal denoising, TFLite inference, MediaCodec/MediaMuxer path, permissions and CI workflow.

This is a source-level review plus the GitHub Actions build/test result. It is not a substitute for running the app on a Galaxy A22 5G. Items marked "fixed" were corrected in code and compile-tested; device-specific behavior remains unverified.

## 20 findings

| # | Finding | Severity | Status |
|---:|---|---|---|
| 1 | Android SDK workflow attempted to install the removed `tools` package and stopped before Gradle. | Build blocker | Fixed: workflow now provisions platform tools and downloads the model explicitly. |
| 2 | MainActivity had a missing explicit type on a lateinit button field, blocking Kotlin compilation. | Build blocker | Fixed. |
| 3 | ScrollView used an invalid fill-viewport property setter. | Build blocker | Fixed with `setFillViewport(true)`. |
| 4 | Bitmap filtering used a non-existent Paint constant. | Build blocker | Fixed with `FILTER_BITMAP_FLAG`. |
| 5 | The first temporal stack implementation returned 320×180 output, discarding most camera detail. | Image quality | Fixed: registration remains low resolution, while fusion now uses source-resolution pixels. |
| 6 | If a JPEG failed to decode, stack alignment indices could point at the wrong source frame. | Image correctness | Fixed by retaining the original source indices. |
| 7 | The memory-accounting path originally did not fully account for enhanced-frame bytes. | Memory stability | Fixed: original and enhanced byte counts are included in pruning. |
| 8 | Duplicate or out-of-order capture timestamps could make delayed playback order unstable. | Playback correctness | Fixed: the buffer rejects non-increasing timestamps. |
| 9 | AI resizing could soften high-frequency texture in the output. | Image quality | Improved: source detail is reintroduced after the neural enhancement pass. |
| 10 | Non-16:9 camera outputs could be distorted when fitted to the model tensor. | Image correctness | Fixed: input is letterboxed while preserving aspect ratio. |
| 11 | Preview could alternate between unprocessed and processed frames while AI inference was late. | Playback quality | Fixed: enhanced preview holds the last processed frame until another processed frame is ready. |
| 12 | AI frame-throttle state was read and written across camera and inference threads without visibility guarantees. | Thread safety | Fixed with a volatile throttle setting. |
| 13 | If the AI handler rejected a posted task, its busy flag could remain set. | AI availability | Fixed: rejected posts clear the busy flag. |
| 14 | An exception during JPEG encoding could leave the enhanced bitmap unrecycled. | Memory stability | Fixed with unconditional bitmap cleanup. |
| 15 | Camera sensor capture time was not consistently used for delayed frames, so callback/encoding latency could affect the apparent delay. | Delay accuracy | Fixed: use the sensor's realtime timestamp when the camera advertises it, with an elapsed-realtime fallback. |
| 16 | Camera disconnect/configuration failure paths could leave a session, reader or device open. | Camera reliability | Fixed by routing error paths through common capture cleanup. |
| 17 | Timeline seeking could advance to a fixed 5-second point even when the configured delay was 30 seconds. | Delay correctness | Fixed: seek, skip and live range now use the selected delay. |
| 18 | The playback ticker could continue scheduling work while the activity was paused. | Battery/performance | Fixed: ticker stops off-screen and restarts on resume. |
| 19 | Returning after a long pause could slowly catch up from a stale playhead rather than resume at the configured live delay. | Playback correctness | Fixed: active playback resets to the current delayed position on resume. |
| 20 | Recorder stop/failure paths needed stronger queue bounds, end-of-stream handling and cleanup to prevent truncated MP4s, empty outputs or worker leaks. | Recording integrity | Improved: bounded video/audio queues, codec EOS retries, empty-file rejection and worker cleanup were added. |

## Five highest-severity findings

1. **Recorder memory growth / process OOM** — frame and PCM queues must not grow without bound when the encoder is slower than capture. Both queues are now capped; overflow drops frames/chunks rather than copying indefinitely.
2. **MP4 truncation or corrupt finalization** — stopping an encoder before it receives and emits EOS can leave an invalid file. The recorder now retries EOS input acquisition, drains to EOS and deletes failed/empty outputs.
3. **Audio/video timestamp mismatch** — live microphone samples must share the camera capture time axis used by delayed video. Audio PTS now includes its start offset; pre-roll capacity was increased for the full 30-second delay.
4. **Camera resource leak on device/session failure** — an open device/reader/session can block future camera starts. Disconnect and failed-session paths now call shared cleanup.
5. **Loss of useful night-image detail** — a low-resolution stack or model resize could make the image brighter but visibly softer. Fusion is now full-resolution and the neural output receives a detail-restoration blend.

## Remaining validation / limitations

- **No Galaxy A22 5G device run was available in CI.** Camera stream combinations, torch, manual ISO/shutter, thermal throttling and sustained frame rate require an actual phone test.
- The Camera2 callback still copies YUV planes into an NV21 frame, but JPEG compression now runs on a separate bounded worker queue. That reduces callback blocking; the copy itself can still cost CPU on the target phone. A hardware H.264 camera-surface ring buffer is the next performance improvement.
- The H.264 encoder's flexible YUV input and AAC microphone path vary by device. The build does not prove that the specific A22 hardware codec accepts every selected mode or that long recordings remain synchronized.
- The 100 MB frame-buffer cap can shorten retained history on high-detail scenes. A full 30 seconds is not guaranteed at every selected FPS/resolution/scene.
- The capture output orientation depends on sensor/display orientation and must be checked on-device. No front-camera or background-camera service is included.
- Zero-DCE is a low-light enhancement model, not a sensor. It can brighten and locally improve visibility but cannot recover photons or true scene detail that the camera did not capture. CPU inference is throttled to reduce sustained load.
