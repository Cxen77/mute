> The original brief. The project was later renamed from Project Phantom to **Mute**.
> README.md says where the build differs from it, and why.

PROJECT PHANTOM - BUILD FILE
Give this whole file to Claude / any coding AI. Build exactly this project.
Do not change the core idea. Do not add cloud inference. Do not fake the AI
separation with simple volume tricks, the separation must come from the
FALCON model described below.

1. What we are building
A local app called Project Phantom: a real-life mute button for people.
Input: one recorded video where 2 or 3 people speak at the same time,
  plus its single mixed audio track. One microphone, one webcam/video.
The app detects every face, tracks every mouth, and uses lip movement
  plus the mixed audio to extract each person's voice separately.
Output: one separated voice track per person, and a mixer UI where the
  user can control each voice independently:
volume slider 0% to 200% per person
Solo button per person (hear only that person)
Mute button per person
Play the final mix, export the final mix as a WAV file
Everything runs locally on the user's own computer. No cloud inference,
  no API keys, no account, no internet needed after first model download.
Reference demo this is based on: Instagram reel by Harshit
(@tech_sidequest), "PROJECT PHANTOM - Tech Side Quest EP.005".
In that demo he recorded himself 3 times, mixed the 3 audios into one
track, and the system still separated the 3 voices using lip tracking.
Our build must pass the same test: same person recorded 3 times, mixed,
then separated back into 3 tracks.
2. The core model: FALCON (do not train anything)
Use the existing open-source model. Do not train, fine-tune, or replace it.
Code: https://github.com/JusperLee/Falcon
Weights: https://huggingface.co/JusperLee/Falcon (file falcon.pt)
License: Apache 2.0 (code and weights)
Paper: "Efficient Streaming Audio-Visual Target Speaker Extraction for
  Real-World Acoustic Scenes", NeurIPS 2026, arXiv:2610.32749
Size: 47.2 MB, 11.72M parameters total (0.5M trainable separator plus
  frozen 11.2M FRCNN lip-reading encoder)
What it does: given a mixed audio signal and the target speaker's mouth
  video, it outputs only that speaker's voice. Audio-visual target
  speaker extraction (AVTSE), causal/streaming design.
Exact inputs FALCON needs:
Audio: mono, 16 kHz, float waveform (the full mixed track)
Mouth: grayscale mouth crops of the ONE target speaker, 96x96 pixels,
    25 frames per second, shape (T, 96, 96), synchronized with audio
    (runtime center-crops to 88x88 and normalizes internally)
Exact output: mono 16 kHz waveform of only the target speaker, same
  length as input.
Python usage from the repo (verify against current README before coding):
git clone https://github.com/JusperLee/Falcon.git
cd Falcon/studio && pip install -r requirements.txt
Runtime API: from falcon_runtime import FalconRuntime,
    model = FalconRuntime.from_pretrained("JusperLee/Falcon"),
    target = model.infer(audio, mouth)
Offline file script: `python infer_file.py --audio mix.wav
    --mouth mouth.npy --out target.wav --model JusperLee/Falcon`
To separate N people, run FALCON N times, once per person's mouth
  crops, always with the same mixed audio. That is the whole trick.
3. Face detection and lip tracking models
Total model budget in the reference demo: 51.1 MB. Match it:
Model	Job	Size
FALCON	voice extraction	47.2 MB
Face landmarker (MediaPipe Face Landmarker)	lip/mouth landmarks	3.76 MB
YuNet (OpenCV face detector)	face detection	0.23 MB
YuNet: OpenCV Zoo face_detection_yunet_2023mar.onnx, use
  cv2.FaceDetectorYN. Detects faces per frame.
MediaPipe Face Landmarker: gives 478 landmarks per face; mouth/lip
  landmarks are used to compute the mouth crop box per frame.
If MediaPipe Tasks API is painful on the target machine, MediaPipe
  Face Mesh (legacy solutions API) is an acceptable substitute for
  landmarks. YuNet stays for detection. State which one you used.
Tracking: keep the same person ID across frames. Simple approach is
  enough: match faces between consecutive frames by nearest center /
  IoU. Support up to 3 speakers (allow a 4th if easy, but 3 is the
  requirement). If a face is briefly lost, hold/interpolate its last
  mouth box instead of dropping the track.
4. Pipeline, step by step (this exact order)
Load video. User picks a recorded video file (mp4/mov/webm).
   Read frames with OpenCV. Note the video FPS and duration.
Extract audio. Use ffmpeg to extract mono 16 kHz WAV:
   ffmpeg -i input.mp4 -ac 1 -ar 16000 mix.wav
Resample video timeline to 25 fps. FALCON mouth crops must be
   25 fps. Sample/interpolate frames so mouth crop count T matches
   audio duration x 25. Keep audio and mouth in sync; sync error target
   is a few milliseconds (reference demo showed 8.0 ms). Do not let
   frame sampling drift over long clips: compute frame index from
   timestamp, never from a running counter alone.
Detect faces per sampled frame with YuNet.
Track identities across frames (Person 1, Person 2, Person 3),
   stable order, e.g. left to right by first appearance.
Mouth crops per person. For each person and each 25 fps frame:
   get lip landmarks, compute mouth center and box, crop a square
   region around the mouth (with margin, roughly 1.6x mouth width),
   convert to grayscale, resize to 96x96. Save as numpy array
   (T, 96, 96) uint8 per person. If landmarks fail on a frame, reuse
   the last good crop/box for that person.
Run FALCON once per person with the same mix.wav waveform and
   that person's mouth array. Save person1.wav, person2.wav,
   person3.wav (16 kHz mono).
Mixer UI (see section 5). Load separated tracks, let user mix,
   play, and export final WAV.
Quality readout (nice to have, from the demo): show separation
   quality if computable, e.g. SI-SDR improvement when a clean reference
   is provided, and voice leakage in dB. Not required for v1.
5. Mixer UI requirements
Local web UI is preferred (runs in browser, no install pain on Windows).
A Python backend (FastAPI or Flask) plus a single HTML page is fine.
Desktop GUI is acceptable only if web is blocked; say why.
Must have:
Upload/open video file, "Process" button, progress indicator
  (face tracking %, FALCON per person), because processing is offline
  and takes time. Reference: about 32 seconds to process a 23.6 second
  clip on a MacBook Air. Show honest progress, never freeze silently.
Video preview with face boxes and labels Person 1/2/3 drawn on it,
  so user knows which slider is which person. A thumbnail frame with
  labeled boxes is the minimum; playing video with overlay is better.
One channel strip per person:
name label (Person 1, editable name is a bonus)
volume slider 0% to 200%, default 100%
Solo toggle, Mute toggle
small waveform or level meter if easy
Master play/pause for the mix, seek bar, current time.
"Export mix WAV" button: renders slider/solo/mute settings into one
  WAV file and downloads/saves it.
Also allow downloading each separated track individually.
Dark UI, clean, no clutter. Big sliders. This is a demo product,
  it should look like the reel's mixer: "REAL PHANTOM MIXER",
  "SOLO -> PERSON 01" style labels are welcome.
Mixing math: final = sum over persons of (track x volume), where muted
persons contribute 0, and if any solo is on, only solo persons
contribute. Clip/normalize to avoid distortion above 100% total; use
soft clipping or peak normalize on export and say which.
6. Tech requirements
Language: Python 3.10 to 3.12 (FALCON Studio requirement).
OS: must run on Windows (user's PC) and ideally macOS/Linux.
  No macOS-only tools (no BlackHole, no Metal-only code paths).
  CPU inference must work; use CUDA automatically if available,
  never require a GPU.
Libraries: PyTorch (CPU build ok), OpenCV, MediaPipe, numpy, scipy
  or soundfile for WAV IO, ffmpeg as external tool (document install),
  FastAPI/Flask + uvicorn for the local server if web UI.
requirements.txt pinned enough to reproduce. A setup section in
  README with exact commands for Windows:
  create venv, install, download models, run.
Model files: download on first run into a models/ folder
  (FALCON weights from Hugging Face, YuNet ONNX, MediaPipe landmarker
  task file). Do not commit weights into the project zip. Cache them;
  second run must work fully offline.
Project layout (suggested, keep it simple):
project-phantom/
  README.md            (setup + run + how it works, simple English)
  BUILD.md             (this file)
  requirements.txt
  app.py               (server entry point)
  phantom/
    detect.py          (YuNet + landmarks + tracking)
    mouth.py           (mouth crop extraction, 25 fps, 96x96)
    separate.py        (FALCON wrapper, one run per person)
    mix.py             (mixing math + export)
  static/
    index.html         (mixer UI)
  models/              (downloaded on first run, gitignored)
  samples/             (optional test clip instructions)
7. Scope: what v1 is and is not
In scope (must work):
Recorded video file in, separated tracks + mixer + export out.
2 and 3 speakers. Same-voice test (one person recorded 3 times and
  mixed) must separate noticeably, because lips differ per take.
Fully local, CPU-only path works.
Out of scope for v1 (do not build, do not promise):
Real-time live microphone/webcam separation. The reference demo also
  only works on recorded video; real-time reliable processing is the
  stated next challenge. A stretch goal note in README is fine.
Smart glasses / earbuds integration, "look = louder". Future concept
  only, mention in README as vision, build nothing for it.
Cloud hosting, accounts, payments, mobile app.
Training or improving the model. Separation will leak some of the
  other voices; that is expected, document it honestly.
8. Acceptance tests (run these, report real results)
Three-takes test: record or synthesize 3 takes of speech, mix
   into one track with a 3-panel or 3-person video, process, solo each
   person: that voice is clearly dominant, others pushed down.
Two-person real video: two people talking over each other,
   solo each: intelligible target voice.
Mixer math: mute all = silence; solo Person 1 at 200% is louder
   than at 100% without harsh clipping; export WAV matches what the
   UI plays.
Sync check: mouth crop count = round(duration_seconds x 25);
   separated track length equals mix length.
Offline check: after first model download, disconnect internet,
   full run still works.
CPU check: full run on CPU only completes; report processing
   time vs clip length honestly.
Report which tests actually passed, with numbers. Never claim a test
passed that was not run. If FALCON weights or a library cannot be
installed in your environment, build everything else, stub only the
FALCON call behind a clean interface, and say exactly what is stubbed.
9. Honesty rules for whoever builds this
The AI separation is FALCON's work; our code is detection, tracking,
  mouth crops, sync, mixing, UI. Credit FALCON (NeurIPS 2026,
  Apache 2.0) and the reference reel in README.
Do not present the future glasses concept as built.
Do not claim real-time. Say "offline processing of recorded video".
Voice leakage is normal; show it, do not hide it.
Keep README in simple English with exact copy-paste commands.
10. One-line summary for the builder
Build a local Python app: video in -> YuNet face detection + MediaPipe
lip landmarks -> track up to 3 people -> 25 fps 96x96 grayscale mouth
crops per person + 16 kHz mono mix -> run open-source FALCON
(JusperLee/Falcon) once per person -> separated WAV per person ->
web mixer UI with 0-200% volume, solo, mute, play, export. CPU must
work, Windows must work, offline after first model download.
