# Mute

A mute button for people. Open a video where 2 or 3 people talk at the same time, or go live with your camera or an
online meeting, and get a volume fader, a Solo button and a Mute button for each person.

Mute watches each person's lips and uses them to pull that person's voice out of the single mixed
audio track. Everything runs on your own computer: no cloud, no account, no API key.

## Setup (Windows)

You need [Python 3.10, 3.11 or 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/download/win).
The commands below use Python 3.11. Open PowerShell and run them one by one.

Keep the folder path short, like `C:\mute`. Windows limits path length and PyTorch has very long file names.

```powershell
git clone https://github.com/Cxen77/mute.git C:\mute
cd C:\mute
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m mute.models
```

The last command downloads the three models (51 MB) into `models/`. After that, no internet is needed.

ffmpeg: if it is installed, Mute uses it. If not, Mute uses the copy that comes with `requirements.txt`.

**For an NVIDIA graphics card** (a large download). Live mode needs this. Recorded videos are about 5 times faster with it:

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

Mute then uses the graphics card by itself. Without one, recorded videos still work on the CPU.

macOS and Linux should work with `python3.11 -m venv .venv` and `.venv/bin/python`, but this has not been tested.

## Run

```powershell
cd C:\mute
.venv\Scripts\python app.py
```

Your browser opens http://127.0.0.1:8000. Choose a video, press **Process**, then mix. Press Ctrl+C in PowerShell to stop.

- Force the CPU: `.venv\Scripts\python app.py --device cpu`
- Without the browser: `.venv\Scripts\python -m mute.pipeline video.mp4 output_folder`

Processed videos are kept in `workspace/jobs/` and deleted the next time Mute starts. Save what you want to keep.

### Go live

Use Chrome or Edge.

- **Go live with meeting tab:** join the meeting in a browser tab, for example Google Meet or Zoom in the browser. Press the button,
  pick that tab, and turn on "Also share tab audio". Chrome is asked to silence the original tab, so you hear only the version from Mute.
- **Go live with camera:** for people in front of your camera. Use headphones, otherwise the microphone hears the result again.

You hear and see everything about 0.8 seconds late. For the first 10 seconds or so, Mute is still working out how far lips and sound are
apart, and voices may sound wrong. The status line says when they are matched. **Stop and open in mixer** opens the first 5 minutes
of the session as a normal recording, separated again in better quality. Ask people before you record them.

### Tips for a good result

- Every speaker faces the camera with the mouth clearly visible, for the whole clip.
- Good light, no hands or microphones in front of the lips.
- To try it alone: record yourself 3 times saying different things, place the 3 videos side by side in a video
  editor, mix the sound into one track, and export.

## How it works

1. ffmpeg extracts the sound as mono 16 kHz and makes a 25 fps copy of the video on the same clock.
2. YuNet finds the faces in every frame. MediaPipe Face Landmarker (Tasks API) finds the lips.
3. Faces are joined into Person 1, 2, 3 from left to right. Up to 4 people are supported.
4. For each person, a 96x96 grayscale picture of the mouth is cut out for every frame.
5. FALCON runs once per person, with the same mixed sound and that person's mouth.
6. The mixer adds the tracks: `sum of track x volume`. Muted people count as 0. If anyone is on Solo, only Solo people are heard.

Loud mixes go through a **soft clip**: sound below 80% of full scale is not changed, and anything above it is bent
smoothly so it never passes 100%. Playback and export use the same formula. Exported mixes are 16 kHz mono WAV, because that is what FALCON produces.

**Live mode** does the same on a moving window. The browser sends 25 pictures and the sound each second. Every 0.4 seconds FALCON
looks at the last 2 seconds and returns the newest part. In our test, separation broke down when lips and sound were 80 ms apart, and
cameras and meetings are often further off. So Mute keeps testing different offsets in the background. With the right offset, the separated
voices add up to the original sound again, and that is how it finds it (up to 320 ms either way).

## Test results

Measured on 23 December 2026, Windows 11, Intel i7-13620H, RTX 4060 Laptop, Python 3.11.

The clips were built from the [GRID corpus](https://zenodo.org/records/3625687): real recordings of real people, placed side by
side, with their voices mixed into one track. Because the clean voices are known, the result can be measured.

- **Improvement** is SI-SDR improvement: how much closer the track is to the clean voice than the mix was. Higher is better.
- **Other voices** is how loud the other people still are compared with the wanted person. Lower is better. This is the leakage.

| Clip (15 s each) | Improvement per person | Other voices per person |
|---|---|---|
| Two different people | 11.0, 9.2 dB | -22, -20 dB |
| Same woman 3 times, takes start 1 s apart | 12.4, 4.6, 9.0 dB | -20, -7, -14 dB |
| Same man 3 times, takes start 1 s apart | 8.3, 2.9, 7.5 dB | -16, -20, -23 dB |
| Same woman 3 times, in lockstep | 4.1, 3.7, 2.5 dB | -9, -7, -4 dB |
| Same man 3 times, in lockstep | 1.2, 0.3, **-4.9** dB | -5, -5, **+2** dB |

**The last row is a failure.** All GRID sentences have the same six-word pattern and the same timing. When 3 takes start at the
same moment, the three mouths open and close almost together, and lip movement can no longer tell the voices apart.
Takes with different words and rhythm work much better.

| Acceptance test | Result |
|---|---|
| Three takes of one person | Passed when the takes are not in lockstep. Failed for the man in lockstep. |
| Two people | Passed on a clip built from two real recordings. **Not tested** on one real recording of two people in a room. |
| Mixer | Passed. Mute all is pure silence. 200% is 6 dB louder than 100%. The exported WAV matches the browser's own mix within one 16-bit step, in 6 settings. |
| Sync | Passed. Number of mouth frames = duration x 25. Tracks are as long as the mix. Picture error is 0 ms at 25 and 30 fps and at most 20 ms at 29.97 fps, with no drift over 40 s. |
| Offline | Passed with all of Python's network access blocked. The computer itself was not disconnected. |
| CPU only | Passed. 51 s through the app for a 15 s clip with 3 people. 28 to 35 s from the command line. |
| Graphics card | Passed. 10 s for the same clip, with the same quality. |

### Live mode

The same clips were streamed to Mute at real speed on the RTX 4060. The picture was shifted on purpose, to test the lip sync.

| Stream | Improvement | Delay from server | Pieces dropped |
|---|---|---|---|
| Two people, picture 120 ms late | 4.8 to 5.2 dB (recorded: 10.1 dB) | 0.7 s | 0 |
| Same man 3 times, picture 80 ms early | 7.7 dB (recorded: 6.2 dB) | 0.75 s | 0 |

In the browser the full delay was 0.8 s with 3 people. The right offset was found after about 11 seconds.

**Not tested:** a real camera, a real Google Meet or Zoom call, or sessions longer than about 30 seconds. In the browser test, a clip took the place of the camera.

Repeat the tests:

```powershell
.venv\Scripts\python -m unittest discover tests
.venv\Scripts\python tests\make_test_clips.py
.venv\Scripts\python -m mute.pipeline samples\two_people.mp4 workspace\two_people
.venv\Scripts\python tests\evaluate.py samples\two_people workspace\two_people
.venv\Scripts\python tests\live_check.py samples\two_people --late 3
```

The last one needs Mute running in a second PowerShell window.

```powershell
.venv\Scripts\python app.py --no-browser
```

## Limits

- Some of the other voices always leaks through. That is normal for this kind of model.
- A person whose mouth is hidden, turned away or very small is separated badly.
- Tracking follows positions, not identities. If two people swap places, or the video cuts to another shot, tracks can get mixed up.
- Background noise and music are not a separate track.
- In a recorded video, lips and sound must match within about 40 ms. Only live mode corrects this by itself.
- Live mode: people with their camera off, or outside the picture, cannot be heard. It separates two people less well than recorded mode.
- Live mode needs an NVIDIA graphics card.

## Differences from the brief

[BUILD.md](BUILD.md) is the original brief. What changed:

- **Mouth crop:** 2.13 x mouth width instead of about 1.6 x. FALCON's own tracker uses this framing, and it scored better: 10.6 against 9.8 dB with two people.
- **Window length:** FALCON's `infer()` only accepts 2 seconds. Mute runs the same model on 10 second windows that overlap by 2 seconds.
  With two people, 2 second windows gave 7.5 dB, and a single 10 second pass gave 10.6 dB.
- **Live mode:** out of scope in the brief, added later.
- **Name:** Project Phantom became Mute.

## Vision

One day this could run in glasses or earbuds: look at someone, and they get louder. None of that is built here.

## Credits

- **The voice separation is the work of FALCON**: "Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World
  Acoustic Scenes", NeurIPS 2026, [arXiv:2610.32749](https://arxiv.org/abs/2610.32749), [code](https://github.com/JusperLee/Falcon),
  [weights](https://huggingface.co/JusperLee/Falcon), Apache 2.0. An unmodified copy of its inference code is in `third_party/falcon/`.
- The idea comes from the Instagram reel "PROJECT PHANTOM - Tech Side Quest EP.005" by Harshit (@tech_sidequest).
- Face detection: YuNet from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo). Lip landmarks: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
- Test recordings: GRID corpus by Cooke, Barker, Cunningham and Shao, CC BY 4.0. They are downloaded by the test script and are not part of this repository.

This project adds the detection, tracking, mouth crops, sync, mixing and interface around FALCON.
