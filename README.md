# Mute

**A mute button for people.** Open a video where 2 or 3 people talk at once, or go live with your camera or an online meeting,
and get a volume fader, a Solo button and a Mute button for each person.

![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10%20to%203.12-3776ab)
![Tested on Windows 11](https://img.shields.io/badge/tested%20on-Windows%2011-555)
![Runs offline](https://img.shields.io/badge/runs-offline-555)

![The Mute mixer with three people. Person 2 is muted, person 1 is at 140%.](docs/mixer.png)

Mute watches each person's lips and uses them to pull that person's voice out of the single mixed audio track. Everything runs on
your own computer: no cloud, no account, no API key.

[Quick start](#quick-start) · [Usage](#usage) · [How it works](#how-it-works) · [Results](#results) · [Limits](#limits) ·
[Research log](RESEARCH.md) · [Credits](#credits)

## Features

- **One fader per person:** 0 to 200% volume, Solo and Mute, for up to 4 people.
- **Recorded videos:** play the new mix with the picture, save each voice, or export the mix as WAV.
- **Live mode:** the same faders for your camera, or for a meeting that is open in a browser tab.
- **Record and watch back:** record what live mode plays, with the mutes, and watch it right away.
- **Invite someone:** send a link, talk with that person, and they mute the people on your camera themselves.
- **Lip sync correction:** finds out by itself when picture and sound are apart, up to 320 ms.
- **Private:** after the models are downloaded once, no internet is needed.
- **CPU or NVIDIA graphics card:** chosen automatically. Live mode needs the graphics card.

## Quick start

You need Windows, [Python 3.10, 3.11 or 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/download/win).
Open PowerShell and run these lines one by one. They use Python 3.11.

```powershell
git clone https://github.com/Cxen77/mute.git C:\mute
cd C:\mute
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m mute.models
.venv\Scripts\python app.py
```

Your browser opens http://127.0.0.1:8000. Press Ctrl+C in PowerShell to stop.

`python -m mute.models` downloads the three models (51 MB) once. Keep the folder path short, like `C:\mute`, because Windows limits path length.

**With an NVIDIA graphics card**, also run this once (a large download). Recorded videos are then several times faster, and live mode works:

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

macOS and Linux should work with `python3.11 -m venv .venv` and `.venv/bin/python`, but this has not been tested.

## Usage

### Recorded video

Choose a video, press **Process**, then mix. Processed videos stay in `workspace/jobs/` until Mute starts the next time, so save what you want to keep.

![Mute while it processes a test clip](docs/processing.png)

Without the browser:

```powershell
.venv\Scripts\python -m mute.pipeline video.mp4 output_folder
```

Add `--device cpu` to this command or to `app.py` to force the CPU.

### Live

Use Chrome or Edge.

- **Go live with meeting tab:** join the meeting in a browser tab, for example Google Meet or Zoom in the browser. Press the button, pick that tab,
  and turn on "Also share tab audio".
- **Go live with camera:** for people in front of your camera. Echo removal is on, so the microphone does not pick up what your
  speakers play (Mute's result, your guest, other browser tabs). Headphones still give the cleanest sound, and sound from apps
  outside the browser may still come through.

**Record:** press Record while live, and Stop recording when you are done. The video appears below the mixer: the picture with the
boxes and exactly the sound you heard, with muted people left out. Save video stores it as a WebM file.

**Invite someone:** press Invite someone while live, and send the link. The other person opens it in Chrome or Edge, presses "Visit Site"
on ngrok's notice once, and joins with camera and microphone. You hear and see each other. They see your camera with a fader for every
person, and their faders only change what they hear. This needs [ngrok](https://ngrok.com) once: `winget install ngrok.ngrok`, then
`ngrok config add-authtoken <your token>` from your free ngrok account. The link opens only the call page, nothing else of Mute.
**End link** closes it. Without a TURN server, calls between some networks (often mobile data) cannot connect; the same Wi-Fi always works.

![Live mode with a test clip playing as the camera. Person 3 is muted.](docs/live.png)

You hear and see everything about 1 second late. For the first 10 to 15 seconds Mute is still matching lips and sound, and voices may sound wrong.
**Stop and open in mixer** separates the first 5 minutes again in better quality. Ask people before you record them.

### Tips for a good result

- Every speaker faces the camera with the mouth clearly visible, in good light, for the whole clip.
- No hands or microphones in front of the lips.
- To try it alone, record yourself 3 times saying different things, place the videos side by side in a video editor, and mix the sound into one track.

## How it works

1. **Prepare:** ffmpeg makes 16 kHz mono sound and a 25 fps picture on the same clock.
2. **Find lips:** YuNet finds the faces, MediaPipe finds the lips, and a tracker keeps Person 1, 2, 3 apart. Each mouth becomes a 96x96 grayscale film.
3. **Check lip sync:** if the picture is clearly early or late, it is moved.
4. **Separate:** the FALCON model runs once per person, with the same mixed sound and that person's mouth.
5. **Second pass:** FALCON runs again for each person, with half of the other people's voices from step 4 taken out of the mix. Less to separate, cleaner result.
6. **Share the rest:** half of the sound that is still missing goes back to the voices, to whoever is strongest at that moment and pitch.
7. **Mix:** `sum of voice x volume`, with a soft limit so that loud mixes do not distort. Export uses the same formula as playback.

Live mode does this every 0.4 seconds on the last 2 seconds of sound.

Steps 3, 5 and 6 work around the FALCON model, which is not trained or changed. The papers behind them and every experiment, including
those that failed, are in the [research log](RESEARCH.md).

## Results

Improvement is SI-SDR improvement: how much closer a voice is to the clean recording than the mix was. Higher is better.
Four 15 s clips with speakers that were not used to choose any separation setting:

| Clip | One FALCON pass | Mute now |
|---|---|---|
| Two different people | 8.0 dB | **9.2 dB** |
| Two men | 4.8 dB | **6.2 dB** |
| Three different people | 7.5 dB | **9.9 dB** |
| One person 3 times, starting 1 s apart | 5.5 dB | **9.3 dB** |

| Speed for a 15 s clip | 2 people | 3 people |
|---|---|---|
| RTX 4060 Laptop | 12 to 19 s | 17 to 30 s |
| CPU only (Intel i7-13620H) | 32 s | 55 to 90 s |

Live mode, streamed at real speed on the RTX 4060: 10.5 dB with two people and 9.6 dB with one man three times, 0.75 to 0.84 s behind, nothing dropped.

These are small tests with studio recordings from the GRID corpus. **Not tested yet:** a real camera, a real Google Meet or Zoom call, a real recording of
two people in one room, and live sessions longer than about 75 seconds. All tests are described in the [research log](RESEARCH.md#app-tests).

### Run the tests

```powershell
.venv\Scripts\python -m unittest discover tests
.venv\Scripts\python tests\make_test_clips.py
.venv\Scripts\python -m mute.pipeline samples\two_people.mp4 workspace\two_people
.venv\Scripts\python tests\evaluate.py samples\two_people workspace\two_people
```

## Limits

- Some of the other voices always leaks through. That is normal for this kind of model.
- It fails when mouths move almost in lockstep, for example one person recorded three times with the same rhythm.
- A mouth that is hidden, turned away or very small is separated badly.
- Tracking follows positions. If people swap places, or the video cuts to another shot, voices can get mixed up.
- Background noise and music are not a separate track.
- Live, people with their camera off or outside the picture cannot be heard.
- Mute corrects the lip sync for the voices only. The picture in the mixer of a recorded video stays as it was filmed.

## Project layout

| Path | Content |
|---|---|
| `app.py`, `static/` | Local web server, the mixer page and the guest call page (`call.html`) |
| `mute/` | Tracking, mouth crops, separation, lip sync, live mode, mixing |
| `tests/` | Unit tests, test clip builder, scoring, live test |
| `research/`, `RESEARCH.md` | Experiments, their raw results, and the log |
| `third_party/falcon/` | Unmodified FALCON inference code |
| `BUILD.md` | The original brief |

## Credits

- **The voice separation is the work of FALCON**: "Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World
  Acoustic Scenes", NeurIPS 2026, [paper](https://arxiv.org/abs/2610.32749), [code](https://github.com/JusperLee/Falcon),
  [weights](https://huggingface.co/JusperLee/Falcon), Apache 2.0.
- The idea comes from the Instagram reel "PROJECT PHANTOM - Tech Side Quest EP.005" by Harshit (@tech_sidequest).
- Face detection: YuNet from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo). Lip landmarks: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
- Test recordings, also in the screenshots: [GRID corpus](https://zenodo.org/records/3625687) by Cooke, Barker, Cunningham and Shao, CC BY 4.0.

This project adds the tracking, mouth crops, lip sync, second pass, mixing and interface around FALCON. One day this could run in glasses or
earbuds: look at someone, and they get louder. None of that is built here.
