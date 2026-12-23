"""Fast checks that need no model files. Run: python -m unittest discover tests"""
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mute import media, mix, mouth, separate  # noqa: E402
from mute.detect import Face, Tracker  # noqa: E402
from mute.live import People  # noqa: E402
from mute.sync import SyncFinder  # noqa: E402


def face(x, y=100, w=60, landmarks=True):
    return Face(np.array([x, y, w, w * 1.3]), np.array([x + w / 2, y + w]), w * 0.4, float(w), landmarks)


class Mixing(unittest.TestCase):
    def setUp(self):
        t = np.arange(16000) / 16000
        self.tracks = [(0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32) for f in (200, 330, 470)]

    def test_mute_all_is_silence(self):
        self.assertEqual(np.abs(mix.render(self.tracks, [mix.Strip(mute=True)] * 3)).max(), 0)

    def test_solo_and_mute_rules(self):
        S = mix.Strip
        self.assertEqual(mix.gains([S(solo=True), S(), S(1.5)]), [1, 0, 0])
        self.assertEqual(mix.gains([S(solo=True), S(solo=True), S()]), [1, 1, 0])
        self.assertEqual(mix.gains([S(solo=True, mute=True), S(), S()]), [0, 0, 0])
        self.assertEqual(mix.gains([S(0.5), S(2), S(9)]), [0.5, 2, 2])

    def test_200_percent_is_louder_without_harsh_clipping(self):
        solo = [mix.Strip(1, solo=True), mix.Strip(), mix.Strip()]
        loud = [mix.Strip(2, solo=True), mix.Strip(), mix.Strip()]
        a, b = mix.render(self.tracks, solo), mix.render(self.tracks, loud)
        self.assertAlmostEqual(20 * np.log10(np.std(b) / np.std(a)), 6.02, places=1)
        everyone = mix.render([t * 3 for t in self.tracks], [mix.Strip(2)] * 3)
        self.assertLessEqual(np.abs(everyone).max(), 1)

    def test_soft_clip_is_smooth_and_leaves_quiet_audio_alone(self):
        x = np.linspace(-4, 4, 80001, dtype=np.float32)
        y = mix.soft_clip(x)
        self.assertTrue(np.array_equal(y[np.abs(x) <= 0.8], x[np.abs(x) <= 0.8]))
        self.assertGreaterEqual(np.diff(y).min(), 0)
        self.assertLess(np.abs(np.diff(y, 2)).max(), 1e-5)


class Windows(unittest.TestCase):
    def test_joining_perfect_pieces_gives_the_original(self):
        for frames in (30, 250, 251, 449, 450, 451, 1234):
            signal = np.random.default_rng(0).standard_normal(frames * separate.FRAME).astype(np.float32)
            starts = separate.window_starts(frames, separate.WINDOW, separate.HOP)
            pieces = [signal[s * separate.FRAME:(s + separate.WINDOW) * separate.FRAME] for s in starts]
            joined = separate.join(pieces, starts, frames, separate.WINDOW, separate.GUARD)
            np.testing.assert_allclose(joined, signal, atol=1e-5)


class SecondPass(unittest.TestCase):
    def setUp(self):
        self.noise = np.random.default_rng(0).standard_normal((3, 40000)).astype(np.float32)

    def test_voices_that_already_add_up_are_not_changed(self):
        np.testing.assert_allclose(separate.share_rest(self.noise.sum(0), self.noise), self.noise, atol=1e-5)

    def test_half_of_the_missing_sound_comes_back(self):
        mix = self.noise.sum(0)
        rest = mix - separate.share_rest(mix, 0.8 * self.noise).sum(0)
        np.testing.assert_allclose(rest, 0.1 * mix, atol=1e-5)

    def test_long_recordings_are_shared_without_seams(self):
        mix, voices = self.noise.sum(0), 0.8 * self.noise
        whole = separate.share_rest(mix, voices)
        with mock.patch.object(separate, "SHARE_BLOCK", 128 * 50):
            np.testing.assert_allclose(separate.share_rest(mix, voices), whole, atol=1e-5)

    def test_one_person_alone_gets_no_background_back(self):
        np.testing.assert_array_equal(separate.share_rest(self.noise[0], self.noise[1:2]), self.noise[1:2])

    def test_second_pass_input_keeps_the_own_voice(self):
        voices = np.eye(3, dtype=np.float32)
        np.testing.assert_array_equal(separate.without_others(voices.sum(0), voices),
                                      [[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])


class Tracking(unittest.TestCase):
    def test_ids_stay_left_to_right_and_survive_gaps(self):
        tracker = Tracker()
        for i in range(100):
            faces = [face(400 + i * 0.5), face(100 + i * 0.5)]
            if 40 <= i < 60:
                faces.pop()            # the left person is hidden for 20 frames
            tracker.update(i, faces)
        people = tracker.people(100)
        self.assertEqual([len(p.faces) for p in people], [80, 100])
        self.assertLess(people[0].last.box[0], people[1].last.box[0])
        center, side = mouth.mouth_path(people[0], 100)
        self.assertAlmostEqual(center[50, 0], 130 + 25, delta=0.6)    # interpolated through the gap
        self.assertTrue(np.all(side > 0))

    def test_short_false_detections_are_ignored(self):
        tracker = Tracker()
        for i in range(100):
            tracker.update(i, [face(100)] + ([face(600)] if i < 10 else []))
        self.assertEqual(len(tracker.people(100)), 1)

    def test_crop_is_centred_on_the_mouth(self):
        gray = np.zeros((300, 300), np.uint8)
        gray[148:153, 118:123] = 255
        crop = mouth.crop_mouth(gray, np.array([120.0, 150.0]), 60.0)
        y, x = np.argwhere(crop > 128).mean(axis=0)
        self.assertEqual(crop.shape, (96, 96))
        self.assertAlmostEqual(x, 47.5, delta=0.6)
        self.assertAlmostEqual(y, 47.5, delta=0.6)


class Sync(unittest.TestCase):
    """A flash and a beep at the same known times must land in the same place after extraction."""

    def check(self, fps: str, audio_delay: float):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            clip = folder / "clip.mkv"
            # A 0.2 s flash and a 0.2 s beep every 10 s.
            flash = f"color=black:s=160x120:r={fps}:d=40,geq=lum='if(lt(mod(T,10),0.2),235,16)':cb=128:cr=128"
            beep = f"aevalsrc='if(lt(mod(t+{audio_delay},10),0.2),0.5*sin(2*PI*1000*t),0)':s=48000:d={40 - audio_delay}"
            subprocess.run([media.ffmpeg_exe(), "-loglevel", "error", "-y",
                            "-f", "lavfi", "-i", flash,
                            "-itsoffset", str(audio_delay), "-f", "lavfi", "-i", beep,
                            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s16le", str(clip)], check=True)
            audio = media.extract_audio(clip, folder / "mix.wav")
            media.make_25fps_video(clip, folder / "v.mp4")
            count = media.slot_count(len(audio))
            self.assertEqual(count, round(len(audio) / 16000 * 25))
            light = np.array([f.mean() for f in media.read_frames(folder / "v.mp4", count)])
        errors = []
        for start in (10, 20, 30):
            seen = np.flatnonzero(light[(start - 1) * 25:] > 100)[0] / 25 + start - 1
            heard = np.flatnonzero(np.abs(audio[(start - 1) * 16000:]) > 0.05)[0] / 16000 + start - 1
            # The first source frame at or after `start` is where the flash really begins.
            rate = float(Fraction(fps))
            shown = np.ceil(start * rate - 1e-6) / rate
            self.assertLess(abs(heard - start), 0.001)
            errors.append((seen - shown) * 1000)
        print(f"  {fps} fps, audio starts at {audio_delay} s: picture error {np.round(errors, 1)} ms")
        self.assertLessEqual(np.abs(errors).max(), 21)               # half a 25 fps frame, so no drift either

    def test_25_fps(self): self.check("25", 0)
    def test_30_fps(self): self.check("30", 0)
    def test_ntsc_rate(self): self.check("30000/1001", 0)
    def test_audio_that_starts_late(self): self.check("30", 0.5)


class LipSync(unittest.TestCase):
    """The offset search, with a fake FALCON that only works when lips and sound match."""

    def find(self, late: int) -> SyncFinder:
        window, history = 50, 66

        def fake_step(sound, mouths):
            time_of = mouths[0, :, 0, 0].astype(int)           # the test mouths carry their own time
            wrong = abs(int(time_of[0]) - int(np.round(sound[0, 0] * 1000)))
            return sound / len(sound) * (1 if wrong == 0 else 0.7 if wrong == 1 else 0.1)

        finder = SyncFinder(window)
        for _ in range(40):
            sound = np.repeat(np.arange(history), 640).astype(np.float32) / 1000
            mouths = np.zeros((2, history, 96, 96), np.uint8)
            mouths[:, :, 0, 0] = np.clip(np.arange(history) - late, 0, 255)
            finder.run_one(fake_step, sound, mouths)
        return finder

    def test_finds_late_and_early_pictures(self):
        for late in (-7, -2, 0, 3, 8):
            finder = self.find(late)
            self.assertTrue(finder.certain)
            self.assertEqual(finder.offset, late)


class LivePeople(unittest.TestCase):
    def test_faders_are_kept_reused_and_not_given_to_flickers(self):
        people, gray = People(), np.zeros((400, 900), np.uint8)
        for i in range(20):
            people.update(i, [face(500), face(100)] + ([face(800)] if i == 5 else []), gray)
        self.assertEqual([(p.slot, p.face.box[0]) for p in people.active], [(1, 100), (2, 500)])
        for i in range(20, 60):                                 # person 1 hides for 1.6 s: the fader stays
            people.update(i, [face(500)], gray)
        self.assertEqual([p.slot for p in people.active], [1, 2])
        for i in range(60, 200):                                # gone for good
            people.update(i, [face(500)], gray)
        self.assertEqual([p.slot for p in people.active], [2])
        self.assertEqual(np.stack(people.active[0].mouths).shape, (66, 96, 96))


if __name__ == "__main__":
    unittest.main()
