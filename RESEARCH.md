# Research log

Notes for a later paper: every idea tried, where it came from, how it was tested and what came out, including what did
not work. Numbers per voice are in [research/results](research/results), and the scripts that made them are in
[research](research). The FALCON network is never trained or changed here. Everything below happens around it.

## Question

FALCON pulls out one person's voice from the mix by watching that person's mouth. Mute runs it once per person, and the
runs know nothing of each other. **How much better does it get, without any training, if the runs help each other?**

## Test setup

**Clips.** Built from the GRID corpus by [tests/make_test_clips.py](tests/make_test_clips.py): real videos of people
speaking, placed side by side, voices added at equal loudness. The clean voices are known, so results can be measured.
Each clip is 15 s.

| Use | Clip | Content |
|---|---|---|
| Tuning | `two_people` | two different people |
| Tuning | `three_takes_staggered_man`, `three_takes_staggered_woman` | one person three times, starts 1 s apart |
| Tuning | `three_takes_same_man`, `three_takes_same_woman` | one person three times, same start: near-identical mouth rhythm |
| Check | `check_two_people`, `check_two_men`, `check_three_people` | different people |
| Check | `check_three_takes_staggered` | one person three times, starts 1 s apart |

Settings are chosen on the tuning clips only. The check clips have other speakers and are used once settings are fixed.

**Conditions.**

- `clean`: the plain mix, after the AAC coding of the video file.
- `room`: artificial echo (0.35 s decay) on every voice, plus low-frequency noise at -15 dB. Scores are measured against the
  voices *without* echo, which FALCON cannot fully reach, so the numbers are lower by nature.
- `hidden`: one more voice at -5 dB, of somebody the camera does not see.

**Measure.** SI-SDR improvement in dB: how much closer the output is to the clean voice than the untouched mix was.
Higher is better, 0 means no gain. Tables give the mean per clip, then over clips.

**Baseline.** The released FALCON checkpoint, 10 s windows with 2 s overlap, one pass per person.

**Limits of this setup.** Few speakers, studio recordings, short sentences with a fixed grammar, artificial mixing and
artificial echo. SI-SDR is not a listening test. A paper needs a public benchmark (LRS2-2Mix, VoxCeleb2-Mix or
RealSSA), many more speakers, confidence intervals, PESQ/STOI and real recordings.

## Papers read

| Paper | What was taken from it |
|---|---|
| Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World Acoustic Scenes (FALCON), [2610.32749](https://arxiv.org/abs/2610.32749) | The model. Its lip branch looks 120 ms ahead; trained with rooms, noise and other speakers |
| Differentiable Consistency Constraints for Improved Deep Speech Enhancement, [1811.08521](https://arxiv.org/abs/1811.08521) | Mixture consistency: voices should add up to the mix. Used here after the network, without training (E02, E03) |
| Training-Free Multi-Step Inference for Target Speaker Extraction, [2603.10921](https://arxiv.org/abs/2603.10921) | Running a frozen model again on a blend of mix and first result (E10). Led to the second pass of E02 |
| CF-AVSS: A Coarse-to-Fine Audio-Visual Speech Separation Framework, [2610.21773](https://arxiv.org/abs/2610.21773) | A trained second stage and fusion of both estimates; warns about forcing the sum when there is shared noise (tested in E03, E07) |
| Looking into Your Speech: Learning Cross-modal Affinity (CaffNet), [2104.02775](https://arxiv.org/abs/2104.02775) | Lip and sound offsets matter and can be searched (E08) |
| Evaluating Inference-time Algorithms for Semantic Sound Scene Segmentation, [2610.03602](https://arxiv.org/abs/2610.03602) | Error of the summed outputs as a score that needs no clean voice (E08) |
| MeMo, [2507.15294](https://arxiv.org/abs/2507.15294) | Memory of the speaker's own voice for live use. Needs trained parts, so not used |

Not done yet: a proper search for earlier work that subtracts the other speakers' estimates before a second pass of a
frozen audio-visual extractor. The idea is close to "parallel interference cancellation" in radio receivers. **Do not
claim it as new before that search.**

## The method that came out

For people 1..P with mouths `m_p`, mix `x` and frozen FALCON `F`:

1. First pass: `a_p = F(x, m_p)`
2. Second pass: `b_p = F(x - 0.5 * sum of a_q for q != p, m_p)`. The lip features of pass 1 are reused.
3. Rest of the mix: `r = x - sum of b_q`. In the short-time spectrum (512-point window, step 128), every person gets
   back `0.5 * r * |b_p| / sum of |b_q|`.

With one person, only step 1 is used. Code: [mute/separate.py](mute/separate.py).

## Experiments

E05 is the only one on the check clips, apart from the offset search (E08, E09). All others are on the tuning clips.
"Mean" is over all clips and all conditions listed.

### E01 Which checkpoint?

One pass each, and plain averages of the outputs of several checkpoints.

| Checkpoint | clean | room | hidden | mean |
|---|---|---|---|---|
| **RealSSA, small (used by Mute)** | 5.5 | 4.7 | 5.3 | 5.16 |
| RealSSA, big | 5.4 | 3.8 | 5.7 | 4.94 |
| VoxCeleb2 | 4.5 | 3.2 | -0.6 | 2.34 |
| LRS2 | 3.6 | 2.7 | 2.8 | 3.03 |
| LRS3 | 2.5 | 2.0 | 1.3 | 1.91 |
| Mean of RealSSA small and big | 6.3 | 4.7 | 6.3 | 5.76 |
| Mean of RealSSA small, big and VoxCeleb2 | 6.8 | 4.9 | 5.8 | 5.82 |
| Mean of all five | 6.7 | 4.9 | 5.2 | 5.60 |

With two different people in the clean mix, all others beat the small RealSSA model (VoxCeleb2: 13.4 against 10.1 dB). With one person three times,
or an unseen voice, those trained on simpler data fall apart. Averaging three models gives 0.7 dB for three or more times the work;
the second pass (E02) gives more for twice the work.

### E02 A second pass with the other voices taken out

| Method | clean | room | hidden | mean |
|---|---|---|---|---|
| One pass (baseline) | 5.5 | 4.7 | 5.3 | 5.16 |
| One pass, all of the rest shared | 7.8 | 5.5 | 6.3 | 6.52 |
| Second pass, others x0.4 removed | 7.4 | 5.7 | 6.6 | 6.56 |
| Second pass, others x0.6 removed | 7.2 | 5.5 | 6.4 | 6.36 |
| Second pass, others x0.8 removed | 6.1 | 4.2 | 5.6 | 5.29 |
| Second pass x0.4 or x0.6, all of the rest shared | 8.7 | 5.7, 5.8 | 6.7, 6.6 | 7.04 |
| Third pass (x0.6 twice) | 7.3 | 5.4 | 6.5 | 6.39 |

- Both ideas help by themselves, and together they help more.
- Removing too much does harm: mistakes of the first pass then cut holes into the wanted voice.
- A third pass adds almost nothing. Averaging the first and second pass does not beat sharing (see the result file).

### E03 How to share the rest

Second pass x0.5 in all rows.

| Sharing | clean | room | hidden | mean |
|---|---|---|---|---|
| None | 7.5 | 5.7 | 6.7 | 6.62 |
| All of the rest, by strength | 8.9 | 5.8 | 6.7 | 7.11 |
| **Half of the rest, by strength (chosen)** | 8.7 | 5.9 | 7.4 | **7.34** |
| Half, by squared strength | 8.7 | 5.9 | 7.2 | 7.26 |
| All, but the rest counts as one more source | 8.3 | 5.8 | 7.0 | 7.07 |

The rest is partly missing speech and partly noise or unseen people. Handing back half gains nearly everything in the
clean case and loses nothing in the other two. The cleverer version, with the rest as its own source, was not better.

### E04 A second checkpoint in the second pass

| Second pass by | clean | room | hidden | mean |
|---|---|---|---|---|
| RealSSA checkpoint | 8.7 | 5.9 | 7.4 | 7.34 |
| VoxCeleb2 checkpoint | 6.4 | 4.6 | 2.5 | 4.51 |
| 75% / 25% blend of both | 8.9 | 6.0 | 7.2 | 7.37 |
| 50% / 50% blend of both | 8.4 | 5.7 | 6.2 | 6.77 |

Not used: twice the work of the second pass for 0.03 dB, and weaker when somebody off camera speaks.

### E05 Check on new speakers

Run once, with the settings already fixed.

| Method | clean | room | hidden | mean |
|---|---|---|---|---|
| One pass (baseline) | 6.4 | 4.8 | 6.2 | 5.81 |
| Only half of the rest shared | 7.5 | 5.2 | 7.0 | 6.56 |
| Only the second pass | 8.2 | 5.7 | 7.6 | 7.15 |
| **Second pass, half shared (chosen)** | 8.6 | 5.8 | 7.8 | **7.40** |

| Clean, per clip | two people | two men | three people | one person x3, staggered |
|---|---|---|---|---|
| One pass (baseline) | 8.0 | 4.8 | 7.5 | 5.5 |
| **Chosen method** | 9.2 | 6.2 | 9.9 | 9.3 |
All 30 voice and condition pairs got better, by 1.7 dB on average (smallest gain: 0.002 dB). Mean gain per clip: two people 0.6,
two men 1.1, three people 1.8, three staggered takes 2.9 dB. More voices, more gain. Only four clips, so this is not yet statistics.

### E06 Live mode

Windows of 2 s every 0.4 s, first 12 s of each tuning clip, clean.

| Method | mean | FALCON runs per step |
|---|---|---|
| One pass (before) | 5.39 | 1 |
| One pass, half of the rest shared | 6.48 | 1 |
| **Second pass, half of the rest shared** | **7.91** | 2 |
| Clean the input with earlier output instead of a second pass | 4.96 | 1 |
| The same, half of the rest shared | 5.97 | 1 |

The free version, which reuses what live mode already returned, was worse than doing nothing. The likely reason, not tested: the
newest part of the window was never cleaned, so the network hears other people suddenly get louder just where it matters.
Half precision (float16) gave the same quality but only 10% more speed (111 to 100 ms), so it is not used.

End to end, streamed at real speed into the running app (4 repeats, last one scored):

| Stream | Before | Now | Second pass ran in | Delay from server |
|---|---|---|---|---|
| Two people, picture 120 ms late | 4.8 to 5.2 dB | 10.5 dB | 100% of steps | 0.84 s (before 0.70 to 0.74) |
| Same man 3 times, picture 80 ms early | 7.7 dB | 9.6 dB | 97% of steps | 0.75 s (before 0.75) |

Single runs. "Before" had 3 repeats and "now" 5. For two people the search settled on 160 ms instead of 120 ms, so part of the difference may come from
the offset and not from the method. The table above (5.39 to 7.91) compares the methods with the offset fixed.

### E07 Where could this do harm?

`loud`: an unseen voice as loud as the others, plus noise at -5 dB. `turns`: everybody, then only one person, and so on, in 3 s blocks.
Leak is the level of a silent person's track while somebody else speaks, relative to the mix.

| Method | loud | turns | leak in turns |
|---|---|---|---|
| One pass (baseline) | 5.6 | 5.4 | -26.7 dB |
| Second pass | 7.0 | 7.5 | -31.1 dB |
| **Second pass, half shared (chosen)** | 6.9 | 9.1 | -28.9 dB |
| Second pass, a quarter shared | 7.3 | 8.5 | -30.1 dB |

No harm on average. With a very loud background, sharing helps no more, and `two_people` is where it was before (7.5 against 7.6 dB).

### E08 Finding the lip-sync offset of a recording

FALCON breaks down when lips and sound are more than about 40 ms apart (`two_people`: 10.6 dB at 0, 8.9 at +40 ms, -14.8 at +80 ms, one pass).
With the right offset the voices add up to the mix; with a wrong one they do not. Offsets of -8 to +8 frames were scored on the loudest
2 s windows, all nine clips in three conditions (27 cases, true offset 0).

| Windows | right within 1 frame | wrong when the best offset wins by more than 1 dB |
|---|---|---|
| 1 | 23 of 27 | 2 of 16 |
| 2 | 25 of 27 | 0 of 21 |
| 4 | 24 of 27 | 0 of 21 |

The misses are all clips of one person three times, mostly in lockstep, where every mouth fits every voice.

The rule that Mute uses: if the voices already add up to 7 dB or better, stop. Otherwise test every second offset, then the
neighbours of the best one. Move the picture only if the best offset wins by more than 1.5 dB and beats "no shift" by more than
2.5 dB. These limits were read from the scores above, check clips included, so E08 and E09 are not a held-out result.

### E09 The finished search on shifted clips

| Case | found within 1 frame | left alone | moved wrongly |
|---|---|---|---|
| Picture 200 ms early, clean | 7 of 9 | 2 | 0 |
| Picture 120 ms late, room | 6 of 9 | 3 | 0 |
| Picture right, hidden voice | 9 of 9 | - | 0 |

The five that were left alone are the lockstep clips (four cases) and the staggered woman in the room.

### E10 Small ideas that did not matter

| Change, on top of one pass | clean | room | hidden | mean |
|---|---|---|---|---|
| None (baseline) | 5.5 | 4.7 | 5.3 | 5.16 |
| Average with the result for mirrored mouths | 5.5 | 4.7 | 5.4 | 5.21 |
| Average over mouths shifted by -1, 0 and +1 frame | 5.1 | 4.6 | 5.0 | 4.91 |
| Run again on half mix, half first result (multi-step idea, one fixed step) | 6.1 | 4.9 | 5.7 | 5.55 |

The multi-step row is a simplified version of that paper: one step with a fixed blend, without its search for the best blend.
Taking out the *other* people (E02) uses the same amount of work and gives 6.4 to 6.6 on the same clips.

The input level makes no difference at all (x0.3 to x3), because FALCON normalises it.

## App tests

The finished app, video in and voices out. Windows 11, Intel i7-13620H, RTX 4060 Laptop, Python 3.11. "Other voices" is how loud the other
people still are compared with the wanted person (lower is better).

| Clip (15 s each) | Before: one pass | Now: improvement per person | Now: other voices per person |
|---|---|---|---|
| Two different people | 11.0, 9.2 dB | 11.5, 11.5 dB | -22, -21 dB |
| Same woman 3 times, takes start 1 s apart | 12.4, 4.6, 9.0 dB | 16.5, 12.9, 13.0 dB | -35, -24, -22 dB |
| Same man 3 times, takes start 1 s apart | 8.3, 2.9, 7.5 dB | 11.7, 11.0, 10.1 dB | -17, -20, -25 dB |
| Same woman 3 times, in lockstep | 4.1, 3.7, 2.5 dB | 5.0, 4.0, 7.0 dB | -9, -7, -9 dB |
| Same man 3 times, in lockstep | 1.2, 0.3, -4.9 dB | 2.7, 3.1, **-0.6** dB | -4, -5, **-1** dB |

Those clips were used to choose the settings. These four, with other speakers, were kept aside and only used to check:

| Check clip | Improvement per person | Other voices per person |
|---|---|---|
| Two different people | 8.9, 9.5 dB | -20, -19 dB |
| Two men | 6.3, 6.2 dB | -11, -15 dB |
| Three different people | 8.5, 11.8, 9.3 dB | -15, -19, -13 dB |
| Same person 3 times, takes start 1 s apart | 10.1, 8.3, 9.2 dB | -14, -14, -17 dB |

On the check clips the new method is 1.7 dB better on average than one pass. That includes versions with echo and noise, and with an extra voice off camera.

**The lockstep man is still a failure**, only a smaller one. All GRID sentences have the same six-word pattern and the same timing. When 3 takes start at the
same moment, the three mouths open and close almost together, and lip movement can no longer tell the voices apart.
Takes with different words and rhythm work much better.

### Acceptance tests from the brief

| Acceptance test | Result |
|---|---|
| Three takes of one person | Passed when the takes are not in lockstep. Failed for the man in lockstep. |
| Two people | Passed on a clip built from two real recordings. **Not tested** on one real recording of two people in a room. |
| Mixer | Passed. Mute all is pure silence. 200% is 6 dB louder than 100%. The exported WAV matches the browser's own mix within one 16-bit step, in 6 settings. |
| Sync | Passed. Number of mouth frames = duration x 25. Tracks are as long as the mix. Picture error is 0 ms at 25 and 30 fps and at most 20 ms at 29.97 fps, with no drift over 40 s. |
| Offline | Passed with all of Python's network access blocked. The computer itself was not disconnected. |
| CPU only | Passed, but slower than before because of the second pass: 15 s clips take 32 s with 2 people and 55 to 90 s with 3 (one pass: 28 to 35 s with 3). |
| Graphics card | Passed. 17 s for a 15 s clip with 3 people, with the same quality. The first video after starting takes a few seconds more. |
| Lip sync check | 9 clips with the picture 200 ms early, 9 with 120 ms late (and echo): 13 of 18 found within 40 ms. The other 5 were left as they were. 9 correct clips were not touched. |

### Live mode, end to end

The same clips were streamed to Mute at real speed on the RTX 4060. The picture was shifted on purpose, to test the lip sync.

| Stream | Improvement | Delay from server | Pieces dropped |
|---|---|---|---|
| Two people, picture 120 ms late | 10.5 dB (before the second pass: 4.8 to 5.2 dB) | 0.84 s | 0 |
| Same man 3 times, picture 80 ms early | 9.6 dB (before: 7.7 dB) | 0.75 s | 0 |

An offset within 40 ms of the right one was found after 11 to 14 seconds. The second pass ran in 97 to 100% of the steps.

**Not tested:** a real camera, a real Google Meet or Zoom call, or sessions longer than about 75 seconds. In the browser, a clip took the place of the camera (Edge's simulated
camera): faces, voices and a delay of 0.8 s were fine, but in about 40 s the lip sync search did not settle. The simulated camera loops sound and picture
separately, so they may never have matched; this was not looked into further.

## Reproduce

```powershell
.venv\Scripts\python tests\make_test_clips.py
.venv\Scripts\python research\bench.py e02_second_pass
```

`bench.py` takes E01 to E05 and E10. E06 to E09 are started directly; the first lines of each script say how. The other checkpoints for E01 and
E04 go into `research/weights/` (not in this repository): `falcon-big.pt`, `falcon-vox2.pt`, `falcon-lrs2.pt` and `falcon-lrs3.pt` from
the FALCON authors' [Hugging Face page](https://huggingface.co/JusperLee), Apache 2.0.
Machine: Windows 11, i7-13620H, RTX 4060 Laptop 8 GB, PyTorch 2.14.1 with CUDA 13.0.

## To do before a paper

- Search for earlier work on the second-pass idea (see "Papers read").
- A public benchmark with hundreds of mixes, the original FALCON numbers reproduced first, then confidence intervals.
- PESQ, STOI and speech recognition errors next to SI-SDR, and a listening test.
- Real recordings: two people in one room, a real meeting.
- The same method around another extraction model, to see whether it is general.

## Diary

- **23 December 2026.** App built. One pass per person, 10 s windows. Mouth crop 2.13 x mouth width scored 10.6 dB against 9.8 dB for 1.6 x
  (`two_people`). 2 s windows gave 7.5 dB. Lockstep takes of one person found to be the hardest case. Live mode added with its own offset search.
- **24 December 2026.** Papers read, E01 to E10, second pass and sharing built into recorded and live mode, offset search added for recordings.
