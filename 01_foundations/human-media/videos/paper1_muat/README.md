# A Meta Universal Approximation Theorem: the film

A narrated animation of [Paper 1](../../../../05_papers/paper1_muat/main.tex), built
with Manim Community. It follows the paper section by section, with the same
numbers and titles, and each section says first what becomes possible and then
which law it obeys. It opens with the classical universal approximation theorem
and states the same recipe one level up before any formula appears. The later
sections stay visual and keep a short list of formulas on screen. The full
statements and proofs are in the paper.

| Section | Scene file | Covers |
|---|---|---|
| 1 Introduction | `scenes/paper1_1_idea.py` | The classical recipe (a target function, then weights, then every input), the same recipe one level up as in Figure 1, and the three things a fixed decoder can do from behavior alone: read a model, write a model, and change a model while protecting the rest. |
| 2.1 What external probes can see | `scenes/paper1_2_probes.py` | Knowing a thing by its responses (Cayley, Yoneda, Lawvere) and the price `2h` of a finite panel, the coverage bound `e + 2Lh`, a value at a point that was not queried, and probes that lie on one line. |
| 2.2 Why raw weights mislead | `scenes/paper1_3_weights.py` | Exchanging two hidden units changes the weight array and not the function, the mean of two orderings of the same rows computes a different function, and rescaling a ReLU unit changes the raw size of the weights without changing the function. Then the same question for other activations: the sign flip of tanh, the rescaling of GELU and SiLU that is not exact and dies off exponentially on large inputs, and the change of basis in attention. |
| 3 Constructive weight synthesis | `scenes/paper1_4_theorem.py` | The two-ray family, its probes and the request, approximation by straight pieces, the bound `eta + 5/(4m^2)`, the order of choice, and the second family with its protected inputs and its copy estimate. |
| 4.1 Quantization and protected sequential edits | `scenes/paper1_5_stability.py` | Rounding to a grid and what a probe sees of it, two edits applied in both orders, and the cost of exact protection `delta^2 / (1 - c^2)`. |
| 4.2 Behavioral complexity, subspaces, and scaling ratios | `scenes/paper1_6_subspace.py` | The example whose slope is the sum of all its weights: one degree of freedom and one probe for any number of weights, and `ceil(log2(ceil(1/(2 eps))))` bits to name the behavior. Then the subspace floor `1 - K/N` and the two ratios that govern scale. |
| 4.3 Sharp obstructions and necessity of the hypotheses | `scenes/paper1_7_limits.py` | Three ways the conclusion fails: one reading, an ambiguous family, and a receiving network that is too small. |
| 5 Related literature and outlook | `scenes/paper1_8_outlook.py` | The four lines of earlier work the paper names, what the theorem adds to them, the summary, the outlook, and the note on the Lean formalization. |

## What is computed and what is illustration

Every curve, weight and error on screen is computed from the formulas of the
paper by the functions in `scenes/paper1_math.py`. `scenes/paper1_check.py`
tests those functions against the paper: the spline lemma, both bounds of the
theorem with and without observation error, the coverage bound and the distance
panel, the examples of the symmetry, activation, rounding, editing, behavioral
complexity and subspace sections, and the counterexamples of the necessity
section.

These things on screen are illustrations and not statements of the paper:

- The fit in the classical recap of section 1 is a least-squares fit of
  logistic units to an arbitrary curve, computed in the scene file. The network
  cards and the three capability cards in section 1 are schematic.
- The subject curve in section 2.1 is an arbitrary function chosen to respect
  the slope limit. The shaded region is the set of values that the readings and
  the slope limit allow.
- The network with two hidden units that opens section 2.2 is an arbitrary
  example of the permutation symmetry. In the activation comparison the change
  under rescaling is drawn for the scale `a = 2`, and the weight blocks of the
  attention panel are schematic.
- "Largest error found" in section 3 is a maximum over a finite grid of
  subjects, requests and inputs, so it is a lower estimate of the supremum.
- In section 4.1 the sample weights on the grid are arbitrary, and the turning
  probe keeps the length of the paper's probe `(1, 1)`.
- In section 4.2 the weights of the example are an arbitrary choice with sum
  `0.6`, and the cloud of models is schematic. The subspace floor is drawn for
  `N = 2` and `K = 1`.
- The single reading in section 4.3 (the sum of the two coordinates) is one
  example of a continuous reading.

The film states that the theorem is proved for two specified families. It
makes no empirical claim about large models, and it says so where the scaling
ratios are discussed.

## Rendering

Rendering runs on Modal (CPU only). Run these from this directory.

```bash
# numeric self-check of the maths behind the film
modal run render_app.py --selfcheck

# silent low-resolution preview of one part, with contact sheets in out/sheets/
modal run render_app.py --parts paper1_2_probes --quality l --no-speech

# the film at 1080p: records the narration, renders the eight parts in parallel,
# joins them, and compares a Whisper transcript of the result with the script
modal run render_app.py --quality h --fetch --check
```

Outputs are written to the Modal Volume `paper1-film` under `/out/<quality>/`:
one MP4 per part, the joined `paper1.mp4`, captions as `paper1.srt` and
`paper1.vtt`, and `paper1_chapters.txt` with the paper's section number, the
title and the start time of each part. With `--fetch` the joined film is also
copied to `out/`. Rendered video is not kept in Git.

Inside a section the film names the paragraph or statement of the paper it is
on, in a small label beside the section mark. A scene sets it with
`self.beat("Proposition: a subspace floor")`. The start time of every label
is written to `paper1_breakdown.txt` and `paper1_breakdown.json` next to the
chapter list, so a viewer can jump to one statement.

## Narration

The voice is synthesized inside the container by an open-source speech model,
so the script is not sent to any outside service. The default voice is the
preset `zac` of Orpheus (`canopylabs/orpheus-3b-0.1-ft`, Apache-2.0), run on
CPU from the llama.cpp build `unsloth/orpheus-3b-0.1-ft-GGUF` with the SNAC
codec `hubertsiuzdak/snac_24khz` (MIT).

Orpheus is sampled, so a take can drop or change a word. The recording step in
`scenes/paper1_speech.py` therefore works line by line. It cuts each line into
sentence groups, records each group, transcribes the take with Whisper, and
records it again with a new seed until the transcript matches the script word
for word. The pieces are joined with short pauses and brought to one loudness.
Recordings are cached on the Volume by voice and text, so only lines that
changed are recorded again. `--record-only` stops after this step and prints
every piece that was not heard word for word. `--say "a line|another line"`
records loose lines to test a pronunciation.

Two surnames, Yoneda and Lawvere, are respelled for the voice in `ORPHEUS_SAY`.
Whisper writes what it hears of them as "Yonada" and "LaVere", so `HEARD_AS`
accepts those two spellings. With `--check`, the joined film is transcribed
once more by a smaller Whisper model, which reports a match ratio and lists the
places where its transcript differs from the script.

`--voice` selects another entry of `VOICES` in `render_app.py`. The Kokoro
voices (Apache-2.0) need no recording step. `--no-speech` skips the narration
and paces the picture from the word count, which is enough to check layout.

A scene is paced by its script. The animations inside a `with` block play
while the line is spoken, and `until` holds for a spoken fraction of it:

```python
with self.voice("Add probes, and the region closes in on the truth.") as line:
    self.play(FadeIn(count))
    line.until(0.5)        # wait until half of the line has been spoken
    self.play(Transform(region, tighter))
```

A contact sheet with the settled frame at the end of every spoken line is
written next to the render, for checking layout without watching the video.

One colour means one thing throughout: yellow for probes and their readings,
orange for the request and the edited target, blue for weights and the
network they define, green for what must be preserved, red for error.

## Lint

```bash
ruff check .
```
