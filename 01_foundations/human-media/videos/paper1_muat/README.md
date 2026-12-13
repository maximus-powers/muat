# A Meta Universal Approximation Theorem: the film

A narrated animation of [Paper 1](../../../../05_papers/paper1_muat/main.tex), built
with Manim Community. It opens with the classical universal approximation theorem,
states the same recipe one level up, and says what that means in practice before
any formula appears. The later parts stay visual and keep four formulas on screen.
The full statements and proofs are in the paper.

| Part | Scene file | Covers |
|---|---|---|
| 1 | `scenes/paper1_1_idea.py` | The classical recipe (a target function, then weights, then every input), the same recipe one level up as in Figure 1, and the three practical jobs this sits under. |
| 2 | `scenes/paper1_2_probes.py` | What finite observations determine: the coverage bound `e + 2Lh`, a value at a point that was not queried, and probes that lie on one line. |
| 3 | `scenes/paper1_3_weights.py` | Choosing representatives: exchanging two hidden units changes the weight array and not the function, the mean of two orderings of the same rows computes a different function, and rescaling a ReLU unit changes the raw size of the weights without changing the function. |
| 4 | `scenes/paper1_4_theorem.py` | The two-ray family, its probes and the request, approximation by straight pieces, the bound `eta + 5/(4m^2)`, the order of choice, and the second family with its protected inputs. |
| 5 | `scenes/paper1_5_stability.py` | Rounding to a grid and what a probe sees of it, two edits applied in both orders, and the cost of exact protection `delta^2 / (1 - c^2)`. |
| 6 | `scenes/paper1_6_subspace.py` | The subspace floor `1 - K/N` and the break-even condition. |
| 7 | `scenes/paper1_7_limits.py` | Three ways the conclusion fails (one reading, an ambiguous family, a receiving network that is too small), the summary, and the note on the Lean formalization. |

## What is computed and what is illustration

Every curve, weight and error on screen is computed from the formulas of the
paper by the functions in `scenes/paper1_math.py`. `scenes/paper1_check.py`
tests those functions against the paper: the spline lemma, both bounds of the
theorem with and without observation error, the coverage bound, the examples of
the symmetry, rounding, editing and subspace sections, the break-even condition
and the counterexamples of the necessity section.

These things on screen are illustrations and not statements of the paper:

- The fit in the classical recap of part 1 is a least-squares fit of logistic
  units to an arbitrary curve, computed in the scene file. The network cards
  and the three job cards in part 1 are schematic.
- The network with two hidden units that opens part 3 is an arbitrary example
  of the permutation symmetry.
- The subject curve in part 2 is an arbitrary function chosen to respect the
  slope limit. The shaded region is the set of values that the readings and
  the slope limit allow.
- In part 5 the sample weights on the grid are arbitrary, and the turning
  probe keeps the length of the paper's probe `(1, 1)`.
- "Largest error found" in part 4 is a maximum over a finite grid of subjects,
  requests and inputs, so it is a lower estimate of the supremum.
- The cloud of models and the cost lines in part 6 are schematic. The subspace
  floor is drawn for `N = 2` and `K = 1`.
- The single reading in part 7 (the sum of the two coordinates) is one
  example of a continuous reading.

The film states that the theorem is proved for two specified families. It
makes no empirical claim about large models.

## Rendering

Rendering runs on Modal (CPU only). Run these from this directory.

```bash
# numeric self-check of the maths behind the film
modal run render_app.py --selfcheck

# low-resolution preview of one part, with contact sheets in out/sheets/
modal run render_app.py --parts paper1_2_probes --quality l

# the film at 1080p: renders the seven parts in parallel, joins them, and
# compares a Whisper transcript of the result with the script
modal run render_app.py --quality h --fetch --check
```

Outputs are written to the Modal Volume `paper1-film` under `/out/<quality>/`:
one MP4 per part, the joined `paper1.mp4`, captions as `paper1.srt` and
`paper1.vtt`, and `paper1_chapters.txt` with the start time of each part. With
`--fetch` the joined film is also copied to `out/`. Rendered video is not kept
in Git.

## Narration

The voice is synthesized inside the container by the open-source Kokoro speech
model, so the script is not sent to any outside service. The default voice is
`am_michael`. `--voice` selects another entry of `VOICES` in `render_app.py`.
`--speech false` skips synthesis and paces the picture from the word count,
which is enough to check layout.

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
