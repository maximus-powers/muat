# A Meta Universal Approximation Theorem: the film

A narrated animation of [Paper 1](../../../../05_papers/paper1_muat/main.tex), built
with Manim Community. It follows the paper section by section, with the same
numbers and titles, and each section says first what becomes possible and then
which law it obeys. It opens on the grid of the paper's Figure 1: a function and
the universal approximation theorem in the left column, the Yoneda lemma and the
paper's theorem in the right one. The same recipe one level up follows before any
formula of the paper appears. The later sections stay visual and keep a short list of formulas on
screen. The full statements and proofs are in the paper.

| Section | Scene file | Covers |
|---|---|---|
| 1 Introduction | `scenes/paper1_1_idea.py`, `scenes/paper1_grid.py` | The grid of Figure 1, one cell at a time: a function as an arrow between two sets, the network that approximates a continuous function, the Yoneda lemma as a square that closes exactly, and the paper's theorem as the same square closing within a tolerance. Then that cell opened up into a subject network, a decoder and a new network, the classical recipe (a target function, then weights, then every input) next to the same recipe one level up, the three things a fixed decoder can do from behavior alone, and a map of the sections. |
| 2.1 Why raw weights mislead | `scenes/paper1_2_weights.py` | Exchanging two hidden units changes the weight array and not the function, the mean of two orderings of the same rows computes a different function, and rescaling a ReLU unit changes the raw size of the weights without changing the function. Then the same question for other activations: the sign flip of tanh, the rescaling of GELU and SiLU that is not exact and dies off exponentially on large inputs, and the change of basis in attention. |
| 2.2 What external probes can see | `scenes/paper1_3_probes.py` | The coverage bound `e + 2Lh`, a value at a point that was not queried, probes that lie on one line, and knowing a thing by its responses (Cayley, Yoneda, Lawvere) with the price `2h` of a finite panel. |
| 3 Constructive weight synthesis | `scenes/paper1_4_theorem.py` | The two-ray family, its probes and the request, the choice of ReLU for explicit constants, approximation by straight pieces, and Theorem 1 in two steps: the bound `5/(4m^2)` with exact probe readings, then `eta + 5/(4m^2)` when a reading is off by at most `eta`, so probe noise reaches the output with a gain of at most 1. Then the order of choice of Corollary 1 and the second family, whose noise gains are 1 on protected inputs, 2 for an edit and 4 for a copy. The section ends with Theorem 2, the same guarantee for other activations under three conditions, and Corollary 2: two probe activations recover both weights of a tanh, SiLU or GELU unit. |
| 4.1 Quantization and protected sequential edits | `scenes/paper1_5_stability.py` | Rounding to a grid and what a probe sees of it, two edits applied in both orders, and the cost of exact protection `delta^2 / (1 - c^2)`. |
| 4.2 Behavioral complexity, subspaces, and scaling ratios | `scenes/paper1_6_subspace.py` | The example whose slope is the sum of all its weights: one degree of freedom and one probe for any number of weights, and `ceil(log2(ceil(1/(2 eps))))` bits to name the behavior. Then the subspace floor `1 - K/N` and the two ratios that govern scale. |
| 4.3 Sharp obstructions and necessity of the hypotheses | `scenes/paper1_7_limits.py` | The three conditions the theorem rests on, and the exact failure when each is dropped: one reading, an ambiguous family, and a receiving network that is too small. |
| 5 Related literature and outlook | `scenes/paper1_8_outlook.py` | The four lines of earlier work the paper names, what the theorem adds to them, the summary, the outlook, and the note on the Lean formalization with its 105 named results. |

## How the sections are grouped

The paper has five sections, and two of them have subsections. The film shows
that grouping in three ways, all set up in `scenes/paper1_kit.py`.

- A map of the five sections opens each section. The tile of the section
  grows and becomes the running header.
- The running header names the section for as long as it lasts. A section
  with subsections has one chip for each. Going from 2.1 to 2.2, or from 4.1
  to 4.2 to 4.3, only moves the header on to the next chip, and the narration
  says which part of the section comes next.
- Each section has a pale accent colour for the header and the map, and a
  background tint. Subsections of one section share both.

A scene file sets `section = "2.1"`. It opens with `enter_section(...)` or,
inside a section, with `next_subsection(...)`, and ends with `leave()`, or with
`leave(stay=True)` when the next part belongs to the same section.

## The opening grid

The grid is the film's drawing of Figure 1 and is built in the order in which
the narration reads it. The upper row is category theory and the lower row is
neural networks. The left column is about functions and the right column about
external probes.

| | Functions | External probes |
| --- | --- | --- |
| Category theory | A morphism in **Set**: one arrow from `X` to `Y` with `f` on it. | The Yoneda lemma as a square. Along the top, the direct map `F` from an object `A` to the value `F(A)`. The detour goes down to the probe views `yA`, across to the maps from them to `F`, `Nat(yA, F)`, and back up to `F(A)` by the bijection. |
| Neural networks | The universal approximation theorem: the same arrow from `I^d` to `R` with a network `R(theta)` on it. | The paper's theorem for two families as the same square. Along the top, the target map `T` from a network `f` to the network `T(f)`. The detour goes down to the probe activations `S(f)`, across to one fixed meta-net `H_m`, the decoder, and back up to `T(f)` within a tolerance. |

Each cell of the right column is a square with four corners. A direct map runs
along the top. The detour leaves the same corner, goes through what the probes
read, and arrives at the same target: exactly in the Yoneda lemma, and within a
tolerance in the paper's theorem. The corners of the two squares stand at the
same places, and each shape of the lower row arrives as a copy of the shape
above it. The network that is probed in the lower right cell arrives as a copy
of the network in the lower left cell.

An object or a map is a plain box. A network is a blue box that holds a small
layered graph. Probes and what they read are yellow. Each shape carries the
symbol of the paper, and the words beside it are plain English (inputs, rule,
probe views, probe activations, fixed meta-net), so the grid can be read without
knowing either field. The row captions, exact math rules and learned
approximations, and the name of the fixed network are those of the figure. The lower right cell shows the mapping only. The request
that selects the target map enters in the scene after the grid, where the cell
is opened up into a subject network, a decoder and a new network. The cell
states a finite-probe analogue for two specified families. It is not presented
as a Yoneda lemma for networks. Where section 1 later draws the recipe with
pictures, the small network and probe shapes stand in front of the labels.

## What is computed and what is illustration

Every curve, weight and error on screen is computed from the formulas of the
paper by the functions in `scenes/paper1_math.py`. `scenes/paper1_check.py`
tests those functions against the paper: the spline lemma, the bounds of the
first theorem with and without observation error (the two rays, a bilinear edit,
its protected inputs and a copy), the recovery formulas of the second corollary
for the tanh, SiLU and GELU units, the coverage bound and the distance panel,
the examples of the symmetry, activation, rounding, editing, behavioral
complexity and subspace sections, and the counterexamples of the necessity
section.

These things on screen are illustrations and not statements of the paper:

- The grid of section 1 is the film's drawing of Figure 1. The layered graphs
  in its boxes are schematic: they do not show the widths of the networks in
  the paper. The fitted curve in the recipe rows of section 1 is a least-squares
  fit of logistic units to an arbitrary curve, computed in the scene file. The
  network cards and the three capability cards in section 1 are schematic.
- The network with two hidden units that opens section 2.1 is an arbitrary
  example of the permutation symmetry. In the activation comparison the change
  under rescaling is drawn for the scale `a = 2`, and the weight blocks of the
  attention panel are schematic.
- The subject curve in section 2.2 is an arbitrary function chosen to respect
  the slope limit. The shaded region is the set of values that the readings and
  the slope limit allow.
- The four activation curves in section 3 are drawn on the range from -4 to 4,
  each scaled to its card.
- "Largest error found" in section 3 is a maximum over a finite grid of
  subjects, requests and inputs, so it is a lower estimate of the supremum.
- The second theorem is shown as its statement only: three conditions and the
  conclusion. The film says that it guarantees a decoder and gives no weights
  or rate, and that the density of the decoder family is the classical theorem,
  which the paper cites. In the three panels of the second corollary the
  amplitude and stretch on screen are arbitrary positive values, and the
  numbers under "recovered" are computed from the two probe readings alone by
  the corollary's formulas.
- In section 4.1 the sample weights on the grid are arbitrary, and the turning
  probe keeps the length of the paper's probe `(1, 1)`.
- In section 4.2 the weights of the example are an arbitrary choice with sum
  `0.6`, and the cloud of models is schematic. The subspace floor is drawn for
  `N = 2` and `K = 1`.
- The single reading in section 4.3 (the sum of the two coordinates) is one
  example of a continuous reading.

The film states that the first theorem is proved for two specified families,
and the second corollary for three units with two weights each: tanh with both
weights positive, SiLU and GELU with neither weight zero. It makes no empirical
claim about large models, and it says so where the scaling ratios are
discussed.

## Rendering

Rendering runs on Modal (CPU only). Run these from this directory.

```bash
# numeric self-check of the maths behind the film
modal run render_app.py --selfcheck

# silent low-resolution preview of one part, with contact sheets in out/sheets/
modal run render_app.py --parts paper1_2_weights --quality l --no-speech

# the film at 1080p: records the narration, renders the eight parts in parallel,
# joins them, and compares a Whisper transcript of the result with the script
modal run render_app.py --quality h --fetch --check

# after a change to sections 3 and 4.2: record their new lines, render those two
# parts only and join the film again from the parts already on the volume
modal run render_app.py --sections 3,4.2 --quality h

# join the parts already on the volume again, without rendering any
modal run render_app.py --join --quality h --check
```

Outputs are written to the Modal Volume `paper1-film` under `/out/<quality>/`:
one MP4 per part with its own captions (`<part>.vtt`) and cue sheet
(`<part>.json`), the joined `paper1.mp4`, captions as `paper1.srt` and
`paper1.vtt`, and `paper1_chapters.txt` with the paper's section number, the
title and the start time of each part. Each part plays on its own, so the film
can be reviewed one section at a time. With `--fetch` the joined film is also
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

Orpheus is sampled, so a reading can drop or change a word, and its speed
varies from one reading to the next. The recording step in
`scenes/paper1_speech.py` therefore works piece by piece. It cuts each line at
its sentence ends, splits a long sentence at a clause mark, and never leaves a
piece of fewer than six words to be read alone. Each piece is read at a low
sampling temperature, transcribed with Whisper, and timed in letters per second
of speech with the pauses left out. A reading that matches the script word for
word at a pace within `PACE_BAND` of `PACE`, the usual pace of the voice, is
kept at once. Otherwise the piece is read again with a new seed, up to `TAKES`
times, and the reading closest to the script and then closest to that pace is
kept. Each piece is brought to the same loudness and faded over 10 ms at both
ends, and the pieces are joined with a fixed pause: `SENTENCE_GAP` after a
sentence and `CLAUSE_GAP` after a clause. The report gives the pace range of
the readings kept beside that of the first readings.
Recordings are cached on the Volume by voice and text, so only lines that
changed are recorded again. `--record-only` stops after this step and prints
every piece that was not heard word for word. `--say "a line|another line"`
records loose lines to test a pronunciation.

Two surnames, Yoneda and Lawvere, are respelled for the voice in `ORPHEUS_SAY`.
Whisper does not know them, nor Cybenko and Hornik, and writes what it hears as
"Yonada", "LaVere", "Sibenko" and "Hornick". `HEARD_AS` accepts those
spellings. The opening lines and the lines that open a section are spoken by
`enter_section` and `next_subsection`, and the recording step collects them
together with the lines of `voice`. With `--check`, the joined film is transcribed
once more by a smaller Whisper model, which reports a match ratio and lists the
places where its transcript differs from the script.

`--voice` selects another entry of `VOICES` in `render_app.py`. The Kokoro
voices (Apache-2.0) need no recording step. `--no-speech` skips the narration
and paces the picture from the word count, which is enough to check layout.

A scene is paced by its script. The animations inside a `with` block play
while the line is spoken, and `until` holds until given words of it are about
to be spoken:

```python
with self.voice("Add probes, and the region closes in on the truth.") as line:
    self.play(FadeIn(count))
    line.until("and the region")
    self.play(Transform(region, tighter))
```

The time of a cue comes from the recording. The length of every piece of a
line is stored beside its audio, and the words of a piece share that length by
their letters. Cues are written in the order of the line, and a render stops
before recording if a line does not contain one of its cues, so a change of
wording cannot leave an animation behind.

A contact sheet with the settled frame at the end of every spoken line is
written next to the render, for checking layout without watching the video.

One colour means one thing throughout: yellow for probes and their readings,
orange for the request and the edited target, blue for weights and the
network they define, green for what must be preserved, red for error.

## Lint

```bash
ruff check .
```
