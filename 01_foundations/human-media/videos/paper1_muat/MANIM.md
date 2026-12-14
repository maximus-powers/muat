# A Meta Universal Approximation Theorem: the film

A narrated animation of [Paper 1](../../../../05_papers/paper1_muat/main.tex), built
with Manim Community. It follows the paper section by section, with the same
numbers and titles, and each section says first what becomes possible and then
which law it obeys. It opens on the grid of the paper's Figure 1: a function and
the universal approximation theorem in the left column, the Yoneda lemma and the
paper's two-probe construction in the right one. The same recipe one level up
follows before any formula of the paper appears. The later sections stay visual
and keep a short list of formulas on screen. The full statements and proofs are
in the paper.

| Section | Scene file | Covers |
|---|---|---|
| 1 From observations to weights | `scenes/paper1_1_question.py`, `scenes/paper1_grid.py` | The grid of Figure 1, one cell at a time: a function as an arrow between two sets, the network that approximates a continuous function, the Yoneda lemma as a square that closes exactly, and the two-probe construction as the same square closing within a tolerance, with the request that selects the target. Then that cell opened up into a subject network, a decoder and a new network, the same route read as an encoder-decoder hypernetwork (a functional autoencoder for the identity request), the classical recipe next to the same recipe one level up, the three things a fixed decoder can do from behavior alone, the five views of the paper's question, and a map of the sections. |
| 2.1 External probes and realization fibers | `scenes/paper1_2a_fibers.py` | Realization and its fibers on one tanh unit `V tanh(Wx)`: the sign flip, the midpoint of two settings that leaves the fiber, and the rescaling that would need `tanh 2 = 2 tanh 1`. Then the other symmetries of Appendix B (ReLU rescaling, GELU and SiLU, attention), the behavioral quotient, the restricted Yoneda functor with its predecessor in Cayley's theorem and the criterion that the probes jointly separate parallel maps, and the descent rule: a decoder on probe profiles exists, uniquely, exactly when equal profiles carry equal labels. |
| 2.2 Resolution of a fixed observation | `scenes/paper1_2b_resolution.py` | Proposition 1 (`delta + 2h` for a distance panel), Proposition 2 (the coverage bound `e + 2Lh`), the examples that delimit both bounds (a value at a point that was not queried, probes that lie on one line), the extremal extensions as left and right adjoints to restriction with the example of Figure 2, and Propositions 3 and 4: the sharp criterion for a fixed observation, whose floor is half the widest spread of targets among subjects with equal observations. |
| 3.1 A common panel and feature bank | `scenes/paper1_3a_compact.py` | Theorem 1 for compact families: a finite panel, a finite bank of features and one decoder within `eps` of the target for every subject, request and input. The three steps of its proof (compactness, density, continuity), its relation to operator networks, and two caveats: the bank may grow as the tolerance shrinks, and for a prescribed panel the criterion of section 2.2 decides what is attainable. |
| 3.2 Weight selection for a prescribed receiver | `scenes/paper1_3b_receivers.py` | Proposition 5 (a receiver certificate: the residual `a` of the selection plus any margin `t`), Corollary 2 (pullback synthesis for any activation under three conditions, an existence statement), Table 1 with its six two-probe receivers, Corollary 3 (two probe activations recover both weights of a tanh, SiLU or GELU unit), and softmax pooling over two tokens, where the readings `(v, v s(alpha))` give back the value weight and the product of query and key. |
| 3.3 Two-probe ReLU synthesis with noise | `scenes/paper1_3c_two_probe.py` | The two-ray family, its probes and the request, the choice of ReLU for explicit constants, Lemma 1 on approximation by straight pieces, and Theorem 2 in two steps: the bound `5/(4m^2)` with exact probe readings, then `eta + 5/(4m^2)` when a reading is off by at most `eta`, so probe noise reaches the output with a gain of at most 1. Then the order of choice of Corollary 4 and the second family, whose noise gains are 1 on protected inputs, 2 for an edit and 4 for a copy. |
| 4.1 What survives perfect identification? | `scenes/paper1_4a_selection.py` | Proposition 6: one quadratic unit whose three readings determine the function, the loop of readings that closes while the weights arrive at the opposite point, the error of at least 1 for every continuous decoder into that unit, and the three-feature receiver that removes it. Then Propositions 7 to 9: one scalar observation, an unknown interaction, and a receiving network that is too small. |
| 4.2 What does noise cost? | `scenes/paper1_4b_noise.py` | The tube estimate `L_R (L_w eta + e)` and the floor from a shared noisy reading, saturation of a tanh unit at a fixed probe (`2 exp(-2bp)` against a difference above 1/5 at the input `1/b`), rounding to a grid and what a probe sees of it, two edits applied in both orders, the cost of exact protection `delta^2 / (1 - c^2)`, and the two-stage bound `eps2 + L_g eps1`. |
| 4.3 When is a small receiver enough? | `scenes/paper1_4c_recovery.py` | A subject within `e` of a combination of `r` known features, the bound `e + r M Lambda (eta + e)` and what the constant `Lambda` does as two features come to read alike, and the minimum-norm receiver with its Pythagoras identity. |
| 4.4 Which resources are necessary, and which suffice? | `scenes/paper1_4d_resources.py` | The three counts of the paper's table: bits (`k b >= ceil(log2 N_eps)`, with a slope example), dimensions (the subspace floor `1 - K/N`), and gates (`2B` probe slots and `B(7m - 1)` rectifiers for `B` independent two-ray blocks, with the rate and the assumptions it rests on). |
| 5 Related literature and outlook | `scenes/paper1_5_outlook.py` | The lines of earlier work the paper names, what the theorem adds to them, the summary, the two open questions, and the note on the Lean formalization with its 163 results. |

## How the sections are grouped

The paper has five sections, and three of them have subsections. The film shows
that grouping in three ways, all set up in `scenes/paper1_kit.py`.

- A map of the five sections opens each section. The tile of the section
  grows and becomes the running header.
- The running header names the section for as long as it lasts. A section
  with subsections has one chip for each, and the chip of the current one
  carries a short form of its title (`CHIP`). Going from 2.1 to 2.2, or
  along 3.1 to 3.3 and 4.1 to 4.4, only moves the header on to the next chip,
  and the narration says which part of the section comes next.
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
| Neural networks | The universal approximation theorem: the same arrow from `I^d` to `R` with a network `R(theta)` on it. | The paper's two-probe construction (Theorem 2) as the same square. Along the top, the target map `T` from a network `f` to the network `T(f)`. The detour goes down to the probe activations `S(f)`, across to one fixed meta-net `H_m`, the decoder, which also receives the request `q`, and back up to `T(f)` within a tolerance. |

Each cell of the right column is a square with four corners. A direct map runs
along the top. The detour leaves the same corner, goes through what the probes
read, and arrives at the same target: exactly in the Yoneda lemma, and within a
tolerance in the two-probe construction. The corners of the two squares stand at the
same places, and each shape of the lower row arrives as a copy of the shape
above it. The network that is probed in the lower right cell arrives as a copy
of the network in the lower left cell.

An object or a map is a plain box. A network is a blue box that holds a small
layered graph. Probes and what they read are yellow. Each shape carries the
symbol of the paper, and the words beside it are plain English (inputs, rule,
probe views, probe activations, fixed meta-net), so the grid can be read without
knowing either field. The row captions, exact math rules and learned
approximations, and the name of the fixed network are those of the figure. In
the lower right cell the request `q` that selects the target map enters the
meta-net from the side, as in the figure. The scene after the grid opens that
cell up into a subject network, a decoder and a new network. The cell states a
finite-probe analogue. The narration says that the paper proves it for compact
families (Theorem 1) and that the figure shows its most concrete case. It is
not presented as a Yoneda lemma for networks. Where section 1 later draws the
recipe with pictures, the small network and probe shapes stand in front of the
labels.

## What is computed and what is illustration

Every curve, weight and error on screen is computed from the formulas of the
paper by the functions in `scenes/paper1_math.py`. `scenes/paper1_check.py`
tests those functions against the paper: the spline lemma, the bounds of
Theorem 2 with and without observation error (the two rays, a bilinear edit,
its protected inputs and a copy), the recovery formulas of Corollary 3 for the
tanh, SiLU and GELU units and of softmax pooling, the distance panel and the
coverage bound, the extremal extensions and the floor of the sharp criterion,
the symmetry and activation examples of Appendix B, the loop of Proposition 6
and its three-feature bypass, saturation, rounding, editing and the two-stage
bound, the constant `Lambda` and the minimum-norm fit, the bit, dimension and
gate counts, and the counterexamples of Propositions 7 to 9.

These things on screen are illustrations and not statements of the paper:

- The grid of section 1 is the film's drawing of Figure 1. The layered graphs
  in its boxes are schematic: they do not show the widths of the networks in
  the paper. The fitted curve in the recipe rows of section 1 is a least-squares
  fit of logistic units to an arbitrary curve, computed in the scene file. The
  network cards and the three capability cards in section 1 are schematic. The
  five rows of the table of views are shortened from the paper's table.
- In section 2.1 the weight blocks, reading bars and network icons are
  schematic. In the activation comparison the change under rescaling is drawn
  for the scale `a = 2`.
- The subject curve of the coverage bound in section 2.2 is an arbitrary
  function chosen to respect the slope limit, and the shaded region is the set
  of values that the readings and the slope limit allow. The three thin curves
  between the extremal extensions are arbitrary functions that fit. The two
  targets drawn for the sharp criterion are schematic.
- The curves of the compact family, the target and the features in section 3.1
  are schematic, and so are the three small pictures of the proof steps.
- The four activation curves in section 3.2 are drawn on the range from -4 to
  4, each scaled to its card. In the three panels of Corollary 3 and in the
  pooling example the weights on screen are arbitrary admissible values, and
  the numbers under "recovered" are computed from the two probe readings alone.
- "Largest error found" in section 3.3 is a maximum over a finite grid of
  subjects, requests and inputs, so it is a lower estimate of the supremum.
- In section 4.1 the decoder that keeps its first answer is one example of a
  continuous decoder. The single reading of Proposition 7 (the sum of the two
  coordinates) is one example of a continuous reading.
- In section 4.2 the two subjects and targets of the noise floor are schematic,
  the saturation example is drawn for a probe at the input 1, the sample
  weights on the grid are arbitrary, and the turning probe keeps the length of
  the paper's probe `(1, 1)`. The bars of the two-stage bound are schematic.
- In section 4.3 the grid of subject weights and the three features are
  schematic. The constant `Lambda` is drawn for two features whose readings at
  two probes form the matrix with rows `(1, c)` and `(c, 1)`, an example chosen
  for the film. The line of fits is one linear measurement of two weights.
- In section 4.4 the slope family is the example of Appendix B, the subspace
  floor is drawn for `N = 2` and `K = 1`, and the gate count is shown for four
  blocks.

Theorem 1 and Corollary 2 are shown as existence statements: the film says that
they give neither the weights of the decoder nor a rate, and that the explicit
construction with its constants is Theorem 2, proved for two specified
families. Corollary 3 is stated with its conditions: tanh with both weights
positive, SiLU and GELU with neither weight zero. The film makes no empirical
claim about large models, and says so in section 5.

## Rendering

Rendering runs on Modal (CPU only). Run these from this directory.

```bash
# numeric self-check of the maths behind the film
modal run render_app.py --selfcheck

# silent low-resolution preview of one part, with contact sheets in out/sheets/
modal run render_app.py --parts paper1_2a_fibers --quality l --no-speech

# the film at 1080p: records the narration, renders the eleven parts in parallel,
# joins them, and compares a Whisper transcript of the result with the script
modal run render_app.py --quality h --fetch --check

# after a change to sections 3.1 and 4.2: record their new lines, render those two
# parts only and join the film again from the parts already on the volume
modal run render_app.py --sections 3.1,4.2 --quality h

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

Three surnames, Yoneda, Lawvere and Cybenko, are respelled for the voice in
`ORPHEUS_SAY`, and so are SiLU, GELU and DeepONet. The captions keep the usual
spelling. Whisper does not know the surnames, nor Hornik, and writes what it
hears as "Yonada", "LaVere", "Sibenko" and "Hornick". `HEARD_AS` and
`HEARD_LIKE` accept those spellings.

Whisper writes a name the way it expects to see it spelled, so its transcript
cannot say how the name was pronounced. From one reading to the next the voice
said Cybenko with a b or a v, SiLU as "sih-loo", "see-loo" or "sigh-loo", and
GELU with a soft or a hard g. For the words listed in `SOUNDS`, a phoneme
recognizer (`facebook/wav2vec2-lv-60-espeak-cv-ft`, Apache-2.0) therefore
writes each reading out as phonemes, and a reading is kept at once only when
the listed sounds are in it: Cybenko with a b, SiLU as "sih-loo" and GELU as
"jeh-loo" with a soft g, the way the voice says it most often. The report
prints the phonemes of each such piece and names any listed word that still
sounds different after the last reading.

The opening lines and the lines that open a section are spoken by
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
