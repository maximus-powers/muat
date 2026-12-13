# A Meta Universal Approximation Theorem: the film

A silent animation of [Paper 1](../../../../05_papers/paper1_muat/main.tex), built
with Manim Community. It has no narration and no audio track. Short captions carry
the argument, and each one stays on screen long enough to read.

| Part | Scene file | Covers |
|---|---|---|
| 1 | `scenes/paper1_1_question.py` | Classical uniform approximation, the same question one level higher, and why the decoder observes the function instead of the weights (sections 1 and 2). |
| 2 | `scenes/paper1_2_families.py` | The two families: one ReLU unit watched along two rays, and the bilinear coefficient. Two evaluations recover the parameters. The edit needs a quotient in one family and a product in the other (section 2). |
| 3 | `scenes/paper1_3_bending.py` | The hinge form of a linear interpolant, the splines `S_m` and `R_m`, the product `M_m`, Lemma 1 with the cell argument of its proof, and the two decoders (section 3). |
| 4 | `scenes/paper1_4_theorem.py` | Theorem 2 run on a subject and a request, the worst case against both bounds as the mesh is refined, the role of the observation error, the full statement, and Corollary 3 with its order of choice (section 3). |
| 5 | `scenes/paper1_5_necessity.py` | Section 4: one scalar reading, an erased second reading, a copy with a corrupted first reading, the unknown interaction sign, the one-unit and discrete-weight receiving networks, and the limits of the parameter ranges. |
| 6 | `scenes/paper1_6_close.py` | Summary and the note on the Lean formalization (appendix). |

## What is computed and what is illustration

Every curve, weight and error on screen is computed from the formulas of the
paper by the functions at the top of `scenes/paper1_kit.py`.
`scenes/paper1_check.py` tests those functions against the paper: Lemma 1,
both bounds of Theorem 2 with and without observation error, the exact match
on the first ray, the protected inputs, the copy bound, and each
counterexample of section 4.

Four things on screen are illustrations and not statements of the paper:

- The fit in the classical recap of part 1 is a least-squares fit of logistic
  units to an arbitrary curve, computed in the scene file.
- The network cards in part 1 are schematic.
- The scalar reading in part 5 is one example of a continuous function. The
  argument drawn with it is the one in the proof of Proposition 4.
- "Worst case found" in part 4 is a maximum over a finite grid of subjects,
  requests and inputs, so it is a lower estimate of the supremum. The grids
  are described in `ray_worst_error` and `bil_worst_error`.

The film shows the statements of the paper and the ideas of their proofs. It
does not show the related-work discussion of section 5.

## Rendering

Rendering runs on Modal (CPU only). Run these from this directory.

```bash
# numeric self-check of the maths behind the film
modal run render_app.py --selfcheck

# low-resolution preview of one part, with contact sheets in out/sheets/
modal run render_app.py --parts paper1_3_bending --quality l

# the film at 1080p: renders the six parts in parallel, then joins them
modal run render_app.py --quality h --fetch
```

Outputs are written to the Modal Volume `paper1-film` under `/out/<quality>/`:
one MP4 per part, the joined `paper1.mp4`, and `paper1_chapters.txt` with the
start time of each part. With `--fetch` the joined film is also copied to
`out/`. Rendered video is not kept in Git.

## How the pieces fit

- `scenes/paper1_kit.py` holds the maths of the paper, the `SilentScene` base
  class and the drawing helpers. A scene paces itself with captions:

  ```python
  self.cap("Fix a function $f$ and a tolerance $\\epsilon$.")
  self.play(...)      # animations run under the caption
  self.cap("Then choose the weights of a network.")   # waits, then replaces it
  ```

  A caption stays up for about one second plus a third of a second per word,
  and at least 0.9 seconds after the last animation under it.
- A contact sheet with the settled frame of every caption is written next to
  the render, for checking layout without watching the video.

One colour means one thing throughout: yellow for evaluations of the subject,
orange for the request and the edited target, blue for the decoder's weights
and the network they define, green for what must be preserved, red for error.

## Lint

```bash
ruff check .
```
