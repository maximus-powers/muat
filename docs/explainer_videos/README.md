# Explainer videos: weight space and activation space

Five short narrated animations (Manim Community) that explain the core
principles behind the Lean development in `milestones/*/lean` and
`lean_extensions/`. Each scene names the Lean theorem it illustrates in the
bottom-left corner of the frame.

| # | Scene file | Principle | Lean theorems shown |
|---|---|---|---|
| 1 | `scenes/ep1_many_weights.py` | Many weights compute one function; a probe signature is constant on gauge orbits and across architectures; behavior never determines the weight file. | `probe_gauge_and_cross_arch_invariant`, `balanced_relu_gauge_invariance_vs_raw_weight_fragility`, `dual_mode_and_ordered_history` |
| 2 | `scenes/ep2_midpoint_trap.py` | The weight-space average of a network and its neuron-swapped twin is a different function; canonical ordering needs a global assignment margin; no continuous ordering exists. | `witness2_s2_collapse_and_gap4_lift`, `pairwise_anchor_margin_refuted_d3`, `voronoi_lap_uniqueness`, `no_continuous_s2_quotient_section_2d` |
| 3 | `scenes/ep3_probes.py` | What a finite probe set can pin down: the spike counterexample, the `eps + 2Lh` bound, counting collisions, the half-fiber-width floor, and a family where two probes are exact coordinates. | `drop_smoothness_spike_counterexample`, `lipschitz_fill_distance_bound`, `collinear_probe_collision`, `probe_lower_bound_collision`, `fiber_radius_pointwise_lower_bound`, `fiber_radius_extremum`, `two_ray_exact_geometry`, `one_scalar_square_lower_bound` |
| 4 | `scenes/ep4_edits_dont_add.py` | A raw weight edit damages protected behavior; the correct edit is a curve in weight space; summed task vectors lose interactions; edit order matters; shifts add in behavior coordinates. | `two_ray_single_subject_edit`, `bilinear_dense_single_subject_edit`, `axis_only_interaction_non_identifiability`, `dual_mode_and_ordered_history` |
| 5 | `scenes/ep5_network_writes_network.py` | A ReLU network can compute the nonlinear decode with error `1/(4m^2)` per spline; the end-to-end probe, edit, decode bound; the discrete and width floors. | `relu_spline_circuit_accuracy`, `muat_dual_witness_synthesis`, `discrete_quantized_target_floor`, `witness2_width_one_capacity_floor`, `muat_boundary_taxonomy` |

The videos simplify presentation, never the statements: where a scene shows a
slice or a special case of a theorem (for example the `X = 0` slice of the
dense bilinear witness in episode 2), the frame says so.

## Rendering

Rendering runs on Modal (CPU only). Nothing is rendered on the orchestration
host.

```bash
cd docs/explainer_videos

# low-resolution preview of one episode, with contact sheets in out/sheets/
modal run render_app.py --episodes ep1_many_weights --quality l

# final 1080p30 renders of every episode, downloaded to out/
modal run render_app.py --episodes all --quality h --fetch --check
```

Outputs are also written to the Modal Volume `zeno-explainer-videos` under
`/out/<quality>/<episode>.mp4`, with an `.srt` subtitle file next to each.

- `--check` transcribes the finished audio with Whisper and prints every
  place where the transcript differs from the script. Use it after changing
  narration text.
- `--voice` selects the Kokoro voice (default `af_heart`).
- `--frames 12.5,40` also saves full-resolution stills at those timestamps.

## How the pieces fit

- `scenes/common.py` holds the shared palette, the `NarratedScene` base class
  and small layout helpers. A scene writes its narration inline:

  ```python
  with self.voice("Slide along it, and the function does not change.") as v:
      self.play(...)          # animations run while the line is spoken
      v.until(0.6)            # hold until 60% of the line has been said
  ```

  The block lasts at least as long as the spoken line, so pacing follows the
  narration.
- Narration is synthesized inside the container with the open-source Kokoro
  model. No text is sent to an external speech service. Audio is cached on the
  Modal Volume by a hash of voice and text.
- `render_app.py` builds the image (Manim, LaTeX, ffmpeg, Kokoro, Whisper),
  renders each episode in its own container, mixes the narration track and
  muxes it into the video.

One colour means one thing in every episode: blue for weights, yellow for
signatures and probes, green for preserved or proven, red for broken or
impossible, orange for the requested edit.

## Lint

```bash
ruff check docs/explainer_videos
```
