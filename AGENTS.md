# Working in MUAT

MUAT is the research umbrella for **Meta Universal Approximation Theory**.
Use **Meta Universal Approximation Theorem** for a formal theorem and state
its hypotheses. Keep claims about a particular algorithm tied to its evidence.
A successful experiment alone establishes no theorem.

## Where to work today

Start at the numbered domain for its package, experiments, proofs and results.
Shared dataset generation, harnesses and metrics live in `tooling/`.
The existing CLI is `model_zoo/cli.py`. Historical `experiments/` and
`model_zoo/` paths continue to resolve for existing callers and receipts.

Install the workspace and its three empirical packages from the repository root.

```sh
pnpm install --frozen-lockfile
python -m pip install -r model_zoo/requirements.txt pytest matplotlib modal \
  -e 02_behavioral_fingerprinting/behavioral-fingerprinting \
  -e 03_behavioral_algebra/behavioral-algebra -e 04_weight_decoding/weight-decoding
pnpm check
pnpm lint
```

To enable the optional pre-push check, run `git config core.hooksPath .githooks`.
A release requires a manual workflow dispatch on the matching package version tag,
a protected `pypi` environment with required reviewers, and PyPI Trusted Publishing.

Some tests verify hashes of intermediate manifests and receipts that now
live in Git history. A clean checkout alone lacks these fixtures. Run the
full suite in a temporary directory by extracting those records first, then
overlaying the current commit. Fetch the archive commit first in a shallow
clone. For a historical experiment, replay its original revision separately.

```sh
archive=526bdee691887afca6181b669343749c777db427
study=milestones/06_empirical_and_open_llms
replay=$(mktemp -d)
git archive "$archive" -- "$study/*manifest*.json" "$study/*receipt*.json" | tar -x -C "$replay"
git archive HEAD | tar -x -C "$replay"
(cd "$replay" && PYTHONPATH="$replay:$replay/model_zoo" python -m pytest -q model_zoo)
```

For tests that resolve historical package paths, use the compatibility workspace.
Treat existing files as read-only because they can be hardlinked to the source.

```sh
python -m tooling.prescale_readiness legacy-layout --check-mounts
python -m tooling.prescale_readiness legacy-layout -- python -m pytest -q \
  03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2
```

Add `--output-dir PATH` before `--` to keep the tree. Building it and checking
mounts work in a plain archive. Tests that call Git still need local history.
See [historical studies](tooling/prescale_readiness/EXPERIMENTS.md#historical-study-paths).

Run `pnpm zoo` for the interactive CLI. From `model_zoo/`, a config path
can name a single YAML file or a directory for batch execution.

```sh
python cli.py data run-data-gen --config-path configs/dataset_gen/my_config.yaml
python cli.py experiment classifier train --config configs/classification/my_config.yaml
python cli.py experiment encoder-decoder train --config configs/my_config.yaml
python cli.py experiment representation-engineering --config configs/rep_eng/my_config.yaml
```

## Three-pillar layout

Preserve `docs/` intact. The shared Lean libraries live in the foundations.
Each domain builds against them via a Lake path dependency. Keep the synthetic
model zoo generator, experiment harness and shared metrics private in `tooling/`.

```text
docs/
tooling/
01_foundations/
    human-media/
    A_related_works/
    B_theory/
02_behavioral_fingerprinting/
    behavioral-fingerprinting/
03_behavioral_algebra/
    behavioral-algebra/
04_weight_decoding/
    weight-decoding/
05_papers/
```

Each domain from 02 through 04 contains the following directories alongside
the package shown above. Only `behavioral-fingerprinting`, `behavioral-algebra`
and `weight-decoding` are intended for PyPI. Use the distribution name as its
directory name, without a letter prefix.

| Directory | Contents |
| --- | --- |
| `human-media/` | Concise half-page Markdown sections separated by horizontal rules. Put one polished static SVG or PNG per concept or experiment, its source scripts and a gallery `README.md` in `visualizations/`. Keep video generation code in `videos/`. |
| `A_related_works/` | Papers in PDF form and a `README.md` explaining the field and how the papers relate. |
| `B_theory/` | A standalone Lean 4 package and concise `README.md` explaining the mathematics. Each domain imports the shared Lean package in `01_foundations/B_theory/` through a Lake path dependency. |
| `C_controlled_small_experiments/` | Small tests that isolate one assumption or predicted failure at a time. |
| `D_reproduced_medium_experiments/` | Reproductions of published systems and controlled substitutions using the domain package. |
| `E_empirical_large_experiments/` | Large empirical studies with their protocols, results and limitations. |

Give each distribution a `pyproject.toml`, `CHANGELOG.md`, focused ablation
`configs/` and tests. Install it in editable mode for development. The small,
medium and large experiments must import the same package people will install.
Put LaTeX manuscripts in `05_papers/`. Each paper can draw selectively from
the foundations and any of the three domains.

## Research and writing standards

- Reproduce the published baseline first. Preserve the upstream revision,
  license, data split and checkpoint identities. Keep local changes easy to
  diff. Compare the published result, reproduction, single change and ablations
  side by side with the same training budget and metric.
- Keep probe, fit, validation and held-out data separate. Freeze model selection
  and evaluation rules before scoring. Preserve final preregistrations, receipts,
  reports and results, including null findings.
- Keep modules short and cohesive. Use typed interfaces, focused tests,
  descriptive names and Ruff. Separate model code, evaluation and reporting.
- Write for readers outside the project. Omit internal names, process labels,
  temporary identifiers and revision-specific repair names from public paths,
  code, comments and documentation.
- Preserve Max's writing, notes, diagrams and voice. Limit necessary edits to
  targeted path or status corrections. Keep the entire `docs/` tree intact.
- Keep local state in `.local_agent_state/` and leave runtime registries out of
  Git. Preserve the authoritative local records when changing branches.
- Public releases on PyPI, Hugging Face, X and arXiv require explicit human
  approval. Stage GitHub Actions OIDC Trusted Publishing for a later release
  phase. Never publish automatically on push or merge.
