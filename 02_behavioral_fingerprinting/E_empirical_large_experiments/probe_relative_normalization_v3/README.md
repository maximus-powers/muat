# Relative byte-NLL on eight open-text domains

## Reserved results

**Exploratory post-lockbox diagnostic reuse.** The design followed the
[2B results](../probe_multichannel_joint_v2/README.md) on these same four
families. This provides no independent cohort confirmation. Development
used the 11 of 12 families with verified targets. Both cohorts selected
`ScaleNormalizedNLLOnly-OpenRidge` before the [single evaluation](reserved_results.json).

The selected ridge scored **0.927344 full and 0.860239 parent-deduplicated**.
Raw NLL ridge scored 0.918144 and 0.887027. Its higher deduplicated score
rules out a consistent advantage for normalization on these two cohorts.
Even the direct domain contrast beat the development mean in both.
Two families (gemma3_text and lfm2) have only one deduplicated row each.

Each pooled R² uses all eight domains and the cohort's frozen development
mean. In arithmetic, algebra, time, geometry, counting, sequences, units
and programming order, the references rounded to six decimals are

* Full (149 training rows): `[-0.196503, -0.408699, 0.547876, -0.250868, -0.100652, -0.328987, 0.665549, 0.072284]`.
* Deduplicated (92 training rows): `[-0.163622, -0.353860, 0.444940, -0.203444, -0.080552, -0.284971, 0.588609, 0.052900]`.

Family macro R² averages the four family scores equally. Rep. R² uses
the 19 eligible 2B parent representatives with each cohort's own fit and
reference. MAE and RMSE pool all entries. Cosine averages row cosines.
The last three columns are secondary diagnostics on the stored predictions.
Trim 1 and Trim 2 omit the largest one or two observation SDs in order
(223 then 165 full, 223 then 81 deduplicated). Standardized R² uses all
rows, independently centered and scaled to unit population SD for truth
and prediction, with zero reference. No reserved row hit the scale floor.
No secondary summary changed a fit or the selected arm.

### Full cohort, 35 rows

| Arm | Pooled R² | Family macro R² | Rep. R² | MAE | RMSE | Cosine | Trim 1 R² | Trim 2 R² | Standardized R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repro2B-OpenRelative | 0.784851 | 0.764082 | 0.754129 | 0.116159 | 0.164841 | 0.502739 | 0.808504 | 0.818053 | 0.005478 |
| Repro2B-CombinedRelative | -0.993794 | -0.332400 | -2.481468 | 0.264381 | 0.501805 | 0.463144 | -1.084576 | -1.142645 | -0.073712 |
| Repro2B-MaskOnly | -0.081904 | -0.078173 | -0.081916 | 0.318513 | 0.369649 | 0.385404 | -0.086055 | -0.086737 | -0.229193 |
| RowCentered-UncenteredSelectedOpen | 0.842162 | 0.824230 | 0.827859 | 0.103180 | 0.141189 | 0.502708 | 0.858490 | 0.865328 | 0.005416 |
| DirectDomainContrast | 0.856750 | 0.817764 | 0.804093 | 0.095242 | 0.134506 | 0.526876 | 0.899288 | 0.901483 | 0.053751 |
| RawNLLOnly-OpenRidge | 0.918144 | 0.895490 | 0.896435 | 0.065848 | 0.101676 | 0.805141 | 0.943319 | 0.954347 | 0.610283 |
| ScaleNormalizedNLLOnly-OpenRidge | 0.927344 | 0.907902 | 0.905628 | 0.063790 | 0.095793 | 0.806347 | 0.949371 | 0.952705 | 0.612695 |
| LogCenteredNLLOnly-OpenRidge | -4.913909 | -4.261276 | -2.729891 | 0.608659 | 0.864236 | 0.274694 | -5.335266 | -5.391074 | -0.450611 |
| NestedOOF-3ChannelStack | 0.919268 | 0.899663 | 0.895731 | 0.068666 | 0.100976 | 0.806347 | 0.941353 | 0.943579 | 0.612695 |

### Parent-deduplicated cohort, 19 rows

| Arm | Pooled R² | Family macro R² | Rep. R² | MAE | RMSE | Cosine | Trim 1 R² | Trim 2 R² | Standardized R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repro2B-OpenRelative | 0.639705 | 0.616240 | 0.639705 | 0.126139 | 0.179548 | 0.529820 | 0.691410 | 0.764364 | 0.059640 |
| Repro2B-CombinedRelative | -3.046382 | -0.883427 | -3.046382 | 0.316355 | 0.601706 | 0.391722 | -3.699620 | -3.173455 | -0.216555 |
| Repro2B-MaskOnly | -0.073112 | -0.074850 | -0.073112 | 0.257859 | 0.309865 | 0.477268 | -0.084485 | -0.083896 | -0.045464 |
| RowCentered-UncenteredSelectedOpen | 0.639705 | 0.616240 | 0.639705 | 0.126139 | 0.179548 | 0.529820 | 0.691410 | 0.764364 | 0.059640 |
| DirectDomainContrast | 0.733703 | 0.733172 | 0.733703 | 0.102374 | 0.154360 | 0.533501 | 0.835907 | 0.873913 | 0.067002 |
| RawNLLOnly-OpenRidge | 0.887027 | 0.886274 | 0.887027 | 0.062268 | 0.100540 | 0.831352 | 0.923488 | 0.950280 | 0.662705 |
| ScaleNormalizedNLLOnly-OpenRidge | 0.860239 | 0.842598 | 0.860239 | 0.073112 | 0.111826 | 0.791849 | 0.875408 | 0.930089 | 0.583699 |
| LogCenteredNLLOnly-OpenRidge | -1.259692 | -0.040800 | -1.259692 | 0.314129 | 0.449651 | 0.503165 | -1.616156 | -1.655697 | 0.006330 |
| NestedOOF-3ChannelStack | 0.812741 | 0.764663 | 0.812741 | 0.086114 | 0.129441 | 0.791849 | 0.812343 | 0.886043 | 0.583699 |

### Matched controls

The combined and mask-only controls reproduce the pre-registered 2B
relative results. The open relative and projected open controls were
first evaluated on these reserved profiles in 2C. On the full cohort,
selecting the penalty on relative loss (λ = 1) gave 0.784851, compared
with 0.842162 after selecting on uncentered loss (λ = 0.001). On the
deduplicated cohort both selected λ = 1.0. With ridge smoother H and
row-centering matrix C, `(H Y) C = H (Y C)`. The largest absolute
prediction difference was 2.57 × 10⁻¹³. Pooled R², macro R², MAE, RMSE
and cosine agreed within 5 × 10⁻¹⁴.

The final full-development `NestedOOF-3ChannelStack` weights were
`[1.24285, 0, 0]` full and `[1.33244, 0, 0]` deduplicated. Its reserved
predictions use normalized open-text byte-NLL alone. Relational and
trajectory channels both received zero weight.

## Development results and development-only permutation tests

The primary score pools squared errors across all eight domains and all
eligible rows. Each leave-one-family-out fold uses its own training mean
as the reference. Both cohorts selected the normalized byte-NLL ridge.

| Arm | Full R² | Full MAE | Dev p, 111 parents | Deduplicated R² | Deduplicated MAE | Dev p, 92 parents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repro2B-OpenRelative | -0.928254 | 0.462583 | 0.302697 | -2.225849 | 0.490685 | 0.336663 |
| Repro2B-CombinedRelative | 0.009818 | 0.674367 | 0.006993 | 0.091365 | 0.557359 | 0.000999 |
| Repro2B-MaskOnly | 0.000845 | 0.648197 | 0.247752 | 0.000238 | 0.468697 | 0.282717 |
| RowCentered-UncenteredSelectedOpen | -0.955884 | 0.471677 | 0.294705 | -1.528933 | 0.416956 | 0.286713 |
| DirectDomainContrast | 0.653738 | 0.261277 | 0.004995 | 0.645252 | 0.242457 | 0.006993 |
| RawNLLOnly-OpenRidge | 0.110193 | 0.368285 | 0.005994 | 0.140141 | 0.316580 | 0.002997 |
| ScaleNormalizedNLLOnly-OpenRidge | **0.913206** | 0.151198 | 0.000999 | **0.851182** | 0.150320 | 0.000999 |
| LogCenteredNLLOnly-OpenRidge | -0.034741 | 0.765626 | 0.805195 | -0.017786 | 0.514965 | 0.700300 |
| NestedOOF-3ChannelStack | 0.334431 | 0.311170 | 0.000999 | 0.457714 | 0.247852 | 0.000999 |

The scores use 149 and 92 rows. All p-values are development-only,
using 111 or 92 parent representatives. No reserved permutation test was
run for 2C. The normalized ridge scored 0.877961 on the 111
representatives. Each of 1,000 draws shuffled intact raw domain vectors
within frozen parameter-count terciles, then centered them and applied
the receiving checkpoint's observation scale. Every draw repeated penalty
selection and stacking. The one-sided p-value is (1 + exceedances) / 1,001.
The best of the five candidates also had zero exceedances in each cohort.
These tests depend on exchangeability within strata and do not account for
design choices made after the previous study.

## Error concentration

The gpt2 fold contributed 18,969.04 of 18,990.82 full-development SSE
(99.8853%) for open/ridge. Rows 183 and 185 share the parent
`ytu-ce-cosmos/turkish-gpt2` and contributed 9,541.60 and 9,420.34.
Their observation item SDs were 59.79 and 59.40 byte-NLL. Target item SDs
were 44.27 and 44.02, and target domain mean SDs were 24.53 and 24.38.
Deduplication retained row 183. The gpt2 share was then 99.8855%.
The error ledger reports every checkpoint, parent and family.

In the earlier full-development uncentered evaluation, MaskOnly had RMSE
27.0454 and open/ridge had 7.4121. The relative MAE lead of 0.4626 for
open/ridge applied only to full development.

## Frozen choices

Both archive schemas store 96 observations with three columns each, giving
288 open features before availability indicators. Column zero is byte-NLL.
The other columns are entropy and logit gap. Each domain contributes 12
observations and four target texts. Each target is the mean byte-NLL of its
four texts, centered across the eight equally weighted domains.

The direct contrast centers the means of available domains and assigns
zero deviation to empty domains. A missing or constant row gives zero.
The three NLL-only ridges use the same 96 positions. Raw retains the
original values, log centers log(x + 0.0001) on valid positions, and the
normalized arm centers and divides by the larger of the valid population
SD and 0.001. Fewer than two observations give SD zero. Each fold fits
imputation, variable availability indicators and column standardization
on its training split. No development row reached the scale floor.

The normalized ridge divides relative training targets by each checkpoint's
observation scale, then rescales and centers predictions. Multiplying all
byte-NLLs by a common positive constant rescales predictions when both
scales stay above the floor. Constant residual variance in normalized units
remains an empirical hypothesis. The secondary summaries remove the top
one or two observation SDs from scoring only, or standardize each target
and prediction row separately. Neither affects selection.

At fixed design, split and penalty, left multiplication by the ridge
smoother commutes with right multiplication by the centering matrix.
Only the inner loss changes between the two open controls. The final
uncentered and relative penalties were 0.001 and 1 on full development,
and 1 and 1 after deduplication. Individual outer folds can still select
different penalties.

Stacking uses three nonnegative scalar coefficients with ridge penalty
0.001 and no intercept. Every outer training family receives predictions
from models that excluded it during fitting and penalty selection.
The bases are normalized NLL, internal relational features and trajectory
features. Final weights use development family-out-of-fold predictions.
Only predictor-dependent operators are shared across draws.

The lead rule orders the five candidates by pooled R², macro-family R²,
lower MAE, fewer fitted scalar parameters and listed order. Compare the
winner, normalized ridge and uncentered-selected control to combined and
open relative ridge, counting duplicate arms once.

## Reproducibility

The development analyzer uses the pinned 2B metadata and allowlisted local
archives. It refuses to overwrite a freeze. The manifest binds the Python
sources, error ledger, split indices, fitted dual coefficients, training
design digests, stack weights and all development summaries. The scorer
requires explicit confirmation and the manifest digest. It consumes its
single attempt before any reserved read, even if scoring later fails.
The [start receipt](unseal_2c_start_receipt.json) and results preserve
that attempt. The scorer records predictions and pooled and family
metrics. The representative and trimmed summaries above use the same
predictions with verified targets, parent indices and observation SDs.
For these nonconstant centered rows, standardized R² equals twice the
mean cosine minus one.

Verify `SHA256SUMS` and run `pytest -q test_scored_2c_receipts.txt` here.
The frozen test `test_freeze_binds_only_closed_development` requires a
pre-start tree. Run it in an archive of `c65bbcd1`. In the scored tree use
`pytest -q -k "not test_freeze_binds_only_closed_development"` and retain
the start receipt.
