# Relative byte-NLL on eight open-text domains

This is exploratory post-lockbox diagnostic reuse. The design followed the
results at `0858d11e`. It supplies no independent cohort confirmation. The
development pass used 11 of 12 development families with verified targets.
All four reserved families remained closed, including 35 eligible full rows
and 19 eligible parent-deduplicated rows.

## Development results

The primary score pools squared errors across all eight domains and all
eligible rows. Each leave-one-family-out fold uses its own training mean
as the reference. Both cohorts selected the normalized byte-NLL ridge.

| Arm | Full R² | Full MAE | p, 111 parents | Deduplicated R² | Deduplicated MAE | p, 92 parents |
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

The scores use 149 and 92 rows. Each p-value uses the corresponding
representatives alone. The normalized ridge scored 0.877961 on the 111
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
All scorer tests use synthetic data.
