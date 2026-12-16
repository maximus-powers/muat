# Can the next block fix the right mistake?

Suppose two classifiers give the same answers to every probe. On a new image one favors a fox and the other a dog. A generator given only those shared answers has no way to tell which preference to copy. A better probe could reveal it. Running the receiver for another hundred steps cannot reveal which subject supplied the answers.

This is the observation problem in [The Behavioral Fingerprint](../../05_papers/paper1_muat/main.pdf#page=13). [Fingerprinting](../../02_behavioral_fingerprinting/A_related_works/README.md) asks what to measure. [Decoding](../../03_weight_decoding/A_related_works/README.md) asks how to turn those measurements into a model. [Editing](../../04_weight_editing/A_related_works/README.md) asks which other answers must stay fixed.

---

## Read the receiver after each block

Now suppose the probe panel includes a picture on which the subjects disagree. After the first block, the receiver still favors the dog. The generator can inspect the weights already written, the gap between requested and current scores, and the receiver's hidden state on a few anchor images. It writes a correction into the same residual stream. The output head can read the result immediately.

During training, grade each prefix on fresh fit images using the subject's scores. Keep the probes, fit images, validation images and final test images separate. At each depth give a parallel generator the same parameter budget to write every block in one pass. If it matches the sequential generator, the experiment gives little reason to pay for feedback.

A candidate search gets more chances to fit the panel. Give greedy decoding the same compute to go deeper. Choose a stopping depth on validation, then try the frozen receiver on unseen images. The shortest prefix meeting a fidelity threshold may still be unusually sensitive to small input changes. Show both measurements.

---

## Tell imitation from task accuracy

Screen each subject for competence before comparing copies. Two competent siblings can earn the same accuracy while missing different examples. For example, a receiver that multiplies every score by two can preserve the shape of a profile while distorting its scale. Standardize each model's row across examples. For a standardized subject row $s$ and receiver row $y$, report $R^2=1-\|s-y\|^2/\|s\|^2$ alongside raw error. A constant row has no standardized profile. Exchange the siblings' fingerprints and look specifically at their disagreements. Does the receiver's preference switch with the fingerprint?

For a **Super-Subject**, ask whether one exported model retains different specialists' strengths. Compare it task by task with the best single subject, a compatible weight merge and an ensemble that combines all their logits on common outcomes. Count how many models must run at inference.

For a **cross-scale prediction**, first sharpen the larger subject's probabilities with a validation-fitted temperature. If that explains the observed improvement, the evidence supports a change in confidence. A reversal in the order of two outcomes needs another explanation.

See the [seven controls](../README.md#seven-controls-for-a-refinement-claim), [prior work](../A_related_works/README.md) and [figure guide](visualizations/README.md).
