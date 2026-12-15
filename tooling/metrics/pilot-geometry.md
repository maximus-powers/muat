# What can the proposed design do?

This is a mathematical audit of two subproblems from the [Yoneda pilot](https://github.com/maximus-powers/muat/tree/ad3b22506638a1ba08af1069ec65a0b21d0cace8/spaces/yoneda_pilot). It uses existing support features and saved edit factors. No query score, held-out label or optimizer run enters the calculations. The continuous mixture problem and tolerance below are retrospective illustrations. The pilot's registered retrieval and editing objectives remain unchanged.

## 1. A dimension decision for the vision bridge

The [registered split](https://github.com/maximus-powers/muat/blob/ad3b22506638a1ba08af1069ec65a0b21d0cace8/spaces/yoneda_pilot/preregistration.json) supplies 32 vision support rows. Let $X$ be their 32 by 768 matrix and $Y$ the corresponding 32 by 1024 text matrix. Ask for a rule that takes $X^T p$ to $Y^T p$ for **all probability vectors** $p$ on the support set. Measure worst Euclidean error in the original text feature units before normalization. A code is the only route from the reading to the output. The fixed support matrices and the means are available to the designer.

**The minimum worst error with 30 continuous coordinates lies in (0.915163, 0.915164]. With 31 coordinates it is zero.** The proposed regularized rule is also accurate enough to separate these dimensions. Any tolerance from 0.144793 through 0.915163 works for this comparison. The original illustrative threshold of 0.145 has no special practical status.

| Question | Answer | Reason |
| --- | --- | --- |
| Can the mixtures be recovered exactly? | Yes, even from the first 31 scalar vision coordinates. | The 31 source differences relative to row zero have a nonsingular minor on those columns. Invert it, then apply the target differences. |
| How many independent scalar readings are necessary? | 31 for linear probes, also 31 for a continuous measurement map into Euclidean space. | The 31 target differences are independent. A smaller code identifies antipodal points of an inscribed ball. |
| Can a nonlinear hypernetwork match the regularized rule with 30 coordinates? | No. The smallest possible error exceeds 0.915163. | The disjoint mixtures and matching affine construction in [Paper 1, Section 5](../../05_papers/paper1_muat/main.pdf) give the exact value. |
| What happens with the proposed regularized affine map? | Its worst error lies in (0.144792, 0.144793], at support index 25. | The residual on any mixture is a convex combination of the vertex residuals. The centered map factors through 31 coordinates. |

One row of model responses can contain many scalar coordinates. This calculation does **not** say that 31 images, prompts or forward passes suffice to fingerprint an unseen model. It counts independent measurements of an already specified feature vector. For the 32 isolated pairs alone, one separating scalar and an unconstrained continuous interpolant could suffice. Requiring all mixtures changes the answer.

### Calculation from the design matrices

Put $C=I-\mathbf 1\mathbf 1^T/32$, $G=CXX^T C$ and $K=CYY^T C$. Write $Q$ for any orthonormal basis matrix of the zero-sum subspace. On this subspace a unit vector in the one-norm represents the half-difference of two disjoint probability vectors. The sharper dimension bound $\sigma_{31}(Y^TQ)/\sqrt{32}$ lies in (0.812999, 0.813000]. For a threshold $t$ the script tests positive definiteness of $K-32t^2 C$ on a complement of the constant direction. Both terms annihilate the constant vector, so deleting the last row and column suffices.

We can solve the problem exactly. The source differences have full rank, so the readings identify the proportions. With one coordinate missing, Corollary 3, *One coordinate short*, gives the optimum $e$. Its reciprocal has a convenient finite form,

$$
e^{-2}
=\max_{\mathbf1^Tz=0,\ z\ne0}\frac{\|z\|_1^2}{z^T K z}
=\max_{s\in\{-1,1\}^{32}}s^T K^\dagger s .
$$

Indeed $\|z\|_1=\max_s s^Tz$, and for fixed signs the squared quotient with numerator $(s^Tz)^2$ is maximized along $K^\dagger s$ whenever the centered sign vector is nonzero. The script computes $K^\dagger=(K+I-C)^{-1}-(I-C)$ exactly. It clears denominators, fixes one sign by symmetry, and maximizes the resulting integer quadratic form by branch and bound. At every split the best possible contribution among the remaining indices is already known from a smaller problem. The sum of absolute cross terms grouped by remaining index bounds the interaction with the assigned signs. The calculation is exponential in the worst case.

The [proposed bridge](https://github.com/maximus-powers/muat/blob/ad3b22506638a1ba08af1069ec65a0b21d0cace8/spaces/yoneda_pilot/bridges.py#L10-L29) shrinks each left singular component of the centered support predictions by $s_i^2/(s_i^2+\lambda)$, where $s_i$ are the singular values of the centered source, with $\lambda=\operatorname{tr}(G)/3200$. Restore the target mean. Put $D=\lambda(G+\lambda I)^{-1}$. The exact squared error of this rule on the whole mixture family is

$$
\max_i (DKD^T)_{ii}.
$$

This uses the proposed formula in real arithmetic with regularization coefficient $1/100$. Floating-point execution, normalization, retrieval against distractors and inputs beyond the convex hull each require their own analysis. The result is available as soon as the paired features and regularization are specified, before fitting the map. The unregularized affine inverse attains zero here. Its sensitivity is a separate question.

## 2. Can the stored edit be compressed?

In the [joint solve](https://github.com/maximus-powers/muat/blob/ad3b22506638a1ba08af1069ec65a0b21d0cace8/spaces/yoneda_pilot/routed.py#L154-L191), let $Z$ be the eight projected keys and $W$ the eight value rows. The stored linear overlay is $Z^T W$. Both factors have row rank eight in all three saved designs. Therefore the product has rank exactly eight. Eight factors reproduce it. Seven incur the following best possible Euclidean operator errors over the full unit ball of keys.

| Saved overlay | Certified interval for the eighth singular value |
| --- | --- |
| SmolLM2 | (0.192182, 0.192183] |
| OLMoE | (0.424929, 0.424930] |
| Qwen | (1.857218, 1.857219] |

The check uses $WW^T-t^2(ZZ^T)^{-1}\succ0$, equivalent to $\sigma_8(Z^TW)>t$. It concerns compression of the stored map. It does not prove eight factors necessary for the eight token edits, preservation under finite precision or paraphrase success.

For a future design, let $D$ contain desired residual rows and $Z$ contain the edit keys after exact projection away from protected directions. An unrestricted linear edit satisfying $ZU=D$ exists exactly when $\ker Z^T\subseteq\ker D^T$. It can be chosen with rank $\operatorname{rank}D$ by taking $U=Z^\dagger D$, whose columns belong to the protected subspace's orthogonal complement. No smaller rank can realize $D$. Regularization can trade exact interpolation for reduced sensitivity.

## 3. How to use this on a larger study

A 128-dimensional code can index arbitrarily many distinct finite cases if the readings separate them and arbitrarily steep interpolation is allowed. If the study instead requires reconstruction of **all mixtures** of 130 affinely independent target vectors through that one continuous code, 128 coordinates cannot suffice. This gives a concrete way to audit a larger model collection without guessing capacity from the checkpoint count.

1. Fix the request, admissible mixtures or other task domain, feature units, error metric, uncertainty and any side inputs. Determine whether the model gets information outside the code.
2. Use design inputs only. For a finite catalog use the [panel check](README.md) to find missing distinctions. For a linear family compare the observation kernel, output span and singular values with the tolerance. For an affine mixture rule, evaluate every vertex residual.
3. Report a lower bound and a feasible construction under the **same** assumptions. If the tolerance lies between them, leave feasibility open. If a bridge only needs correct retrieval, state a margin condition on candidate similarities before interpreting feature error as a retrieval guarantee.

## Reproduction

With read access to the private pilot artifacts mounted at `/pilot`, run `python -m tooling.metrics.pilot_geometry /pilot` from the repository root with NumPy, SymPy and safetensors installed. The [script](pilot_geometry.py) checks the support indices and SHA-256 digests, uses only the first 32 vision and text rows, and reads the three saved overlays. It computes nonzero minors modulo $2^{31}-1$ directly from the stored binary rationals. A nonzero residue proves a nonzero minor over the rationals. Numerical estimates propose endpoints. Exact rational comparisons verify each reported interval for the regularized rule, the dimension calculation and the three compression errors. Other singular values and the condition number printed by the script are numerical diagnostics. No private matrices are included in the repository.
