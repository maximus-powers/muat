# Scaled Behavioral Hypernetworks and Closed-Form Latent Weight Algebra

## 1. Objective and Barrier Sizing Principle

This study evaluates whether scaling behavioral probe bandwidth, structured latent sheet dimensionality, and internal hypernetwork capacity removes the representation bottlenecks exposed in constrained weight-emission baselines without relying on external donor circuit banks, post-emission gradient polish, or test-time evaluation search.

Sizing is governed quantitatively by the three-term Behavioral Fingerprint approximation barrier:

```text
Error = max(
    ||B|_{ker S_P}||_op,        # Term 1: Probe bandwidth |P| x k
    ||(I - Pi_V) B||_op,        # Term 2: Hypernetwork output span dim(V) and |phi|
    sigma_{d_Z + 1}(B)          # Term 3: Structured latent sheet dimension d_Z = M x d_z
)
```

Before training any generative model emitter, `calculate_information_requirements.py` measures all three terms empirically across real multi-domain Transformer checkpoints and planted novel-fact specialists, producing `evidence/sizing_receipt.json` (`|P|*`, `d_Z* = M x d_z`, `r_eff*`, `|phi|*`, and `N_models*`).

## 2. Four Purity Constraints (Enforced by Locked External Verifier)

1. **Unconstrained Expressive Hypernetwork Capacity (`|phi| >= |W|`):** No 16-template rank caps or artificial hypernetwork compression bottlenecks. Output emission heads preserve `>= 95%-99%` of empirical layer spectral energy.
2. **Zero External Donor or Specialist Circuit Banks at Emission Time:** Subject checkpoints exist solely during meta-training of `(E_psi, H_phi)`. Verification executes `W = print_model(hypernet_ckpt, Z)` in an isolated directory with zero donor checkpoints mounted or readable.
3. **Zero Post-Emission Gradient Steps (`torch.inference_mode()` Enforced):** Zero post-print fine-tuning, zero functional KL polish, and zero post-print logit temperature calibration. Emitted weights are evaluated cold from a single deterministic forward pass.
4. **Closed-Form Latent Behavioral Algebra Only (Zero Test-Time Evaluation Search):** Target coordinates `Z*` are computed once in latent space prior to weight emission:
   - Unseen checkpoint & planted novel-fact reconstruction: `Z = E_psi(S_P(M_unseen))` -> `W = H_phi(Z)`.
   - Zero-shot skill & fact composition: `Z_{A+B} = Z_base + (Z_A - Z_base) + (Z_B - Z_base)` -> `W = H_phi(Z_{A+B})`.
   - Cold frontier secant extrapolation: `Z(gamma) = Z_{tier_T} + gamma * (Z_{tier_T} - Z_{tier_{T-1}})` for preregistered `gamma in {1.25, 1.50, 2.00}` -> `W = H_phi(Z(gamma))`.
   - Multi-resolution depth emission from identical `Z*`: `W_{1:K} = H_phi(Z*, K)` across `K in {4, 8, 12, 16, 24}`.

## 3. Data Separation

Probe inputs `P`, meta-training unlabeled rollout sequences `X_train` (`X_train intersect P = empty`), Stage-1 development evaluation suites, and single-use Stage-2 upstream `lm_eval` confirmation splits remain strictly disjoint.
