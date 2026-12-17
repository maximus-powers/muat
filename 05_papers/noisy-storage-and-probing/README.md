# Metric Entropy, Adaptive Probing, and Working-Memory Schedules for Stored Behavioral Fingerprints

Companion paper draft spun out from [`../behavioral-fingerprint-v1/`](../behavioral-fingerprint-v1/), connecting fingerprint quantization, sequential probing, and constant-memory streaming replay to [`02_behavioral_fingerprinting`](../../02_behavioral_fingerprinting/) and [`04_weight_editing`](../../04_weight_editing/).

## Included proofs and outlined empirical sections

- **Section 2:** Doubling-space noisy fingerprint length $a \le m_X(\varepsilon) \le a + O_{D,q}(\log(2+a))$ via staggered-blank Lipschitz coding and the Lovász local lemma.
- **Section 3:** O-minimal cell decomposition and Pila–Wilkie parametrization showing maximum local Jacobian response rank $d$ governs noisy storage scaling $d \log_q(1/\varepsilon)$ on ReLU and analytic weight boxes.
- **Section 4:** McEliece–Posner batch storage rate $-\log_q v$ for output models requested after storage using $O(b)$ continuous senders without transmitted indices, plus a finite two-stage Lipschitz net certificate.
- **Section 5:** Sequential versus simultaneous binary prefix-tree probe rounds ($2^d$ unresolved words, $1 - 2^{-d}$ total variation, and $1 - (1-\epsilon)^h$ continuation coupling).
- **Section 6:** $O(P + A + M)$ streaming branch evaluation and $O(P + M + A \log(1+L))$ Revolve bisection backpropagation for chunked weight generators.
- **Section 1.6 (Domain outline):** Quantized atlas retrieval, adaptive continuation probing, and chunked multi-block peak-VRAM profiling.
