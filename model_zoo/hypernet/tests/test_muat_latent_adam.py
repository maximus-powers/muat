"""Unit, invariance, and regression tests for MUAT Latent-Space Adam and model_zoo fixes."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch

MODEL_ZOO_DIR = Path(__file__).resolve().parents[2]
if str(MODEL_ZOO_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_ZOO_DIR))

from dataset_generation.pattern_sampler import PatternSequenceGenerator  # noqa: E402
from encoder_decoder_training.encoder_decoder_model import (  # noqa: E402
    MLPEncoderDecoder,
    TransformerEncoderDecoder,
)
from encoder_decoder_training.neuron_utils import (  # noqa: E402
    extract_architecture_spec,
    extract_neuron_weights_list,
    infer_neurons_from_weights,
)
from encoder_decoder_training.tokenizer import WeightTokenizer  # noqa: E402
from hypernet.muat_latent_adam import (  # noqa: E402
    CANONICAL_5X8_GELU,
    HETEROGENEOUS_ARCHITECTURES,
    CausalLatentSteerer,
    DualConstrainedLatentEditor,
    LatentSpaceAdamOptimizer,
    MultiArchMUATHypernetwork,
    ProbeActivationReBasin,
    UniversalProbeSignatureExtractor,
)
from representation_engineering.dataset_utils import (  # noqa: E402
    RepresentationEngineeringDatasetBuilder,
)
from representation_engineering.model_modifier import ModelModifier  # noqa: E402


class TestMUATLatentAdam(unittest.TestCase):
    """Verify gauge invariance, Re-Basin exactness, cross-arch signatures, and Latent Adam."""

    def setUp(self) -> None:
        torch.manual_seed(202607)
        self.probes = torch.randint(0, 10, (64, 5)).float()
        self.test_inputs = torch.randint(0, 10, (128, 5)).float()
        self.extractor = UniversalProbeSignatureExtractor(
            probe_inputs=self.probes,
            basis_rank=12,
        )

    def test_universal_probe_signature_permutation_invariance_and_cross_arch_dim(self) -> None:
        """Hidden neuron permutations must leave UniversalProbeSignature invariant."""
        expected_dim = self.extractor.signature_dim
        for arch in HETEROGENEOUS_ARCHITECTURES.values():
            w_orig = arch.sample_kaiming_init(num_models=2, seed=11)
            sig_orig = self.extractor.extract(w_orig, arch=arch)
            self.assertEqual(sig_orig.shape, (2, expected_dim))

            layers = arch.unpack_weights(w_orig[0])
            for l_idx in range(len(arch.layer_shapes) - 1):
                width = layers[l_idx][0].shape[0]
                perm = torch.randperm(width)
                layers[l_idx][0] = layers[l_idx][0][perm, :]
                layers[l_idx][1] = layers[l_idx][1][perm]
                layers[l_idx + 1][0] = layers[l_idx + 1][0][:, perm]
            w_perm = arch.pack_weights(layers)

            logits_orig, _ = arch.forward_batch(w_orig[0], self.test_inputs)
            logits_perm, _ = arch.forward_batch(w_perm, self.test_inputs)
            self.assertLess((logits_orig - logits_perm).abs().max().item(), 1e-5)

            sig_perm = self.extractor.extract(w_perm, arch=arch)
            self.assertLess((sig_orig[0] - sig_perm).abs().max().item(), 1e-5)

    def test_probe_activation_rebasin_preserves_exact_function(self) -> None:
        """ProbeActivationReBasin must preserve f_w(x) identically across unseen inputs."""
        for arch in HETEROGENEOUS_ARCHITECTURES.values():
            pool = arch.sample_kaiming_init(num_models=6, seed=29)
            aligned_single = ProbeActivationReBasin.align_to_anchor(
                pool, pool[0], self.probes, arch=arch
            )
            orig_logits, _ = arch.forward_batch(pool, self.test_inputs)
            alig_logits, _ = arch.forward_batch(aligned_single, self.test_inputs)
            self.assertLess((orig_logits - alig_logits).abs().max().item(), 1e-4)

            canonical = ProbeActivationReBasin.canonicalize_pool_unsupervised(
                pool, self.probes, arch=arch, n_medoids=3
            )
            can_logits, _ = arch.forward_batch(canonical, self.test_inputs)
            self.assertLess((orig_logits - can_logits).abs().max().item(), 1e-4)

    def test_latent_space_adam_and_dual_localized_editor_gradients(self) -> None:
        """LatentSpaceAdamOptimizer and DualConstrainedLatentEditor must reduce loss."""
        hypernet = MultiArchMUATHypernetwork(
            signature_dim=self.extractor.signature_dim,
            architectures=HETEROGENEOUS_ARCHITECTURES,
            latent_dim=16,
            encoder_hidden=64,
            decoder_hidden=128,
            num_behaviors=4,
        )
        adam_opt = LatentSpaceAdamOptimizer(hypernet=hypernet, extractor=self.extractor)

        z0 = torch.randn(2, 16)
        sup_x = self.test_inputs[:24]
        sup_y = (sup_x[:, 0] < sup_x[:, 4]).float()
        z_opt, w_opt, hist = adam_opt.optimize_functional(
            z0, sup_x, sup_y, arch_name="3x16_relu", steps=12, lr=0.05
        )
        self.assertEqual(z_opt.shape, (2, 16))
        self.assertEqual(
            w_opt.shape, (2, HETEROGENEOUS_ARCHITECTURES["3x16_relu"].total_params)
        )
        self.assertLess(hist[-1], hist[0])

        # Zero-task-data signature matching
        target_w = CANONICAL_5X8_GELU.sample_kaiming_init(num_models=1, seed=99)[0]
        with torch.no_grad():
            target_sig = self.extractor.extract(target_w, arch=CANONICAL_5X8_GELU)
        _, _, sig_hist = adam_opt.optimize_to_target_signature(
            z0[0], target_sig, arch_name="5x8_gelu", steps=12, lr=0.05
        )
        self.assertLess(sig_hist[-1], sig_hist[0])

        # Whitened causal steering + DualConstrainedLatentEditor
        train_z = torch.randn(24, 16)
        train_y = torch.arange(24) % 4
        steerer = CausalLatentSteerer(train_z, train_y)
        z_steered = steerer.steer(z0, source_label=0, target_label=1, mode="whitened")
        self.assertEqual(z_steered.shape, (2, 16))

        editor = DualConstrainedLatentEditor(hypernet=hypernet, probe_inputs=self.probes)
        w_src = CANONICAL_5X8_GELU.sample_kaiming_init(num_models=2, seed=77)
        res = editor.edit_behavior_localized(
            w_source=w_src,
            z_target_init=z_steered,
            target_support_inputs=self.test_inputs[:16],
            target_support_labels=torch.cat([torch.ones(8), torch.zeros(8)]),
            conflict_support_inputs=self.test_inputs[16:32],
            conflict_support_labels=torch.zeros(16),
            compatible_support_inputs=self.test_inputs[32:64],
            steps=10,
        )
        self.assertEqual(res["edited_weights"].shape, w_src.shape)


class TestModelZooBugfixRegressions(unittest.TestCase):
    """Regression tests for numerical layer sorting, neuron padding, and pattern sampler."""

    def test_numerical_layer_sorting_and_variable_width_detokenization(self) -> None:
        """6-layer MLP (network.0..network.10) with variable widths must roundtrip exactly."""
        # Layers at indices 0, 2, 4, 6, 8, 10 (tests network.10 after network.8!)
        widths = [(8, 5), (12, 8), (6, 12), (10, 6), (8, 10), (1, 8)]
        weights_dict = {}
        for idx, (out_d, in_d) in enumerate(widths):
            layer_num = idx * 2
            weights_dict[f"network.{layer_num}.weight"] = torch.randn(out_d, in_d)
            weights_dict[f"network.{layer_num}.bias"] = torch.randn(out_d)

        neurons = infer_neurons_from_weights(weights_dict)
        self.assertEqual(neurons, [8, 12, 6, 10, 8, 1])

        arch_spec = extract_architecture_spec(weights_dict)
        self.assertEqual(arch_spec["neurons_per_layer"], [8, 12, 6, 10, 8, 1])
        self.assertEqual(arch_spec["input_dim"], 5)
        self.assertEqual(arch_spec["output_dim"], 1)

        neuron_list = extract_neuron_weights_list(weights_dict)
        self.assertEqual(len(neuron_list), sum(neurons))

        tokenizer = WeightTokenizer(
            granularity="neuron",
            max_tokens=64,
            max_neuron_data_size=17,
        )
        tok = tokenizer.tokenize(weights_dict)
        detok = tokenizer.detokenize(
            tok["tokens"], tok["attention_mask"], tok["original_shapes"]
        )
        detok_diff = tokenizer.detokenize_differentiable(
            tok["tokens"], tok["attention_mask"], tok["original_shapes"]
        )
        for key, orig_tensor in weights_dict.items():
            self.assertLess((detok[key] - orig_tensor).abs().max().item(), 1e-6)
            self.assertLess((detok_diff[key] - orig_tensor).abs().max().item(), 1e-6)

    def test_pattern_sampler_starts_with_and_ends_with_counts(self) -> None:
        """starts_with and ends_with must generate V^(L-1), not V^L sequences."""
        gen = PatternSequenceGenerator(vocab_size=5, sequence_length=4)
        starts = gen._generate_starts_with()
        ends = gen._generate_ends_with()
        self.assertEqual(len(starts), 5**3)
        self.assertEqual(len(ends), 5**3)
        self.assertTrue(all(seq[0] == "A" for seq in starts))
        self.assertTrue(all(seq[-1] == "B" for seq in ends))

    def test_dataset_builder_card_generation_no_key_error(self) -> None:
        """RepresentationEngineeringDatasetBuilder must build dataset card cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            builder = RepresentationEngineeringDatasetBuilder(tmp_path)
            w_dummy = {
                "network.0.weight": torch.zeros(4, 3),
                "network.0.bias": torch.zeros(4),
            }
            mod_dir = tmp_path / "modified_weights"
            mod_dir.mkdir(parents=True, exist_ok=True)
            torch.save(w_dummy, mod_dir / "model_0_result_0.pt")
            results = [
                {
                    "model_id": 0,
                    "result_id": 0,
                    "source_patterns": ["sorted_ascending"],
                    "detected_pattern": "sorted_ascending",
                    "target_pattern": "sorted_descending",
                    "transformation": "sorted_ascending->sorted_descending",
                    "strength": 1.0,
                    "evaluation": {
                        "aggregate": {
                            "macro": {"f1_delta": 0.4},
                            "micro": {"f1_delta": 0.4},
                        }
                    },
                }
            ]
            builder.add_from_results(results, {0: w_dummy})
            out_dir = tmp_path / "hf_ds"
            builder.save_local(out_dir)
            self.assertTrue((out_dir / "README.md").exists())

    def test_model_modifier_supports_mlp_and_transformer_decoders(self) -> None:
        """ModelModifier.modify_model must work for MLP, seq2seq Transformer, and FiLM."""
        weights_dict = {
            "network.0.weight": torch.randn(4, 3),
            "network.0.bias": torch.randn(4),
            "network.2.weight": torch.randn(1, 4),
            "network.2.bias": torch.randn(1),
        }
        tokenizer = WeightTokenizer(
            granularity="neuron", max_tokens=8, max_neuron_data_size=5
        )
        base_cfg = {
            "dataset": {
                "input_mode": "weights",
                "max_dimensions": {"max_hidden_layers": 2, "max_neurons_per_layer": 4},
            },
            "tokenization": {
                "granularity": "neuron",
                "max_tokens": 8,
                "chunk_size": 5,
            },
            "architecture": {
                "latent_dim": 8,
                "mlp": {
                    "token_pooling": "mean",
                    "encoder": {"hidden_dims": [16]},
                    "decoder": {"hidden_dims": [16]},
                },
                "transformer": {
                    "encoder": {
                        "d_model": 16,
                        "num_heads": 2,
                        "num_layers": 1,
                        "dim_feedforward": 32,
                        "dropout": 0.0,
                    },
                    "decoder": {
                        "d_model": 16,
                        "num_heads": 2,
                        "num_layers": 1,
                        "dim_feedforward": 32,
                        "dropout": 0.0,
                    },
                },
            },
        }
        steer_vec = [("test_steer", torch.ones(8) * 0.1)]

        for model_cls, use_film in [
            (MLPEncoderDecoder, False),
            (TransformerEncoderDecoder, False),
            (TransformerEncoderDecoder, True),
        ]:
            cfg = dict(base_cfg)
            cfg["architecture"] = dict(base_cfg["architecture"])
            cfg["architecture"]["type"] = (
                "mlp" if model_cls is MLPEncoderDecoder else "transformer"
            )
            cfg["architecture"]["film_decoder"] = {"enabled": use_film, "max_positions": 8}
            full_model = model_cls(cfg)
            modifier = ModelModifier(
                encoder=full_model.encoder,
                decoder=full_model.decoder,
                tokenizer=tokenizer,
                input_mode="weights",
                full_model=full_model,
            )
            mod_weights = modifier.modify_model(
                subject_weights=weights_dict,
                subject_signature=None,
                steering_vectors=steer_vec,
                strength=1.0,
            )
            self.assertEqual(set(mod_weights.keys()), set(weights_dict.keys()))
            for k, orig in weights_dict.items():
                self.assertEqual(mod_weights[k].shape, orig.shape)


if __name__ == "__main__":
    unittest.main()
