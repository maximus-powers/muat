import torch
import logging
from typing import Dict, List, Tuple, Optional, Any
from model_zoo.encoder_decoder_training.data_loader import preprocess_signature

from model_zoo.encoder_decoder_training import (
    WeightTokenizer,
    infer_neurons_from_weights,
    flatten_signature_features,
    interleave_weights_signatures,
    extract_architecture_spec,
)

logger = logging.getLogger(__name__)


class ModelModifier:
    def __init__(
        self,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        tokenizer: WeightTokenizer,
        input_mode: str = "weights",
        max_dims: Optional[Dict[str, int]] = None,
        method_names: Optional[List[str]] = None,
        device: str = "cpu",
        full_model: Optional[torch.nn.Module] = None,
        norm_stats: Optional[Dict[str, Any]] = None,
    ):
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.input_mode = input_mode
        self.max_dims = max_dims
        self.method_names = method_names
        self.device = device
        self.full_model = full_model
        self.norm_stats = norm_stats
        self.encoder.eval()
        self.decoder.eval()
        if self.full_model is not None:
            self.full_model.eval()
        logger.info(f"Initialized ModelModifier (input_mode={input_mode})")

    def modify_model(
        self,
        subject_weights: Dict[str, torch.Tensor],
        subject_signature: Optional[Any],
        steering_vectors: List[Tuple[str, torch.Tensor]],
        strength: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        logger.info(
            f"Modifying model: patterns={[p for p, _ in steering_vectors]}, strength={strength}"
        )

        # Extract architecture spec (bypasses latent space for FiLM conditioning)
        arch_spec = extract_architecture_spec(subject_weights)

        # encode to latent based on input_mode
        encoder_input = None
        encoder_mask = None
        original_shapes = None
        num_tokens = None

        if self.input_mode == "weights":
            tokenized = self.tokenizer.tokenize(subject_weights)
            encoder_input = tokenized["tokens"].unsqueeze(0).to(self.device)
            encoder_mask = tokenized["attention_mask"].unsqueeze(0).to(self.device)
            original_shapes = tokenized["original_shapes"]
            num_tokens = encoder_input.size(1)

        elif self.input_mode == "signature":
            if subject_signature is None:
                raise ValueError("Signature required for input_mode='signature'")

            if self.tokenizer.granularity == "neuron":
                # neuron level tokenization
                signature_flat = flatten_signature_features(
                    subject_signature, self.method_names
                )
                neurons_per_layer = infer_neurons_from_weights(subject_weights)
                metadata_dict = {
                    "neurons_per_layer": neurons_per_layer,
                    "features_per_neuron": self.max_dims["signature_features_per_neuron"],
                }

                tokenized = self.tokenizer.tokenize(signature_flat, metadata_dict)
                encoder_input = tokenized["tokens"].unsqueeze(0).to(self.device)
                encoder_mask = tokenized["attention_mask"].unsqueeze(0).to(self.device)
                # decoder output still needs weights info
                tokenized_weights = self.tokenizer.tokenize(
                    subject_weights, metadata_dict
                )
                original_shapes = tokenized_weights["original_shapes"]
                num_tokens = tokenized_weights["tokens"].size(0)

            else:
                # chunk-based tokenization
                signature_features, signature_mask = preprocess_signature(
                    subject_signature, self.max_dims, self.method_names
                )
                encoder_input = (
                    torch.from_numpy(signature_features).unsqueeze(0).to(self.device)
                )
                encoder_mask = (
                    torch.from_numpy(signature_mask).unsqueeze(0).to(self.device)
                )
                # decoder output still needs weights info
                tokenized = self.tokenizer.tokenize(subject_weights)
                original_shapes = tokenized["original_shapes"]
                num_tokens = tokenized["tokens"].size(0)

        elif self.input_mode == "both":
            if subject_signature is None:
                raise ValueError("Signature required for input_mode='both'")

            if self.tokenizer.granularity == "neuron":
                # neuron level tokenization
                neurons_per_layer = infer_neurons_from_weights(subject_weights)
                metadata_dict = {
                    "neurons_per_layer": neurons_per_layer,
                    "features_per_neuron": self.max_dims["signature_features_per_neuron"],
                }

                combined = interleave_weights_signatures(
                    subject_weights, subject_signature, self.method_names
                )
                tokenized = self.tokenizer.tokenize(combined, metadata_dict)
                encoder_input = tokenized["tokens"].unsqueeze(0).to(self.device)
                encoder_mask = tokenized["attention_mask"].unsqueeze(0).to(self.device)
                # decoder output still needs weights tokenization info
                tokenized_weights = self.tokenizer.tokenize(
                    subject_weights, metadata_dict
                )
                original_shapes = tokenized_weights["original_shapes"]
                num_tokens = tokenized_weights["tokens"].size(0)

            else:
                # chunk-based tokenization
                tokenized = self.tokenizer.tokenize(subject_weights)
                tokens = tokenized["tokens"]

                signature_features, signature_mask = preprocess_signature(
                    subject_signature, self.max_dims, self.method_names
                )
                signature = torch.from_numpy(signature_features)

                tokens_flat = tokens.flatten()
                combined = torch.cat([tokens_flat, signature], dim=0)
                encoder_input = combined.unsqueeze(0).to(self.device)

                token_mask_flat = tokenized["attention_mask"].repeat_interleave(
                    tokens.size(1)
                )
                sig_mask = torch.from_numpy(signature_mask)
                combined_mask = torch.cat([token_mask_flat, sig_mask], dim=0)
                encoder_mask = combined_mask.unsqueeze(0).to(self.device)

                original_shapes = tokenized["original_shapes"]
                num_tokens = tokens.size(0)

        raw_encoder_input = encoder_input
        if self.norm_stats is not None and "input_mean" in self.norm_stats:
            in_mean = torch.as_tensor(
                self.norm_stats["input_mean"],
                dtype=encoder_input.dtype,
                device=self.device,
            )
            in_std = torch.as_tensor(
                self.norm_stats["input_std"],
                dtype=encoder_input.dtype,
                device=self.device,
            ).clamp(min=1e-6)
            encoder_input = (encoder_input - in_mean) / in_std
            if encoder_mask is not None and encoder_input.ndim == 3:
                encoder_input = encoder_input * encoder_mask.unsqueeze(-1)

        encoded_memory = None
        with torch.no_grad():
            if self.full_model is not None and hasattr(self.full_model, "encode_all"):
                encoded_memory, latent = self.full_model.encode_all(
                    encoder_input, encoder_mask
                )
            elif self.full_model is not None and hasattr(self.full_model, "encode"):
                latent = self.full_model.encode(encoder_input, encoder_mask)
            elif hasattr(self.encoder, "latent_projection"):
                encoded_memory, latent = self.encoder(
                    encoder_input, encoder_mask, return_both=True
                )
            else:
                latent = self.encoder(encoder_input, encoder_mask)

        original_latent_norm = latent.norm().item()
        logger.debug(f"Original latent norm: {original_latent_norm:.4f}")

        # apply steering vectors
        for pattern_name, steering_vector in steering_vectors:
            steering_vector = steering_vector.to(self.device)
            if steering_vector.ndim == 1:
                steering_vector = steering_vector.unsqueeze(0)
            latent = latent + (strength * steering_vector)
            logger.debug(
                f"Added steering vector for '{pattern_name}' (norm: {steering_vector.norm().item():.4f})"
            )

        modified_latent_norm = latent.norm().item()
        logger.debug(
            f"Modified latent norm: {modified_latent_norm:.4f} (delta: {modified_latent_norm - original_latent_norm:+.4f})"
        )

        # decode back to weights with architecture conditioning (bypasses latent space)
        with torch.no_grad():
            if self.full_model is not None:
                if getattr(self.full_model, "use_film_decoder", False):
                    reconstructed_tokens = self.full_model.decode_film(
                        latent,
                        arch_spec,
                        num_tokens,
                        encoded_memory,
                        raw_signature=raw_encoder_input,
                    )
                elif encoded_memory is not None:
                    reconstructed_tokens = self.full_model.decode(
                        encoded_memory, latent, arch_spec, num_tokens
                    )
                else:
                    reconstructed_tokens = self.full_model.decode(
                        latent, arch_spec, num_tokens
                    )
            elif encoded_memory is not None and hasattr(
                self.decoder, "transformer_decoder"
            ):
                reconstructed_tokens = self.decoder(
                    encoded_memory, latent, arch_spec, num_tokens
                )
            else:
                reconstructed_tokens = self.decoder(latent, arch_spec, num_tokens)

            if reconstructed_tokens.ndim == 3 and reconstructed_tokens.size(1) > num_tokens:
                reconstructed_tokens = reconstructed_tokens[:, :num_tokens, :]

            if self.norm_stats is not None and "target_mean" in self.norm_stats:
                tgt_mean = torch.as_tensor(
                    self.norm_stats["target_mean"],
                    dtype=reconstructed_tokens.dtype,
                    device=self.device,
                )
                tgt_std = torch.as_tensor(
                    self.norm_stats["target_std"],
                    dtype=reconstructed_tokens.dtype,
                    device=self.device,
                ).clamp(min=1e-6)
                reconstructed_tokens = reconstructed_tokens * tgt_std + tgt_mean

        # create appropriate mask for detokenization
        if self.input_mode == "weights":
            detokenize_mask = encoder_mask.squeeze(0)
        else:
            detokenize_mask = torch.ones(num_tokens)

        modified_weights = self.tokenizer.detokenize(
            reconstructed_tokens.squeeze(0),
            detokenize_mask,
            original_shapes,
        )

        logger.info(
            f"Successfully modified model with {len(steering_vectors)} steering vector(s)"
        )
        return modified_weights
