# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the current directory of this source tree.
"""
RoBERTa: A Robustly Optimized BERT Pretraining Approach.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from .fairseq_encoder import (
    FairseqEncoder,
    FairseqEncoderModel,
    TransformerEncoder,
)

from .fairseq_modules import (
    quant_noise as apply_quant_noise_,
    init_bert_params,
    gelu,
)

from .fairseq_dictionary import Dictionary

from utility.args import Args

Args.add_argument("--robertaMaxTokens", type=int, choices=[256, 512], help="What's the max number of input tokens per sample?")
Args.add_argument("--robertaDict", type=str, help="Where is RoBERTa's dict.txt?")

class RobertaModel(FairseqEncoderModel):

    def __init__(self, num_classes=10):
        # See class with parameter definitions for architectures base and large parameter at the bottom
        params = roberta_base_parameter() if Args.model == "roberta-base" else roberta_large_parameter()
        dictionary = Dictionary()
        dict_file = Args.robertaDict if os.path.isabs(Args.robertaDict) else os.path.join(os.path.abspath(os.path.curdir), Args.robertaDict)
        if os.path.isfile(dict_file):
            dictionary.add_from_file(dict_file)
        else:
            raise RuntimeError("No existing dictionary found as 'dict.txt' in Roberta's dir.")

        encoder = RobertaEncoder(params, dictionary)
        super().__init__(encoder)

        self.args = params
        self.num_classes = num_classes

        # We follow BERT's random weight initialization
        self.apply(init_bert_params)

        self.classification_heads = nn.ModuleDict()

        self.register_classification_head("sentenceClassification", self.num_classes)
        #self.register_classification_head("subPredictionsNetHead", Args.subLabels)
        #self.subPredictionsNet = RobertaRandomLabelHead(input_dim=self.args.encoder_embed_dim,
        #                                                num_labels=Args.subLabels)

        depth, dim = self.args.encoder_layers, self.args.encoder_embed_dim

        self.finalLayerNorm = nn.LayerNorm(dim)
        self.subPredictionsNet_finalLayerNorm = nn.ModuleList([nn.LayerNorm(dim, elementwise_affine = True) for _ in range(depth)])
        self.classification = nn.Linear(dim, num_classes)

        dimensions = [dim] + Args.rndHeadHL + [Args.subLabels]
        layers = []
        for i in range(len(dimensions) - 1):
            layers.append(nn.Linear(dimensions[i], dimensions[i+1]))
            if i != len(dimensions) - 2:
                layers.append(nn.ReLU(inplace=True))
        singleHead = nn.Sequential(*layers)
        if Args.singleHead:
            singleHead_subPredictionsNet = singleHead
        else:
            singleHead_subPredictionsNet = nn.ModuleList([deepcopy(singleHead) for _ in range(self.num_classes)])
        self.subPredictionsNet = nn.ModuleList([deepcopy(singleHead_subPredictionsNet) for _ in range(depth)])

        self.penultimate = None

    def forward(
        self,
        src_tokens,
        features_only=True,
        return_all_hiddens=True,
        classification_head_name=None,
        **kwargs,
    ):
        x, layerOutputs = self.encoder(src_tokens, features_only, return_all_hiddens, **kwargs)
        layerOutputs = [layerOutput for layerOutput in layerOutputs["inner_states"][0:self.args.encoder_layers]]

        for i in range(len(layerOutputs)):
            layerOutputs[i] = layerOutputs[i][0] # <s> token equivalent to [CLS] token for RoBERTa
            layerOutputs[i] = self.subPredictionsNet_finalLayerNorm[i](layerOutputs[i])
            layerOutputs[i] = self.subPredictionsNet[i](layerOutputs[i])

        self.penultimate = self.finalLayerNorm(x)

        return layerOutputs, self.classification_heads["sentenceClassification"](self.penultimate)

    def _get_adaptive_head_loss(self):
        norm_loss = 0
        scaling = float(self.args.mha_reg_scale_factor)
        for layer in self.encoder.sentence_encoder.layers:
            norm_loss_layer = 0
            for i in range(layer.self_attn.num_heads):
                start_idx = i * layer.self_attn.head_dim
                end_idx = (i + 1) * layer.self_attn.head_dim
                norm_loss_layer += scaling * (
                    torch.sum(
                        torch.abs(
                            layer.self_attn.q_proj.weight[
                                start_idx:end_idx,
                            ]
                        )
                    )
                    + torch.sum(
                        torch.abs(layer.self_attn.q_proj.bias[start_idx:end_idx])
                    )
                )
                norm_loss_layer += scaling * (
                    torch.sum(
                        torch.abs(
                            layer.self_attn.k_proj.weight[
                                start_idx:end_idx,
                            ]
                        )
                    )
                    + torch.sum(
                        torch.abs(layer.self_attn.k_proj.bias[start_idx:end_idx])
                    )
                )
                norm_loss_layer += scaling * (
                    torch.sum(
                        torch.abs(
                            layer.self_attn.v_proj.weight[
                                start_idx:end_idx,
                            ]
                        )
                    )
                    + torch.sum(
                        torch.abs(layer.self_attn.v_proj.bias[start_idx:end_idx])
                    )
                )

            norm_loss += norm_loss_layer
        return norm_loss

    def _get_adaptive_ffn_loss(self):
        ffn_scale_factor = float(self.args.ffn_reg_scale_factor)
        filter_loss = 0
        for layer in self.encoder.sentence_encoder.layers:
            filter_loss += torch.sum(
                torch.abs(layer.fc1.weight * ffn_scale_factor)
            ) + torch.sum(torch.abs(layer.fc2.weight * ffn_scale_factor))
            filter_loss += torch.sum(
                torch.abs(layer.fc1.bias * ffn_scale_factor)
            ) + torch.sum(torch.abs(layer.fc2.bias * ffn_scale_factor))
        return filter_loss

    def get_normalized_probs(self, net_output, log_probs, sample=None):
        """Get normalized probabilities (or log probs) from a net's output."""
        logits = net_output[0].float()
        if log_probs:
            return F.log_softmax(logits, dim=-1)
        else:
            return F.softmax(logits, dim=-1)

    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, **kwargs
    ):
        """Register a classification head."""
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                raise RuntimeWarning(
                    're-registering head "{}" with num_classes {} (prev: {}) '
                    "and inner_dim {} (prev: {})".format(
                        name, num_classes, prev_num_classes, inner_dim, prev_inner_dim
                    )
                )
        self.classification_heads[name] = RobertaClassificationHead(
            input_dim=self.args.encoder_embed_dim,
            inner_dim=inner_dim or self.args.encoder_embed_dim,
            num_classes=num_classes,
            activation_fn=self.args.pooler_activation_fn,
            pooler_dropout=self.args.pooler_dropout,
            q_noise=self.args.quant_noise_pq,
            qn_block_size=self.args.quant_noise_pq_block_size,
            do_spectral_norm=self.args.spectral_norm_classification_head,
        )

    @property
    def supported_targets(self):
        return {"self"}

    def upgrade_state_dict_named(self, state_dict, name):
        prefix = name + "." if name != "" else ""

        # rename decoder -> encoder before upgrading children modules
        for k in list(state_dict.keys()):
            if k.startswith(prefix + "decoder"):
                new_k = prefix + "encoder" + k[len(prefix + "decoder") :]
                state_dict[new_k] = state_dict[k]
                del state_dict[k]

        # rename emb_layer_norm -> layernorm_embedding
        for k in list(state_dict.keys()):
            if ".emb_layer_norm." in k:
                new_k = k.replace(".emb_layer_norm.", ".layernorm_embedding.")
                state_dict[new_k] = state_dict[k]
                del state_dict[k]

        # upgrade children modules
        super().upgrade_state_dict_named(state_dict, name)

        # Handle new classification heads present in the state dict.
        current_head_names = (
            []
            if not hasattr(self, "classification_heads")
            else self.classification_heads.keys()
        )
        keys_to_delete = []
        for k in state_dict.keys():
            if not k.startswith(prefix + "classification_heads."):
                continue

            head_name = k[len(prefix + "classification_heads.") :].split(".")[0]
            num_classes = state_dict[
                prefix + "classification_heads." + head_name + ".out_proj.weight"
            ].size(0)
            inner_dim = state_dict[
                prefix + "classification_heads." + head_name + ".dense.weight"
            ].size(0)

            if getattr(self.args, "load_checkpoint_heads", False):
                if head_name not in current_head_names:
                    self.register_classification_head(head_name, num_classes, inner_dim)
            else:
                if head_name not in current_head_names:
                    raise RuntimeWarning(
                        "deleting classification head ({}) from checkpoint "
                        "not present in current model: {}".format(head_name, k)
                    )
                    keys_to_delete.append(k)
                elif (
                    num_classes
                    != self.classification_heads[head_name].out_proj.out_features
                    or inner_dim
                    != self.classification_heads[head_name].dense.out_features
                ):
                    raise RuntimeWarning(
                        "deleting classification head ({}) from checkpoint "
                        "with different dimensions than current model: {}".format(
                            head_name, k
                        )
                    )
                    keys_to_delete.append(k)
        for k in keys_to_delete:
            del state_dict[k]

        # Copy any newly-added classification heads into the state dict
        # with their current weights.
        if hasattr(self, "classification_heads"):
            cur_state = self.classification_heads.state_dict()
            for k, v in cur_state.items():
                if prefix + "classification_heads." + k not in state_dict:
                    print("Overwriting " + prefix + "classification_heads." + k)
                    state_dict[prefix + "classification_heads." + k] = v

            # adapt data2vec models
            if (
                "encoder._ema" in state_dict
                and "encoder.lm_head.weight" not in state_dict
            ):
                lm_state = self.encoder.lm_head.state_dict()
                for k, v in lm_state.items():
                    state_dict["encoder.lm_head." + k] = v

            for k in list(state_dict.keys()):
                if k.startswith("encoder.regression_head") or k == "encoder._ema":
                    del state_dict[k]


class RobertaClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(
        self,
        input_dim,
        inner_dim,
        num_classes,
        activation_fn,
        pooler_dropout,
        q_noise=0,
        qn_block_size=8,
        do_spectral_norm=False,
    ):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)

        self.activation_fn = activation_fn
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = apply_quant_noise_(
            nn.Linear(inner_dim, num_classes), q_noise, qn_block_size
        )
        if do_spectral_norm:
            if q_noise != 0:
                raise NotImplementedError(
                    "Attempting to use Spectral Normalization with Quant Noise. This is not officially supported"
                )
            self.out_proj = torch.nn.utils.spectral_norm(self.out_proj)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

class RobertaRandomLabelHead(nn.Module):
    """Head for random label task."""

    def __init__(
        self,
        input_dim,
        num_labels,
    ):
        super().__init__()
        self.out_proj = nn.Linear(input_dim, num_labels)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.out_proj(x)
        return x

class RobertaEncoder(FairseqEncoder):
    """RoBERTa encoder."""

    def __init__(self, args, dictionary):
        super().__init__(dictionary)

        self.args = args

        if args.encoder_layers_to_keep:
            args.encoder_layers = len(args.encoder_layers_to_keep.split(","))

        embed_tokens = self.build_embedding(
            len(dictionary), args.encoder_embed_dim, dictionary.pad()
        )

        self.sentence_encoder = self.build_encoder(args, dictionary, embed_tokens)

    def build_embedding(self, vocab_size, embedding_dim, padding_idx):
        return nn.Embedding(vocab_size, embedding_dim, padding_idx)

    def build_encoder(self, args, dictionary, embed_tokens):
        encoder = TransformerEncoder(args, dictionary, embed_tokens)
        encoder.apply(init_bert_params)
        return encoder

    def forward(
        self,
        src_tokens,
        features_only=False,
        return_all_hiddens=False,
        masked_tokens=None,
        **unused,
    ):
        """
        Args:
            src_tokens (LongTensor): input tokens of shape `(batch, src_len)`
            features_only (bool, optional): skip LM head and just return
                features. If True, the output will be of shape
                `(batch, src_len, embed_dim)`.
            return_all_hiddens (bool, optional): also return all of the
                intermediate hidden states (default: False).

        Returns:
            tuple:
                - the LM output of shape `(batch, src_len, vocab)`
                - a dictionary of additional data, where 'inner_states'
                  is a list of hidden states. Note that the hidden
                  states have shape `(src_len, batch, vocab)`.
        """
        x, extra = self.extract_features(
            src_tokens, return_all_hiddens=return_all_hiddens
        )
        if not features_only:
            x = self.output_layer(x, masked_tokens=masked_tokens)
        return x, extra

    def extract_features(self, src_tokens, return_all_hiddens=False, **kwargs):
        encoder_out = self.sentence_encoder(
            src_tokens,
            return_all_hiddens=return_all_hiddens,
            token_embeddings=kwargs.get("token_embeddings", None),
        )

        # T x B x C -> B x T x C
        features = encoder_out["encoder_out"][0].transpose(0, 1)
        inner_states = encoder_out["encoder_states"] if return_all_hiddens else None

        return features, {"inner_states": inner_states}

    def max_positions(self):
        """Maximum output length supported by the encoder."""
        return self.args.max_positions

# roberta base parameters
class roberta_base_parameter():

    def __init__(self):
        self.encoder_layers = 12
        self.encoder_embed_dim = 768
        self.encoder_ffn_embed_dim = 3072
        self.encoder_attention_heads = 12

        self.dropout = 0.0
        self.attention_dropout = 0.0
        self.activation_dropout = 0.0
        self.pooler_dropout = 0.0

        self.max_source_positions = 512
        self.no_token_positional_embeddings = False
        self.max_positions = Args.robertaMaxTokens
        self.tokens_per_sample = self.max_positions

        # BERT has a few structural differences compared to the original Transformer
        self.encoder_learned_pos = True
        self.layernorm_embedding = True
        self.no_scale_embedding =True
        self.activation_fn = gelu
        self.encoder_normalize_before = False
        self.pooler_activation_fn = torch.tanh
        self.untie_weights_roberta = False

        # Adaptive input config
        self.adaptive_input = False

        # LayerDrop config
        self.encoder_layerdrop = 0.0
        self.encoder_layers_to_keep = None

        # Quantization noise config
        self.quant_noise_pq = 0
        self.quant_noise_pq_block_size = 8
        self.quant_noise_scalar = 0

        # R4F config
        self.spectral_norm_classification_head = False

# roberta large parameters
class roberta_large_parameter(roberta_base_parameter):

    def __init__(self):
        super().__init__()
        self.encoder_layers = 24
        self.encoder_embed_dim = 1024
        self.encoder_ffn_embed_dim = 4096
        self.encoder_attention_heads = 16


