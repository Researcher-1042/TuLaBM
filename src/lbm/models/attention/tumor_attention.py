import copy
import torch
from diffusers.models.attention import Attention


class TumorBiasedAttention(Attention):
    """
    Tumor-biased Attention Mechanism (TuBAM).

    - Architecture-identical to diffusers Attention
    - Weight-identical at initialization
    - Training-only tumor bias
    """

    @classmethod
    def from_attention(cls, attn: Attention):
        """
        Safely convert an existing Attention module into TumorBiasedAttention
        WITHOUT reconstructing constructor arguments.
        """

        new_attn = copy.deepcopy(attn)
        new_attn.__class__ = cls
        return new_attn

    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        **kwargs,
    ):
        tumor_mask = getattr(self, "tumor_mask", None)
        bias_weight = getattr(self, "bias_weight", 0.0)

        query = self.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = self.to_k(encoder_hidden_states)
        value = self.to_v(encoder_hidden_states)

        query = self.head_to_batch_dim(query)
        key = self.head_to_batch_dim(key)
        value = self.head_to_batch_dim(value)

        attn_scores = torch.baddbmm(
            torch.empty(
                query.shape[0],
                query.shape[1],
                key.shape[1],
                device=query.device,
                dtype=query.dtype,
            ),
            query,
            key.transpose(-1, -2),
            beta=0,
            alpha=self.scale,
        )

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask


        # ======================================
        # Tumor-biased logit bias (TRAINING ONLY)
        # ======================================
        if self.training and tumor_mask is not None and bias_weight > 0:
            if tumor_mask.dim() == 4:
                B = tumor_mask.shape[0]
                N = attn_scores.shape[-1]
                side = int(N ** 0.5)

                tumor_mask = torch.nn.functional.interpolate(
                    tumor_mask.float(),
                    size=(side, side),
                    mode="nearest",
                ).flatten(2)

            tumor_mask = tumor_mask.squeeze(1).float()
            repeat_factor = attn_scores.shape[0] // tumor_mask.shape[0]
            tumor_mask = tumor_mask.repeat_interleave(repeat_factor, dim=0)

            bias = tumor_mask.unsqueeze(-1) * tumor_mask.unsqueeze(-2)
            attn_scores = attn_scores + bias_weight * bias

        attn_probs = torch.softmax(attn_scores, dim=-1)

        hidden_states = torch.bmm(attn_probs, value)
        hidden_states = self.batch_to_head_dim(hidden_states)

        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)

        return hidden_states
