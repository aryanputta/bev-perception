"""
Language Conditioner — cross-attention from VLM features into BEV features.

This is the architectural bridge between the VLM reasoning path and the
perception path. The BEV features "attend" to the VLM's language tokens,
letting the language understanding influence what the model detects.

Example effect: if the VLM says "there is a pedestrian crossing ahead",
the BEV detection head gets stronger gradient signal for pedestrian voxels.

Architecture:
    BEV feat  (B, C, H, W)   ← queries (spatial)
    VLM feat  (B, L, D_vlm)  ← keys + values (language)
    → cross-attn → residual add → BEV feat (B, C, H, W)

This is similar to how CLIP-guided diffusion works — language conditioning
via cross-attention is a well-established technique.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageConditionedBEV(nn.Module):
    """
    Adds cross-attention from VLM language tokens into BEV spatial features.

    Args:
        bev_channels:   C — BEV feature channels
        vlm_dim:        D_vlm — VLM hidden state dimension
        num_heads:      attention heads (bev_channels must be divisible)
        num_queries:    how many compressed VLM tokens to attend over
                        (fewer = faster, more = richer conditioning)
    """

    def __init__(
        self,
        bev_channels: int = 256,
        vlm_dim: int = 1536,       # Qwen2-VL-2B hidden dim
        num_heads: int = 8,
        num_queries: int = 64,
    ):
        super().__init__()
        self.bev_channels = bev_channels
        self.num_queries  = num_queries

        # Compress VLM sequence (L=thousands) → num_queries tokens via pooling
        self.vlm_compressor = nn.Sequential(
            nn.Linear(vlm_dim, bev_channels),
            nn.LayerNorm(bev_channels),
        )
        self.compress_queries = nn.Parameter(
            torch.randn(1, num_queries, bev_channels)
        )
        self.compress_attn = nn.MultiheadAttention(
            bev_channels, num_heads=num_heads, batch_first=True
        )

        # Cross-attention: BEV (spatial) ← language tokens
        self.cross_attn = nn.MultiheadAttention(
            bev_channels, num_heads=num_heads, batch_first=True,
            dropout=0.1,
        )
        self.norm1 = nn.LayerNorm(bev_channels)
        self.norm2 = nn.LayerNorm(bev_channels)

        # FFN after cross-attention
        self.ffn = nn.Sequential(
            nn.Linear(bev_channels, bev_channels * 4),
            nn.GELU(),
            nn.Linear(bev_channels * 4, bev_channels),
        )

        # Learnable gate — starts at 0, gradually opens during training
        # This ensures stability: conditioning is additive and gated
        self.gate = nn.Parameter(torch.zeros(1))

    def compress_vlm(self, vlm_feat: torch.Tensor) -> torch.Tensor:
        """
        Compress VLM features (B, L, D_vlm) → (B, num_queries, bev_channels).
        """
        B = vlm_feat.size(0)
        projected = self.vlm_compressor(vlm_feat)    # (B, L, C)
        q = self.compress_queries.expand(B, -1, -1)  # (B, Q, C)
        compressed, _ = self.compress_attn(q, projected, projected)
        return compressed                             # (B, Q, C)

    def forward(
        self,
        bev_feat: torch.Tensor,
        vlm_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            bev_feat: (B, C, H, W)  BEV spatial features
            vlm_feat: (B, L, D_vlm) VLM language/vision hidden states

        Returns:
            bev_feat_conditioned: (B, C, H, W)
        """
        B, C, H, W = bev_feat.shape

        # Flatten BEV to sequence: (B, H*W, C)
        bev_seq = bev_feat.permute(0, 2, 3, 1).reshape(B, H * W, C)

        # Compress VLM tokens
        lang_tokens = self.compress_vlm(vlm_feat)   # (B, Q, C)

        # Cross-attention: BEV attends to language
        attended, _ = self.cross_attn(
            query=bev_seq,
            key=lang_tokens,
            value=lang_tokens,
        )
        bev_seq = self.norm1(bev_seq + self.gate.tanh() * attended)

        # FFN
        bev_seq = self.norm2(bev_seq + self.ffn(bev_seq))

        # Reshape back to spatial
        return bev_seq.reshape(B, H, W, C).permute(0, 3, 1, 2)


class TextOnlyConditioner(nn.Module):
    """
    Lightweight fallback when the full VLM is not loaded.
    Conditions BEV on a fixed text embedding (pre-computed).
    Useful for ablation studies and fast inference.
    """
    def __init__(self, bev_channels: int = 256, text_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(text_dim, bev_channels)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, bev_feat: torch.Tensor,
                text_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev_feat:   (B, C, H, W)
            text_embed: (B, D_text)  pooled text embedding
        Returns:
            (B, C, H, W)
        """
        bias = self.proj(text_embed)             # (B, C)
        bias = bias.view(-1, self.proj.out_features, 1, 1)
        return bev_feat + self.gate.tanh() * bias
