"""
Motion Connector for Unified RVQ-based VQVAE

Parallel Prediction Architecture

Core Design:
1. Parallel prediction for all RVQ layers of each frame
2. Multiple prediction heads (one per layer)
3. Simple and efficient with fast inference
4. Supports dynamic num_quantizers configuration
"""

import math
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class TemporalPositionalEncoding(nn.Module):
    """Temporal positional encoding"""
    def __init__(self, d_model: int, max_len: int = 50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D]"""
        return x + self.pe[:, :x.size(1), :]


class TransformerBlock(nn.Module):
    """Standard Transformer Block with Cross-Attention"""
    def __init__(self, embed_dim: int, num_heads: int, use_self_attn: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_self_attn = use_self_attn

        # Self-attention (optional)
        if use_self_attn:
            self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(embed_dim)

        # Cross-attention (Query from LLM, Key/Value from motion history)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(embed_dim)

    def forward(self, query: torch.Tensor, kv: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query: [B, T_q, D] - LLM features
            kv: [B, T_kv, D] - Motion history context
        """
        x = query

        # Self-attention
        if self.use_self_attn:
            attn_out, _ = self.self_attn(x, x, x)
            x = self.norm1(x + attn_out)

        # Cross-attention
        if kv is not None:
            attn_out, _ = self.cross_attn(x, kv, kv)
            x = self.norm2(x + attn_out)

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + ffn_out)

        return x


class RVQMotionConnector(nn.Module):
    """
    Parallel Prediction RVQ Motion Connector

    Architecture Design:
    1. LLM hidden states [B, 25, 3584] -> downsample to 5 frames
    2. Parallel prediction: each RVQ layer uses independent prediction head
    3. Simple and efficient: one forward pass predicts all layers
    """

    def __init__(
        self,
        llm_dim: int = 3584,
        hidden_size: int = 768,
        vocab_size: int = 256,
        num_quantizers: int = 6,
        vae_channels: int = 128,
        chunk_frames: int = 25,
        latent_frames: int = 5,
        connector_depth: int = 4,
        num_heads: int = 8,
        use_self_attn: bool = False,
        dropout: float = 0.1,
        loss_weight: float = 1.0,
        temporal_kl_weight: float = 0.03,
        label_smoothing: float = 0.05,
        **kwargs
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_quantizers = num_quantizers
        self.vae_channels = vae_channels
        self.chunk_frames = chunk_frames
        self.latent_frames = latent_frames
        self.loss_weight = loss_weight
        self.temporal_kl_weight = temporal_kl_weight
        self.label_smoothing = label_smoothing

        # LLM Downsample (25 -> 5 frames)
        self.llm_conv = nn.Conv1d(llm_dim, llm_dim, kernel_size=5, stride=5, padding=0)
        self.llm_gelu = nn.GELU()
        self.llm_layernorm = nn.LayerNorm(llm_dim)
        self.llm_proj = nn.Linear(llm_dim, hidden_size)
        self.llm_norm = nn.LayerNorm(hidden_size)

        # Motion Context Projections
        self.motion_projs = nn.ModuleList([
            nn.Linear(self.vae_channels, hidden_size) for _ in range(self.num_quantizers)
        ])
        self.motion_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(self.num_quantizers)
        ])

        # Position Encoding
        self.pos_encoding = TemporalPositionalEncoding(hidden_size, max_len=latent_frames)

        # Layer embeddings
        self.layer_embeds = nn.ParameterList([
            nn.Parameter(torch.randn(1, 1, hidden_size) / math.sqrt(hidden_size))
            for _ in range(self.num_quantizers)
        ])

        # Shared Transformer Encoder
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, use_self_attn, dropout)
            for _ in range(connector_depth)
        ])

        # Parallel Prediction Heads (one per layer)
        self.prediction_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, self.vocab_size)
            )
            for _ in range(self.num_quantizers)
        ])

        # Loss
        self.loss_ce = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

    def _prepare_motion_context(
        self,
        prev_indices: torch.Tensor,
        codebook_lookup: callable
    ) -> torch.Tensor:
        """
        Prepare motion history context

        Args:
            prev_indices: [B, N_q, T'] RVQ indices from previous chunk
            codebook_lookup: Function to lookup codebook vectors

        Returns:
            motion_context: [B, T' * N_q, hidden_size]
        """
        B = prev_indices.shape[0]
        T = prev_indices.shape[2]

        embeddings = []

        for q_idx in range(self.num_quantizers):
            indices = prev_indices[:, q_idx, :]  # [B, T']
            feat = codebook_lookup(indices, q_idx)  # [B, T', vae_channels]

            # Project to hidden_size
            feat = feat.to(dtype=self.motion_projs[q_idx].weight.dtype)
            emb = self.motion_projs[q_idx](feat)
            emb = self.motion_norms[q_idx](emb)

            # Add layer embeddings
            emb = emb + self.layer_embeds[q_idx]

            # Add positional encoding
            emb = self.pos_encoding(emb)

            embeddings.append(emb)

        # Concatenate all layers: [B, T' * N_q, hidden_size]
        motion_context = torch.cat(embeddings, dim=1)

        return motion_context

    def _compute_tf_ratio(self, training_progress: float) -> float:
        """Compute teacher forcing ratio"""
        if training_progress < 0.7:
            return 0.95
        else:
            return 0.95 - 0.45 * (training_progress - 0.7) / 0.3

    def forward(
        self,
        llm_hidden_states: torch.Tensor,
        prev_indices: Optional[torch.Tensor],
        target_indices: Optional[torch.Tensor],
        codebook_lookup: callable,
        training_progress: float = 0.0,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Parallel prediction training

        Args:
            llm_hidden_states: [B, chunk_frames=25, llm_dim]
            prev_indices: [B, N_q, T'] or None
            target_indices: [B, N_q, T'] Ground truth
            codebook_lookup: Function(indices, layer_idx) -> features
            training_progress: 0.0-1.0

        Returns:
            total_loss: Scalar
            stats: Dict with metrics
        """
        B = llm_hidden_states.shape[0]
        device = llm_hidden_states.device

        # Downsample LLM hidden states: 25 -> 5
        llm_feat = llm_hidden_states.transpose(1, 2)
        llm_feat = self.llm_conv(llm_feat)
        llm_feat = self.llm_gelu(llm_feat)
        llm_feat = llm_feat.transpose(1, 2)
        llm_feat = self.llm_layernorm(llm_feat)

        llm_feat = self.llm_proj(llm_feat)
        llm_feat = self.llm_norm(llm_feat)
        llm_feat = self.pos_encoding(llm_feat)  # [B, T', hidden_size]

        # Prepare Motion Context
        if prev_indices is None:
            total_context_len = self.latent_frames * self.num_quantizers
            motion_context = torch.zeros(B, total_context_len, self.hidden_size,
                                        device=device, dtype=llm_feat.dtype)
        else:
            motion_context = self._prepare_motion_context(
                prev_indices, codebook_lookup
            )

        # Shift operation: first sample in batch uses zero vector
        zero_context = torch.zeros_like(motion_context[0:1])
        shifted_motion_context = torch.cat([zero_context, motion_context[:-1]], dim=0)

        # Shared Transformer Forward
        x = llm_feat
        for block in self.transformer_blocks:
            x = block(query=x, kv=shifted_motion_context)

        # x: [B, T', hidden_size]

        # Parallel prediction for all RVQ layers
        all_logits = []
        losses = []
        temporal_kl_losses = []

        for q_idx in range(self.num_quantizers):
            logits = self.prediction_heads[q_idx](x)  # [B, T', vocab_size]
            all_logits.append(logits)

            if target_indices is not None:
                target = target_indices[:, q_idx, :]  # [B, T']

                # Classification loss
                loss = self.loss_ce(
                    logits.reshape(-1, self.vocab_size),
                    target.reshape(-1)
                )
                losses.append(loss)

                # Temporal KL Regularization
                if self.temporal_kl_weight > 0 and logits.shape[1] > 1:
                    log_probs = torch.log_softmax(logits, dim=-1)
                    log_p_t = log_probs[:, :-1, :]
                    log_p_t1 = log_probs[:, 1:, :]

                    temporal_kl = torch.nn.functional.kl_div(
                        log_p_t1,
                        log_p_t,
                        log_target=True,
                        reduction='batchmean'
                    )
                    temporal_kl_losses.append(temporal_kl)

        # Average loss
        avg_loss = sum(losses) / self.num_quantizers

        # Add temporal smoothness constraint
        if self.temporal_kl_weight > 0 and len(temporal_kl_losses) > 0:
            avg_temporal_kl = sum(temporal_kl_losses) / len(temporal_kl_losses)
            total_loss = self.loss_weight * (avg_loss + self.temporal_kl_weight * avg_temporal_kl)
        else:
            avg_temporal_kl = torch.tensor(0.0, device=avg_loss.device)
            total_loss = self.loss_weight * avg_loss

        # Statistics
        with torch.no_grad():
            accs = []
            for q_idx in range(self.num_quantizers):
                preds = all_logits[q_idx].argmax(dim=-1)
                target = target_indices[:, q_idx, :]
                acc = (preds == target).float().mean().item()
                accs.append(acc)

            stats = {
                'loss': total_loss.item(),
                'avg_loss': avg_loss.item(),
                'overall_acc': sum(accs) / len(accs),
                'tf_ratio': self._compute_tf_ratio(training_progress),
                'temporal_kl': avg_temporal_kl.item(),
            }

            for q_idx in range(self.num_quantizers):
                stats[f'acc_layer_{q_idx}'] = accs[q_idx]

        return total_loss, stats

    @torch.no_grad()
    def generate_motion(
        self,
        llm_hidden_states_chunk: torch.Tensor,
        prev_indices: Optional[torch.Tensor],
        codebook_lookup: callable,
    ) -> torch.Tensor:
        """
        Parallel inference: predict all RVQ layers at once

        Returns:
            indices: [B, N_q, T']
        """
        self.eval()

        B = llm_hidden_states_chunk.shape[0]
        device = llm_hidden_states_chunk.device

        # Downsample LLM
        llm_feat = llm_hidden_states_chunk.transpose(1, 2)
        llm_feat = self.llm_conv(llm_feat)
        llm_feat = self.llm_gelu(llm_feat)
        llm_feat = llm_feat.transpose(1, 2)
        llm_feat = self.llm_layernorm(llm_feat)

        llm_feat = self.llm_proj(llm_feat)
        llm_feat = self.llm_norm(llm_feat)
        llm_feat = self.pos_encoding(llm_feat)

        # Prepare context
        if prev_indices is None:
            total_context_len = self.latent_frames * self.num_quantizers
            motion_context = torch.zeros(B, total_context_len, self.hidden_size,
                                        device=device, dtype=llm_feat.dtype)
        else:
            motion_context = self._prepare_motion_context(
                prev_indices, codebook_lookup
            )

        # Transformer forward
        x = llm_feat
        for block in self.transformer_blocks:
            x = block(query=x, kv=motion_context)

        # Parallel prediction
        indices_list = []

        for q_idx in range(self.num_quantizers):
            logits = self.prediction_heads[q_idx](x)
            indices = logits.argmax(dim=-1)  # [B, T']
            indices_list.append(indices)

        # Stack: [B, N_q, T']
        unified_indices = torch.stack(indices_list, dim=1)

        return unified_indices
