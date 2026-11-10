import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional

from dataset.data_stats import MOTION_MEAN, MOTION_STD

# ============================================================================
# Basic Building Blocks (Encoder/Decoder Components)
# ============================================================================

def Normalize1D(in_channels, num_groups=8):
    return torch.nn.GroupNorm(num_groups=min(num_groups, in_channels),
                               num_channels=in_channels, eps=1e-6, affine=True)

class ResnetBlock1D(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = Normalize1D(in_channels)
        self.conv1 = torch.nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = Normalize1D(out_channels)
        self.dropout = torch.nn.Dropout(dropout) if dropout > 1e-6 else nn.Identity()
        self.conv2 = torch.nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = torch.nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.nin_shortcut = nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x), inplace=True))
        h = self.conv2(self.dropout(F.silu(self.norm2(h), inplace=True)))
        return self.nin_shortcut(x) + h

# ============================================================================
# Motion Encoder & Decoder (No Downsampling)
# ============================================================================

class MotionEncoder(nn.Module):
    def __init__(self, in_channels, z_channels, ch=128, num_res_blocks=2, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels

        self.conv_in = torch.nn.Conv1d(in_channels, ch, kernel_size=3, stride=1, padding=1)

        self.blocks = nn.ModuleList()
        block_in = ch
        block_out = ch

        for _ in range(num_res_blocks):
            self.blocks.append(ResnetBlock1D(in_channels=block_in, out_channels=block_out, dropout=dropout))
            block_in = block_out

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=block_in, out_channels=block_in, dropout=dropout)
        self.mid.block_2 = ResnetBlock1D(in_channels=block_in, out_channels=block_in, dropout=dropout)

        self.norm_out = Normalize1D(block_in)
        self.conv_out = torch.nn.Conv1d(block_in, z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        if x.dim() == 3 and x.shape[-1] == self.in_channels:
            x = x.transpose(1, 2) # [B, C, T]

        h = self.conv_in(x)

        for block in self.blocks:
            h = block(h)

        h = self.mid.block_2(self.mid.block_1(h))

        h = self.conv_out(F.silu(self.norm_out(h), inplace=True))
        return h

class MotionDecoder(nn.Module):
    def __init__(self, out_channels, z_channels, ch=128, num_res_blocks=2, dropout=0.0):
        super().__init__()

        self.conv_in = torch.nn.Conv1d(z_channels, ch, kernel_size=3, stride=1, padding=1)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=ch, out_channels=ch, dropout=dropout)
        self.mid.block_2 = ResnetBlock1D(in_channels=ch, out_channels=ch, dropout=dropout)

        self.blocks = nn.ModuleList()
        block_in = ch
        block_out = ch

        for _ in range(num_res_blocks):
            self.blocks.append(ResnetBlock1D(in_channels=block_in, out_channels=block_out, dropout=dropout))
            block_in = block_out

        self.norm_out = Normalize1D(block_in)
        self.conv_out = torch.nn.Conv1d(block_in, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, z):
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.block_1(h))

        for block in self.blocks:
            h = block(h)

        h = self.conv_out(F.silu(self.norm_out(h), inplace=True))
        return h.transpose(1, 2) # [B, T, C]

# ============================================================================
# Vector Quantizer (Standard Euclidean VQ with EMA)
# ============================================================================

class VectorQuantizer(nn.Module):
    """
    Standard Vector Quantizer with EMA update and Random Restart.
    """
    def __init__(self, vocab_size, dim, beta=0.25, use_ema=True, decay=0.99, epsilon=1e-5):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.beta = beta
        self.use_ema = use_ema
        self.decay = decay
        self.epsilon = epsilon

        self.embedding = nn.Embedding(vocab_size, dim)
        self.embedding.weight.data.normal_()

        if use_ema:
            self.register_buffer('ema_cluster_size', torch.zeros(vocab_size))
            self.register_buffer('ema_w', torch.randn(vocab_size, dim))
            self.ema_w.data.copy_(self.embedding.weight.data)
            
        # Usage tracking
        self.register_buffer('usage_counter', torch.zeros(vocab_size))

    def forward(self, z):
        # z: [B, C, T] -> [B, T, C] -> [B*T, C]
        z = z.permute(0, 2, 1).contiguous()
        z_flattened = z.view(-1, self.dim)

        # Distances: ||z - e||^2 = z^2 + e^2 - 2ze
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - \
            2 * torch.matmul(z_flattened, self.embedding.weight.t())

        # Find nearest
        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.embedding(min_encoding_indices.long() if min_encoding_indices.dtype != torch.long else min_encoding_indices).view(z.shape)
        
        # Loss
        loss = self.beta * torch.mean((z_q.detach() - z) ** 2) + \
               torch.mean((z_q - z.detach()) ** 2)

        # Straight-through estimator
        z_q = z + (z_q - z).detach()
        
        # Update usage stats
        if self.training:
             with torch.no_grad():
                unique_indices, counts = torch.unique(min_encoding_indices, return_counts=True)
                self.usage_counter[unique_indices] += counts.float()

        # EMA Update
        if self.training and self.use_ema:
            with torch.no_grad():
                encodings = F.one_hot(min_encoding_indices, self.vocab_size).float()
                # Laplace smoothing
                n_total = encodings.sum(0)
                self.ema_cluster_size.data.mul_(self.decay).add_(n_total, alpha=1 - self.decay)
                
                n = self.ema_cluster_size.sum()
                cluster_size = (self.ema_cluster_size + self.epsilon) / (n + self.vocab_size * self.epsilon) * n
                
                dw = torch.matmul(encodings.t(), z_flattened)
                self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)
                
                self.embedding.weight.data.copy_(self.ema_w / cluster_size.unsqueeze(1))

        # Permute back to [B, C, T]
        z_q = z_q.permute(0, 2, 1).contiguous()
        
        return z_q, min_encoding_indices, loss

    def reset_unused_codes(self, z, threshold=1.0):
        """Random restart for unused codes"""
        if not self.training: return 0
        with torch.no_grad():
             # Codes with very low usage
             dead_codes = torch.nonzero(self.usage_counter < threshold).squeeze(1)
             if len(dead_codes) == 0: return 0

             # Sample random inputs to replace dead codes
             z_flattened = z.permute(0, 2, 1).reshape(-1, self.dim)

             # Handle case where dead codes exceed available samples
             num_samples = z_flattened.shape[0]
             num_dead = len(dead_codes)

             if num_dead > num_samples:
                 # If more dead codes than samples, repeat samples cyclically
                 rand_idx = torch.randperm(num_samples)
                 # Repeat the indices to match the number of dead codes
                 rand_idx = rand_idx.repeat((num_dead // num_samples) + 1)[:num_dead]
             else:
                 # Normal case: sample without replacement
                 rand_idx = torch.randperm(num_samples)[:num_dead]

             new_codes = z_flattened[rand_idx]

             self.embedding.weight.data[dead_codes] = new_codes
             if self.use_ema:
                 self.ema_w.data[dead_codes] = new_codes
                 self.ema_cluster_size.data[dead_codes] = 1.0 # Reset count

             self.usage_counter[dead_codes] = 0.0 # Reset counter
             return len(dead_codes)


# ============================================================================
# Residual Vector Quantizer (RVQ)
# ============================================================================

class ResidualVectorQuantizer(nn.Module):
    """
    Cascaded Quantizers. Layer 1 encodes signal, Layer 2 encodes residual, etc.
    Input: [B, C, T]
    Output: quantized [B, C, T], indices [B, N_q, T], loss
    """
    def __init__(self, num_quantizers, vocab_size, dim, beta=0.25, dropout_rate=0.0):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.dropout_rate = dropout_rate
        self.layers = nn.ModuleList([
            VectorQuantizer(vocab_size, dim, beta=beta) for _ in range(num_quantizers)
        ])

    def forward(self, x, return_all_indices=True):
        z_q = 0.0
        residual = x
        all_losses = 0.0
        all_indices = []

        # Quantization Dropout: Randomly drop quantization layers during training
        # to force earlier layers to carry more information.
        n_layers = self.num_quantizers
        if self.training and self.dropout_rate > 0:
            n_layers = int(np.random.choice(range(1, self.num_quantizers + 1)))

        for i, layer in enumerate(self.layers):
            if i < n_layers:
                z_q_i, indices_i, loss_i = layer(residual)
                z_q = z_q + z_q_i
                residual = residual - z_q_i
                all_losses += loss_i
                all_indices.append(indices_i) # indices_i is [B*T]
            else:
                # Padding for dropped layers
                all_indices.append(torch.zeros_like(all_indices[0]))
        
        # Calculate mean loss
        all_losses = all_losses / n_layers

        # Reformat indices: List of [B*T] -> [B, N_q, T]
        if return_all_indices:
            B = x.shape[0]
            T = x.shape[2]
            # Stack: [N_q, B*T]
            indices_stack = torch.stack(all_indices, dim=0) 
            # Reshape: [B, N_q, T]
            indices = indices_stack.view(self.num_quantizers, B, T).permute(1, 0, 2)
        else:
            indices = None

        return z_q, indices, all_losses

    def reset_codes(self, x):
        """Trigger reset for all layers"""
        total_reset = 0
        residual = x
        with torch.no_grad():
            for layer in self.layers:
                # Approximate the residual input for this layer
                # (Note: this is an approximation as we don't re-quantize previous layers here)
                total_reset += layer.reset_unused_codes(residual)
                # Forward to get next residual
                z_q, _, _ = layer(residual)
                residual = residual - z_q
        return total_reset

# ============================================================================
# Main Motion VQVAE Model (RVQ Version)
# ============================================================================

class MotionVQVAE(nn.Module):
    """
    Unified Motion VQVAE with Residual Vector Quantization.

    This class can be used directly or through the DisentangledMotionVQVAE wrapper
    for backward compatibility.
    """
    def __init__(
        self,
        vocab_size=512,
        z_channels=64,
        ch=128,
        motion_dim=58,
        num_quantizers=3,
        num_res_blocks=2,
        dropout=0.1,
        beta=0.25,
        custom_mean=None,
        custom_std=None,
        temporal_group_size=1,
        test_mode=False
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.temporal_group_size = temporal_group_size
        self.vocab_size = vocab_size
        self.num_quantizers = num_quantizers

        actual_motion_dim = motion_dim * temporal_group_size

        self.encoder = MotionEncoder(
            in_channels=actual_motion_dim,
            z_channels=z_channels,
            ch=ch,
            num_res_blocks=num_res_blocks,
            dropout=dropout
        )

        # 2. Residual Quantizer
        self.quantize = ResidualVectorQuantizer(
            num_quantizers=num_quantizers, vocab_size=vocab_size, dim=z_channels, beta=beta
        )

        self.decoder = MotionDecoder(
            out_channels=actual_motion_dim,
            z_channels=z_channels,
            ch=ch,
            num_res_blocks=num_res_blocks,
            dropout=dropout
        )

        self.quant_conv = nn.Conv1d(z_channels, z_channels, 1)
        self.post_quant_conv = nn.Conv1d(z_channels, z_channels, 1)

        # Normalization Stats
        if custom_mean is not None:
            self.register_buffer("motion_mean", torch.tensor(custom_mean).float())
            self.register_buffer("motion_std", torch.tensor(custom_std).float())
        else:
            self.register_buffer("motion_mean", torch.tensor(MOTION_MEAN).float())
            self.register_buffer("motion_std", torch.tensor(MOTION_STD).float())

        # Test mode setup
        if test_mode:
            self.eval()
            for p in self.parameters():
                p.requires_grad = False

    def norm(self, x):
        # x: [B, T, D*G] where D*G = motion_dim * temporal_group_size
        if self.temporal_group_size == 1:
            return (x - self.motion_mean) / self.motion_std
        else:
            # [58] → [290] by repeating: [58, 58, 58, 58, 58]
            expanded_mean = self.motion_mean.repeat(self.temporal_group_size)
            expanded_std = self.motion_std.repeat(self.temporal_group_size)
            return (x - expanded_mean) / expanded_std

    def unnorm(self, x):
        # x: [B, T, D*G]
        if self.temporal_group_size == 1:
            return x * self.motion_std + self.motion_mean
        else:
            expanded_mean = self.motion_mean.repeat(self.temporal_group_size)
            expanded_std = self.motion_std.repeat(self.temporal_group_size)
            return x * expanded_std + expanded_mean

    def _reshape_to_groups(self, x):
        ''
        if self.temporal_group_size == 1:
            return x

        B, T, D = x.shape
        G = self.temporal_group_size

        assert T % G == 0, f"Temporal length {T} must be divisible by group_size {G}"

        # Reshape: [B, T, D] → [B, T//G, G, D] → [B, T//G, G*D]
        T_new = T // G
        x_grouped = x.view(B, T_new, G, D)
        x_grouped = x_grouped.reshape(B, T_new, G * D)

        return x_grouped

    def _unreshape_from_groups(self, x):
        ''
        if self.temporal_group_size == 1:
            return x

        B, T_grouped, D_grouped = x.shape
        G = self.temporal_group_size
        D = self.motion_dim

        # Reshape: [B, T', G*D] → [B, T', G, D] → [B, T'*G, D]
        x_ungrouped = x.view(B, T_grouped, G, D)
        x_ungrouped = x_ungrouped.reshape(B, T_grouped * G, D)

        return x_ungrouped

    def forward(self, x):
        # x: [B, T, D]
        original_T = x.shape[1]
        x_grouped = self._reshape_to_groups(x)

        # Normalize
        x_norm = self.norm(x_grouped)

        # Encode
        z = self.encoder(x_norm) # [B, C, T'']
        z = self.quant_conv(z)

        # Quantize (RVQ)
        z_q, _, vq_loss = self.quantize(z)

        # Decode
        rec = self.decoder(self.post_quant_conv(z_q)) # [B, T', D*G]

        # Unnorm
        rec = self.unnorm(rec)
        rec = self._unreshape_from_groups(rec)

        return rec, None, vq_loss # Usages not returned to simplify

    def encode_to_indices(self, x):
        # x: [B, T, D]
        x_grouped = self._reshape_to_groups(x)  # [B, T', D*G]
        x_norm = self.norm(x_grouped)
        z = self.quant_conv(self.encoder(x_norm))
        _, indices_out, _ = self.quantize(z, return_all_indices=True)
        return indices_out

    def decode_from_indices(self, indices, target_frames=25):
        # indices: [B, N_q, T']
        _, N_q, _ = indices.shape
        z_q = 0.0

        for i in range(N_q):
            idx = indices[:, i, :] # [B, T'']
            idx = idx.long() if idx.dtype != torch.long else idx
            emb = self.quantize.layers[i].embedding(idx).permute(0, 2, 1) # [B, C, T'']
            z_q += emb

        rec = self.decoder(self.post_quant_conv(z_q))  # [B, T', D*G]
        rec = self.unnorm(rec)  # [B, T', D*G]
        rec = self._unreshape_from_groups(rec)  # [B, T, D]

        if rec.shape[1] != target_frames:
            rec = rec.transpose(1, 2)
            rec = F.interpolate(rec, size=target_frames, mode='linear')
            rec = rec.transpose(1, 2)

        return rec


# ============================================================================
# Test Script
# ============================================================================
if __name__ == "__main__":
    print("Testing Unified Residual VQVAE...")
    model = MotionVQVAE(
        num_quantizers=3,
        vocab_size=512,
    )

    B, T, D = 4, 25, 58
    dummy_input = torch.randn(B, T, D)

    # 1. Forward
    rec, info = model(dummy_input)
    print(f"Forward Input: {dummy_input.shape} -> Output: {rec.shape}")
    print(f"Losses: {info}")

    # 2. Encode
    indices = model.motion_to_indices(dummy_input)
    print("Indices Shapes:")
    print(f"  Unified: {indices['expr_indices'].shape} (Batch, Num_Quantizers, Time')")

    # 3. Decode
    rec_decoded = model.indices_to_motion(indices, target_frames=25)
    print(f"Decoded Shape: {rec_decoded.shape}")

    assert rec_decoded.shape == dummy_input.shape
    print("Test Passed.")