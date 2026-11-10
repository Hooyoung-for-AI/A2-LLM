"""Paired contiguous motion chunks for RVQ-VAE boundary losses."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class MotionDataset(Dataset):
    def __init__(self, root_dir, chunk_len=25, motion_dim=58, sampling_step=20):
        if chunk_len <= 0 or sampling_step <= 0 or motion_dim <= 0:
            raise ValueError("chunk_len, sampling_step and motion_dim must be positive")
        self.chunk_len = chunk_len
        self.samples = []
        files = sorted(Path(root_dir).rglob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No motion .npy files in {root_dir}")
        for path in files:
            motion = np.load(path, mmap_mode="r", allow_pickle=False)
            if motion.ndim != 2 or motion.shape[1] != motion_dim:
                raise ValueError(f"{path}: expected [T, {motion_dim}], got {motion.shape}")
            for start in range(0, len(motion) - chunk_len + 1, sampling_step):
                self.samples.append((path, start))
        if not self.samples:
            raise ValueError("No sequences long enough for a complete chunk")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, start = self.samples[index]
        motion = np.load(path, mmap_mode="r", allow_pickle=False)
        current = torch.from_numpy(motion[start:start + self.chunk_len].copy()).float()
        # A prior chunk must end exactly where the current one begins.
        is_first = start < self.chunk_len
        previous = current.clone() if is_first else torch.from_numpy(
            motion[start - self.chunk_len:start].copy()).float()
        return {"prev_motion_chunk": previous, "curr_motion_chunk": current,
                "is_first_chunk": is_first}
