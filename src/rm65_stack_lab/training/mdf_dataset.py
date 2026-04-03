"""Dataset utilities for MDF-lite training on multimodal demonstration episodes."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# Raw arrays that can be loaded directly from an episode directory.
MODALITY_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "proprioception": ("robot_state.npy", "robot_state.npz", "proprioception.npy"),
    "current_or_force_proxy": ("contact.npy", "force.npy", "current.npy", "current_or_force_proxy.npy"),
    "action": ("action.npy",),
    "reward": ("reward.npy",),
    "privileged_object_state": ("object_state.npy", "privileged_object_state.npy"),
    "rgb_embedding": ("rgb_embedding.npy",),
    "partial_depth_or_point_cloud": ("visual_embedding.npy", "partial_depth_or_point_cloud.npy"),
    "actor_observation": ("actor_observation.npy",),
    "joint_pos": ("joint_pos.npy",),
    "joint_torque": ("joint_torque.npy",),
    "ee_pose_body": ("ee_pose_body.npy",),
    "target_point": ("target_point_world.npy",),
    "phase": ("phase.npy",),
}

# Same modality aliases for optional single-file ``.npz`` episodes.
NPZ_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "proprioception": ("robot_state", "proprioception"),
    "current_or_force_proxy": ("contact", "force", "current", "current_or_force_proxy"),
    "action": ("action",),
    "reward": ("reward",),
    "privileged_object_state": ("object_state", "privileged_object_state"),
    "rgb_embedding": ("rgb_embedding",),
    "partial_depth_or_point_cloud": ("visual_embedding", "partial_depth_or_point_cloud"),
    "actor_observation": ("actor_observation",),
    "joint_pos": ("joint_pos",),
    "joint_torque": ("joint_torque",),
    "ee_pose_body": ("ee_pose_body",),
    "target_point": ("target_point_world", "target_point"),
    "phase": ("phase",),
}

def _as_2d_float(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        return array[:, None]
    if array.ndim == 2:
        return array
    raise ValueError(f"Expected a 1D or 2D array, got shape {array.shape}")

def _load_modality_from_dir(episode_dir: Path, modality: str) -> np.ndarray:
    for name in MODALITY_FILE_CANDIDATES[modality]:
        path = episode_dir / name
        if path.exists():
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as data:
                    key = list(data.keys())[0]
                    return _as_2d_float(data[key])
            return _as_2d_float(np.load(path, allow_pickle=False))
    raise FileNotFoundError(f"Missing modality '{modality}' in {episode_dir}")

def _load_modality_from_npz(episode_path: Path, modality: str) -> np.ndarray:
    with np.load(episode_path, allow_pickle=False) as data:
        for key in NPZ_KEY_CANDIDATES[modality]:
            if key in data:
                return _as_2d_float(data[key])
    raise FileNotFoundError(f"Missing modality '{modality}' in {episode_path}")

@dataclass(slots=True)
class EpisodeRecord:
    path: str
    length: int
    arrays: dict[str, np.ndarray]

class MDFWindowDataset(Dataset):
    """Slides fixed windows over multimodal demonstration episodes."""

    def __init__(
        self,
        data_dir: str | Path,
        modalities: list[str],
        history_steps: int,
        prediction_horizon: int,
        episode_glob: str = "episode_*",
        allow_npz_episodes: bool = True,
        rng_seed: int = 7,
    ):
        self.data_dir = Path(data_dir)
        self.modalities = modalities
        self.history_steps = history_steps
        self.prediction_horizon = prediction_horizon
        self.window_steps = history_steps + prediction_horizon
        self.episode_glob = episode_glob
        self.allow_npz_episodes = allow_npz_episodes
        self.rng = np.random.default_rng(int(rng_seed))
        self.episodes: list[EpisodeRecord] =[]
        self.samples: list[tuple[int, int]] =[]

        self._load_episodes()
        if not self.episodes:
            raise ValueError(
                f"No valid MDF episodes found in {self.data_dir}. "
                "Expected episode_* dirs or .npz files with aligned modality arrays."
            )
        self.modality_dims = {name: int(self.episodes[0].arrays[name].shape[-1]) for name in self.modalities}
        self.stats = self._compute_stats()
        self.num_windows = len(self.samples)

    def _discover_episode_paths(self) -> list[Path]:
        paths =[Path(path) for path in sorted(glob.glob(str(self.data_dir / self.episode_glob)))]
        if self.allow_npz_episodes:
            paths.extend(sorted(self.data_dir.glob("*.npz")))
        return paths

    def _load_episodes(self):
        for path in self._discover_episode_paths():
            arrays: dict[str, np.ndarray] = {}
            try:
                for modality in self.modalities:
                    if path.is_dir():
                        arrays[modality] = _load_modality_from_dir(path, modality)
                    else:
                        arrays[modality] = _load_modality_from_npz(path, modality)
            except FileNotFoundError:
                continue

            lengths = {array.shape[0] for array in arrays.values()}
            if len(lengths) != 1:
                continue
            length = next(iter(lengths))
            if length < self.window_steps:
                continue

            if self.episodes:
                for modality in self.modalities:
                    if arrays[modality].shape[-1] != self.episodes[0].arrays[modality].shape[-1]:
                        raise ValueError(
                            f"Modality '{modality}' has inconsistent dims: "
                            f"{arrays[modality].shape[-1]} vs {self.episodes[0].arrays[modality].shape[-1]}"
                        )

            episode_idx = len(self.episodes)
            self.episodes.append(EpisodeRecord(path=str(path), length=length, arrays=arrays))
            for start in range(0, length - self.window_steps + 1):
                self.samples.append((episode_idx, start))

    def _compute_stats(self) -> dict[str, dict[str, np.ndarray]]:
        stats: dict[str, dict[str, np.ndarray]] = {}
        for modality in self.modalities:
            concat = np.concatenate([episode.arrays[modality] for episode in self.episodes], axis=0).astype(np.float32)
            mean = concat.mean(axis=0).astype(np.float32)
            std = concat.std(axis=0).clip(min=1e-6).astype(np.float32)
            stats[modality] = {"mean": mean, "std": std}
        return stats

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_idx, start = self.samples[index]
        episode = self.episodes[episode_idx]
        end = start + self.window_steps
        batch: dict[str, torch.Tensor] = {}
        for modality in self.modalities:
            array = episode.arrays[modality][start:end]
            mean = self.stats[modality]["mean"]
            std = self.stats[modality]["std"]
            norm = (array - mean) / std
            batch[modality] = torch.from_numpy(norm.astype(np.float32))
        return batch