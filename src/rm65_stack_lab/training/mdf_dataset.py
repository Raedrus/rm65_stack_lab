"""Dataset utilities for MDF-lite training on multimodal demonstration episodes."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


MODALITY_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "proprioception": ("robot_state.npy", "robot_state.npz", "proprioception.npy"),
    "current_or_force_proxy": ("contact.npy", "force.npy", "current.npy", "current_or_force_proxy.npy"),
    "action": ("action.npy",),
    "reward": ("reward.npy",),
    "privileged_object_state": ("object_state.npy", "privileged_object_state.npy"),
    "partial_depth_or_point_cloud": ("visual_embedding.npy", "partial_depth_or_point_cloud.npy"),
}

NPZ_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "proprioception": ("robot_state", "proprioception"),
    "current_or_force_proxy": ("contact", "force", "current", "current_or_force_proxy"),
    "action": ("action",),
    "reward": ("reward",),
    "privileged_object_state": ("object_state", "privileged_object_state"),
    "partial_depth_or_point_cloud": ("visual_embedding", "partial_depth_or_point_cloud"),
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
    ):
        self.data_dir = Path(data_dir)
        self.modalities = modalities
        self.history_steps = history_steps
        self.prediction_horizon = prediction_horizon
        self.window_steps = history_steps + prediction_horizon
        self.episode_glob = episode_glob
        self.allow_npz_episodes = allow_npz_episodes
        self.episodes: list[EpisodeRecord] = []
        self.samples: list[tuple[int, int]] = []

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
        paths = [Path(path) for path in sorted(glob.glob(str(self.data_dir / self.episode_glob)))]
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


def build_synthetic_dataset(
    output_dir: str | Path,
    *,
    num_episodes: int,
    episode_length: int,
    seed: int = 7,
) -> Path:
    """Write a tiny synthetic low-dimensional dataset for smoke testing."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for episode_idx in range(num_episodes):
        episode_dir = root / f"episode_{episode_idx:05d}"
        episode_dir.mkdir(parents=True, exist_ok=True)

        object_state = np.zeros((episode_length, 6), dtype=np.float32)
        robot_state = np.zeros((episode_length, 12), dtype=np.float32)
        action = np.zeros((episode_length, 4), dtype=np.float32)
        contact = np.zeros((episode_length, 6), dtype=np.float32)
        reward = np.zeros((episode_length, 1), dtype=np.float32)
        visual_embedding = np.zeros((episode_length, 8), dtype=np.float32)

        target = rng.normal(loc=0.0, scale=0.3, size=(3,)).astype(np.float32)
        for t in range(episode_length):
            phase = t / max(episode_length - 1, 1)
            desired_xy = target[:2] * (1.0 - phase)
            desired_z = max(0.0, 0.5 - phase * 0.5)
            pos = np.array([desired_xy[0], desired_xy[1], desired_z], dtype=np.float32)
            vel = rng.normal(scale=0.01, size=(3,)).astype(np.float32)
            grasp = np.array([1.0 - float(phase > 0.8)], dtype=np.float32)

            robot_state[t, 0:3] = pos + rng.normal(scale=0.02, size=(3,))
            robot_state[t, 3:6] = vel
            robot_state[t, 6:9] = pos * 0.5 + rng.normal(scale=0.02, size=(3,))
            robot_state[t, 9:12] = np.concatenate([grasp, np.array([phase, 1.0 - phase], dtype=np.float32)])

            object_state[t, 0:3] = pos + rng.normal(scale=0.01, size=(3,))
            object_state[t, 3:6] = np.array([0.0, 0.0, phase], dtype=np.float32)

            action[t] = np.array(
                [
                    -0.2 * pos[0],
                    -0.2 * pos[1],
                    -0.2 * (pos[2] - 0.05),
                    float(phase > 0.78),
                ],
                dtype=np.float32,
            ) + rng.normal(scale=0.01, size=(4,))

            contact_strength = float(pos[2] < 0.1)
            contact[t] = np.array(
                [
                    contact_strength,
                    contact_strength * pos[0],
                    contact_strength * pos[1],
                    0.5 * contact_strength,
                    0.3 * contact_strength,
                    0.1 * contact_strength,
                ],
                dtype=np.float32,
            ) + rng.normal(scale=0.01, size=(6,))

            reward[t, 0] = 1.0 - np.linalg.norm(object_state[t, 0:3] - np.array([0.0, 0.0, 0.0], dtype=np.float32))
            visual_embedding[t] = np.concatenate(
                [
                    object_state[t, 0:3],
                    robot_state[t, 0:3],
                    np.array([phase, contact_strength], dtype=np.float32),
                ]
            ) + rng.normal(scale=0.02, size=(8,))

        np.save(episode_dir / "object_state.npy", object_state)
        np.save(episode_dir / "robot_state.npy", robot_state)
        np.save(episode_dir / "action.npy", action)
        np.save(episode_dir / "contact.npy", contact)
        np.save(episode_dir / "reward.npy", reward)
        np.save(episode_dir / "visual_embedding.npy", visual_embedding)

    return root
