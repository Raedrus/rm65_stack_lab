"""DINOv2-based box-crop RGB embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass(slots=True)
class CropBox:
    x0: int
    y0: int
    x1: int
    y1: int


class DinoV2BoxEmbedder:
    """Encode box-aligned RGB crops with a frozen DINOv2 backbone.

    The caller is responsible for providing crop boxes for the primary and target
    boxes. This class intentionally does not try to detect objects from the full image.
    """

    def __init__(
        self,
        *,
        model_name: str = "dinov2_vits14",
        device: str | None = None,
        crop_size: int = 224,
        hub_repo: str = "facebookresearch/dinov2",
    ):
        import torch

        self.torch = torch
        self.model_name = str(model_name)
        self.crop_size = int(crop_size)
        self.hub_repo = str(hub_repo)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = torch.hub.load(
            self.hub_repo,
            self.model_name,
            pretrained=True,
            skip_validation=True,
        )
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.feature_dim = int(self._infer_feature_dim())

    def _infer_feature_dim(self) -> int:
        dummy = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        features = self.encode_crops(dummy, [None])
        return int(features.shape[-1])

    def _extract_crop(self, image: np.ndarray, box: CropBox | None) -> np.ndarray:
        if box is None:
            return np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        h, w = image.shape[:2]
        x0 = int(np.clip(box.x0, 0, max(w - 1, 0)))
        y0 = int(np.clip(box.y0, 0, max(h - 1, 0)))
        x1 = int(np.clip(box.x1, x0 + 1, w))
        y1 = int(np.clip(box.y1, y0 + 1, h))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        return np.array(
            Image.fromarray(crop).resize((self.crop_size, self.crop_size), Image.BILINEAR),
            dtype=np.uint8,
            copy=True,
        )

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim != 3 or image.shape[-1] != 3:
            return np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        if image.size == 0:
            return np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
        return np.array(
            Image.fromarray(np.ascontiguousarray(image)).resize((self.crop_size, self.crop_size), Image.BILINEAR),
            dtype=np.uint8,
            copy=True,
        )

    def _prepare_batch_tensor(self, images: Iterable[np.ndarray]) -> "torch.Tensor":
        torch = self.torch
        batch = []
        for image in images:
            # Keep the NumPy buffer writable before handing it to PyTorch.
            resized = np.ascontiguousarray(self._resize_image(image))
            tensor = torch.from_numpy(resized).to(device=self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            tensor = tensor / 255.0
            tensor = (tensor - self.mean) / self.std
            batch.append(tensor)
        if not batch:
            return torch.zeros((0, 3, self.crop_size, self.crop_size), dtype=torch.float32, device=self.device)
        return torch.cat(batch, dim=0)

    def _to_feature_vector(self, output) -> "torch.Tensor":
        torch = self.torch
        tensor = output
        if isinstance(tensor, dict):
            for key in ("x_norm_clstoken", "cls_token", "x_cls", "embedding"):
                if key in tensor:
                    tensor = tensor[key]
                    break
            else:
                tensor = next(value for value in tensor.values() if isinstance(value, torch.Tensor))
        elif isinstance(tensor, (list, tuple)):
            tensor = next(value for value in tensor if isinstance(value, torch.Tensor))
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
        return tensor.to(dtype=torch.float32)

    def encode_images(self, images: Iterable[np.ndarray]) -> np.ndarray:
        torch = self.torch
        input_batch = self._prepare_batch_tensor(images)
        if input_batch.shape[0] == 0:
            return np.zeros((0, 0), dtype=np.float32)
        with torch.inference_mode():
            output = self.model(input_batch)
            features = self._to_feature_vector(output)
            features = torch.nn.functional.normalize(features, dim=-1)
        return features.detach().cpu().numpy().astype(np.float32)

    def encode_crops(self, image: np.ndarray, boxes: Iterable[CropBox | None]) -> np.ndarray:
        crops = [self._extract_crop(image, box) for box in boxes]
        return self.encode_images(crops)
