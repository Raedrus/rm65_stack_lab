#!/usr/bin/env python3
"""Local SAM3 socket server for real-time box mask inference."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import socketserver
import sys
import traceback

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
THIRD_PARTY_SAM3_DIR = REPO_ROOT / "third_party" / "sam3"
for path in (SRC_DIR, THIRD_PARTY_SAM3_DIR):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rm65_stack_lab.perception.mask_rpc import recv_object, send_object


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quat_normalize(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float32)
    norm = float(np.linalg.norm(quat))
    return quat / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def backproject_masked_points(
    depth_image: np.ndarray,
    mask: np.ndarray,
    camera_pose_world: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    depth_sq = np.asarray(depth_image, dtype=np.float32).squeeze()
    valid = np.asarray(mask).astype(bool) & np.isfinite(depth_sq) & (depth_sq > 1e-4)
    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    z = depth_sq[ys, xs]
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    x_cam = (xs.astype(np.float32) - cx) * z / max(fx, 1e-6)
    y_cam = (ys.astype(np.float32) - cy) * z / max(fy, 1e-6)
    points_cam = np.stack([x_cam, y_cam, z], axis=1).astype(np.float32)

    rot_w_from_c = quat_wxyz_to_rotmat(camera_pose_world[3:7])
    cam_pos = camera_pose_world[:3].astype(np.float32)
    return (points_cam @ rot_w_from_c.T + cam_pos[None, :]).astype(np.float32)


def _resolve_optional_path(path_str: str | None) -> str | None:
    if not path_str:
        return None
    path = Path(path_str).expanduser()
    return str(path) if path.exists() else None


class SAM3Pipeline:
    def __init__(
        self,
        *,
        device: str,
        checkpoint_path: str | None,
        bpe_path: str | None,
        confidence_threshold: float,
        amp_dtype: str,
    ):
        self.device = str(device)
        self.amp_dtype = str(amp_dtype)

        local_ckpt = _resolve_optional_path(checkpoint_path) or _resolve_optional_path(str(REPO_ROOT / "weights" / "sam3.pt"))
        local_bpe = _resolve_optional_path(bpe_path) or _resolve_optional_path(str(REPO_ROOT / "third_party" / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"))

        print("Loading SAM3 for socket server...", flush=True)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.model = build_sam3_image_model(
            checkpoint_path=local_ckpt,
            bpe_path=local_bpe,
            load_from_HF=local_ckpt is None,
            device=self.device,
            eval_mode=True,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        self.processor = Sam3Processor(self.model, device=self.device, confidence_threshold=float(confidence_threshold))

    def _autocast_context(self):
        if self.device != "cuda" or not torch.cuda.is_available():
            return nullcontext()
        if self.amp_dtype == "none":
            return nullcontext()
        if self.amp_dtype == "float16":
            dtype = torch.float16
        elif self.amp_dtype == "bfloat16":
            dtype = torch.bfloat16
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def get_candidate_masks(self, image_rgb: np.ndarray, text_prompt: str) -> list[dict[str, object]]:
        image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        with self._autocast_context():
            state = self.processor.set_image(image)
            state = self.processor.set_text_prompt(prompt=str(text_prompt), state=state)

        if "masks" not in state or len(state["masks"]) == 0:
            return []

        masks = state["masks"].detach().to(dtype=torch.bool).cpu().numpy()
        boxes = state["boxes"].detach().to(dtype=torch.float32).cpu().numpy()
        scores = state["scores"].detach().to(dtype=torch.float32).cpu().numpy()
        candidates: list[dict[str, object]] = []
        for mask, score, box in zip(masks, scores, boxes):
            candidates.append(
                {
                    "mask": np.squeeze(mask).astype(np.uint8),
                    "score": float(score),
                    "box": np.asarray(box, dtype=np.float32),
                }
            )
        candidates.sort(key=lambda item: float(item["score"]), reverse=True)
        return candidates


def infer_masks(
    pipeline: SAM3Pipeline,
    request: dict[str, object],
) -> dict[str, object]:
    image_rgb = np.asarray(request["image_rgb"], dtype=np.uint8)
    depth_map = np.asarray(request["depth_map"], dtype=np.float32)
    camera_pose_world = np.asarray(request["camera_pose_world"], dtype=np.float32)
    intrinsics = np.asarray(request["intrinsics"], dtype=np.float32)
    gripper_center_world = np.asarray(request["gripper_center_world"], dtype=np.float32)
    text_prompt = str(request.get("text_prompt", "box"))
    primary_max_dist = float(request.get("primary_max_dist", 0.35))
    table_z_min = float(request.get("table_z_min", 0.40))
    table_z_max = float(request.get("table_z_max", 0.70))

    candidates = pipeline.get_candidate_masks(image_rgb, text_prompt=text_prompt)
    primary_mask = None
    target_mask = None
    primary_score = 0.0
    target_score = 0.0
    primary_index = None
    target_index = None
    best_primary_dist = primary_max_dist
    logs: list[str] = []

    for idx, candidate in enumerate(candidates):
        mask = np.asarray(candidate["mask"], dtype=np.uint8)
        points_world = backproject_masked_points(depth_map, mask, camera_pose_world, intrinsics)
        if len(points_world) == 0:
            continue
        distances = np.linalg.norm(points_world - gripper_center_world[None, :], axis=1)
        min_dist = float(np.min(distances))
        logs.append(f"mask {idx}: closest_gripper_dist={min_dist:.3f} score={float(candidate['score']):.3f}")
        if min_dist < best_primary_dist:
            best_primary_dist = min_dist
            primary_mask = mask
            primary_score = float(candidate["score"])
            primary_index = idx

    if primary_mask is not None:
        for idx, candidate in enumerate(candidates):
            mask = np.asarray(candidate["mask"], dtype=np.uint8)
            if np.array_equal(mask, primary_mask) or int(mask.sum()) < 50:
                continue
            points_world = backproject_masked_points(depth_map, mask, camera_pose_world, intrinsics)
            if len(points_world) == 0:
                continue
            median_z = float(np.median(points_world[:, 2]))
            logs.append(f"mask {idx}: median_world_z={median_z:.3f} score={float(candidate['score']):.3f}")
            if table_z_min < median_z < table_z_max and float(candidate["score"]) > target_score:
                target_mask = mask
                target_score = float(candidate["score"])
                target_index = idx

    return {
        "ok": True,
        "primary_mask": None if primary_mask is None else np.asarray(primary_mask, dtype=np.uint8),
        "target_mask": None if target_mask is None else np.asarray(target_mask, dtype=np.uint8),
        "primary_score": float(primary_score),
        "target_score": float(target_score),
        "primary_index": primary_index,
        "target_index": target_index,
        "num_candidates": int(len(candidates)),
        "logs": logs,
    }


class _MaskRPCHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            request = recv_object(self.request)
            response = infer_masks(self.server.pipeline, request)
        except Exception as exc:
            response = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        send_object(self.request, response)


class _MaskTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, pipeline: SAM3Pipeline):
        super().__init__(server_address, RequestHandlerClass)
        self.pipeline = pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local SAM3 socket server for mask inference.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5567)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sam3-checkpoint", type=str, default=None)
    parser.add_argument("--sam3-bpe", type=str, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=0.20)
    parser.add_argument("--amp-dtype", type=str, choices=["auto", "bfloat16", "float16", "none"], default="auto")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    pipeline = SAM3Pipeline(
        device=str(args.device),
        checkpoint_path=args.sam3_checkpoint,
        bpe_path=args.sam3_bpe,
        confidence_threshold=float(args.confidence_threshold),
        amp_dtype=str(args.amp_dtype),
    )
    with _MaskTCPServer((str(args.host), int(args.port)), _MaskRPCHandler, pipeline) as server:
        print(f"SAM3 mask server listening on {args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
