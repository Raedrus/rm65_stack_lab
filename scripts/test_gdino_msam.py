#!/usr/bin/env python3
"""
Standalone Vision Deployment Simulator.
Runs with SAM3 only and labels the two detected boxes as:
1. primary box: the one closest to the gripper center in 3D
2. target box: the one resting on the table
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# MATH & GEOMETRY UTILS (Pure Numpy, No IsaacLab)
# ==========================================

def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array([[1.0 - 2.0*(y*y + z*z), 2.0*(x*y - z*w), 2.0*(x*z + y*w)],[2.0*(x*y + z*w), 1.0 - 2.0*(x*x + z*z), 2.0*(y*z - x*w)],[2.0*(x*z - y*w), 2.0*(y*z + x*w), 1.0 - 2.0*(x*x + y*y)]], dtype=np.float32)

def quat_normalize(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float32)
    norm = float(np.linalg.norm(quat))
    return quat / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

def project_world_point_to_image(point_world: np.ndarray, camera_pose_world: np.ndarray, intrinsics: np.ndarray):
    cam_pos = camera_pose_world[:3]
    rot_w_from_c = quat_wxyz_to_rotmat(quat_normalize(camera_pose_world[3:7]))
    point_cam = rot_w_from_c.T @ (point_world.astype(np.float32) - cam_pos.astype(np.float32))
    
    if point_cam[2] <= 1e-6:
        return None
    pixel = intrinsics @ point_cam
    return int(pixel[0] / pixel[2]), int(pixel[1] / pixel[2])

def backproject_masked_points(depth_image: np.ndarray, mask: np.ndarray, camera_pose_world: np.ndarray, intrinsics: np.ndarray):
    depth_sq = depth_image.squeeze() # Solves the (480, 640, 1) broadcast bug!
    valid = mask.astype(bool) & np.isfinite(depth_sq) & (depth_sq > 1e-4)
    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return np.zeros((0, 3), dtype=np.float32)
        
    z = depth_sq[ys, xs]
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    
    x_cam = (xs.astype(np.float32) - cx) * z / fx
    y_cam = (ys.astype(np.float32) - cy) * z / fy
    points_cam = np.stack([x_cam, y_cam, z], axis=1).astype(np.float32)

    rot_w_from_c = quat_wxyz_to_rotmat(camera_pose_world[3:7])
    cam_pos = camera_pose_world[:3].astype(np.float32)
    return (points_cam @ rot_w_from_c.T + cam_pos[None, :]).astype(np.float32)


def alpha_blend_mask(base_image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.6) -> np.ndarray:
    output = base_image.astype(np.float32).copy()
    color_arr = np.asarray(color, dtype=np.float32)
    valid = mask.astype(bool)
    output[valid] = (1.0 - alpha) * output[valid] + alpha * color_arr
    return np.clip(output, 0.0, 255.0).astype(np.uint8)

# ==========================================
# SAM3 PIPELINE
# ==========================================

def _resolve_optional_path(path_str: str | None) -> str | None:
    if not path_str:
        return None
    path = Path(path_str).expanduser()
    return str(path) if path.exists() else None


class SAM3Pipeline:
    def __init__(
        self,
        device="cuda",
        checkpoint_path: str | None = None,
        bpe_path: str | None = None,
        confidence_threshold: float = 0.20,
        amp_dtype: str = "auto",
    ):
        self.device = device
        self.amp_dtype = amp_dtype

        local_ckpt = _resolve_optional_path(checkpoint_path) or _resolve_optional_path("weights/sam3.1_multiplex.pt")
        local_bpe = _resolve_optional_path(bpe_path) or _resolve_optional_path("sam3/assets/bpe_simple_vocab_16e6.txt.gz")

        print("Loading SAM3...")
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if local_ckpt is None:
            print("SAM3 checkpoint not found locally at weights/sam3.pt, trying HuggingFace cache/download.")

        try:
            self.model = build_sam3_image_model(
                checkpoint_path=local_ckpt,
                bpe_path=local_bpe,
                load_from_HF=local_ckpt is None,
                device=device,
                eval_mode=True,
                enable_segmentation=True,
                enable_inst_interactivity=False,
                compile=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load SAM3. Pass --sam3-checkpoint /path/to/sam3.pt "
                "or place the checkpoint at weights/sam3.pt."
            ) from exc

        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=confidence_threshold)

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

        print(f"Running SAM3 inference with CUDA autocast dtype={dtype}.")
        return torch.autocast(device_type="cuda", dtype=dtype)

    def get_candidate_masks(self, image_rgb: np.ndarray, text_prompt="box"):
        image = Image.fromarray(image_rgb)
        with self._autocast_context():
            state = self.processor.set_image(image)
            state = self.processor.set_text_prompt(prompt=text_prompt, state=state)

        if "masks" not in state or len(state["masks"]) == 0:
            return []

        masks = state["masks"].detach().to(dtype=torch.bool).cpu().numpy()
        boxes = state["boxes"].detach().to(dtype=torch.float32).cpu().numpy()
        scores = state["scores"].detach().to(dtype=torch.float32).cpu().numpy()

        candidate_masks = []
        for mask, score, box in zip(masks, scores, boxes):
            mask_2d = np.squeeze(mask).astype(bool)
            candidate_masks.append({
                "mask": mask_2d,
                "score": float(score),
                "box": box
            })

        candidate_masks.sort(key=lambda item: item["score"], reverse=True)
        return candidate_masks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-dir", type=str, required=True)
    parser.add_argument("--step", type=int, default=150)
    parser.add_argument("--text-prompt", type=str, default="box")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sam3-checkpoint", type=str, default=None)
    parser.add_argument("--sam3-bpe", type=str, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=0.20)
    parser.add_argument("--amp-dtype", type=str, choices=["auto", "bfloat16", "float16", "none"], default="auto")
    parser.add_argument("--primary-max-dist", type=float, default=0.35)
    parser.add_argument("--table-z-min", type=float, default=0.40)
    parser.add_argument("--table-z-max", type=float, default=0.70)
    args = parser.parse_args()

    pipeline = SAM3Pipeline(
        device=args.device,
        checkpoint_path=args.sam3_checkpoint,
        bpe_path=args.sam3_bpe,
        confidence_threshold=args.confidence_threshold,
        amp_dtype=args.amp_dtype,
    )

    step = args.step
    ep_dir = args.episode_dir
    print(f"\nLoading data from {ep_dir} at step {step}...")
    
    image_path = Path(ep_dir) / "head_rgb" / f"frame_{step:05d}.png"
    image_rgb = np.array(Image.open(image_path).convert("RGB"))
    depth_map = np.load(f"{ep_dir}/head_depth_raw/depth_{step:05d}.npy")
    
    intrinsics = np.load(f"{ep_dir}/head_camera_intrinsics.npy")
    cam_poses = np.load(f"{ep_dir}/head_camera_pose_world.npy")
    ee_poses = np.load(f"{ep_dir}/ee_pose_world.npy") 
    
    cam_pose = cam_poses[step]
    left_ee = ee_poses[step, 0:7]
    right_ee = ee_poses[step, 7:14]
    
    # 1. Proprioception
    gripper_center_3d = 0.5 * (left_ee[:3] + right_ee[:3])
    gripper_pixel = project_world_point_to_image(gripper_center_3d, cam_pose, intrinsics)
    
    print(f"Gripper 3D Pos: {gripper_center_3d}")

    # 2. Get candidate masks using SAM3 text grounding
    print(f"Extracting masks with SAM3 using prompt: {args.text_prompt!r}")
    candidate_masks = pipeline.get_candidate_masks(image_rgb, text_prompt=args.text_prompt)

    primary_mask = None
    primary_index = None
    target_mask = None
    target_index = None
    best_primary_dist = float(args.primary_max_dist)
    mask_logs = []

    print(f"SAM3 returned {len(candidate_masks)} candidate masks.")

    # --- STEP A: Find the Primary Box (3D Proximity) ---
    for i, candidate in enumerate(candidate_masks):
        m = candidate["mask"]
        pts_3d = backproject_masked_points(depth_map, m, cam_pose, intrinsics)

        if len(pts_3d) > 0:
            distances = np.linalg.norm(pts_3d - gripper_center_3d, axis=1)
            min_dist = np.min(distances)
            box = candidate["box"]
            mask_logs.append(
                f"Mask {i}: score={candidate['score']:.3f}, "
                f"closest_gripper_dist={min_dist:.3f}m, "
                f"box=[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]"
            )
            if min_dist < best_primary_dist:
                best_primary_dist = min_dist
                primary_mask = m
                primary_index = i

    if primary_mask is not None:
        mask_logs.append(f"Selected primary mask {primary_index} via 3D proximity ({best_primary_dist:.3f}m from gripper).")

        # --- STEP B: Find the Target Box (Table Geometry) ---
        best_target_score = 0.0
        for i, candidate in enumerate(candidate_masks):
            m = candidate["mask"]
            if np.array_equal(m, primary_mask) or m.sum() < 50:
                continue

            pts_3d = backproject_masked_points(depth_map, m, cam_pose, intrinsics)
            if len(pts_3d) == 0:
                continue

            median_z = float(np.median(pts_3d[:, 2]))
            box = candidate["box"]
            mask_logs.append(
                f"Mask {i}: median_world_z={median_z:.3f}m, score={candidate['score']:.3f}, "
                f"box=[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]"
            )

            # Is it resting on the table?
            if args.table_z_min < median_z < args.table_z_max:
                if candidate["score"] > best_target_score:
                    best_target_score = candidate["score"]
                    target_mask = m
                    target_index = i

        if target_mask is not None:
            mask_logs.append(f"Selected target mask {target_index} as the table box.")
        else:
            mask_logs.append("WARNING: No target box found on the table.")
    else:
        mask_logs.append(
            f"WARNING: No mask found within {args.primary_max_dist:.2f}m of the 3D gripper position."
        )

    # --- 3. VISUALIZATION ---
    print("\n--- Mask Evaluation Logs ---")
    for log in mask_logs:
        print(log)

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle("Real-World Deployment: SAM3 Box Identification", fontsize=16)

    axs[0].imshow(image_rgb)
    if gripper_pixel and (0 <= gripper_pixel[0] < image_rgb.shape[1]) and (0 <= gripper_pixel[1] < image_rgb.shape[0]):
        axs[0].plot(gripper_pixel[0], gripper_pixel[1], marker='*', color='yellow', markersize=15)

    for i, candidate in enumerate(candidate_masks[:8]):
        x1, y1, x2, y2 = candidate["box"]
        color = "white"
        if i == primary_index:
            color = "red"
        elif i == target_index:
            color = "lime"
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2)
        axs[0].add_patch(rect)
        axs[0].text(x1, max(0, y1 - 6), f"{i}:{candidate['score']:.2f}", color=color, fontsize=9, backgroundcolor="black")

    axs[0].set_title("1. RGB + Gripper + SAM3 Candidate Boxes")
    axs[0].axis('off')
    
    final_overlay = image_rgb.copy()
    if primary_mask is not None:
        final_overlay = alpha_blend_mask(final_overlay, primary_mask, (255, 0, 0), alpha=0.6)
        
    if target_mask is not None:
        final_overlay = alpha_blend_mask(final_overlay, target_mask, (0, 255, 0), alpha=0.6)
        
    axs[1].imshow(final_overlay)
    axs[1].set_title("2. Selected Masks (Red = Primary, Green = Target Box)")
    axs[1].axis('off')
    
    plt.tight_layout()
    plt.savefig("deployment_sam3_boxes.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
