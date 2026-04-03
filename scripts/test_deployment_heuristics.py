#!/usr/bin/env python3
"""
Standalone Deployment Simulator.
Tests the Grounded-SAM-2 (Grounding DINO + SAM 2) pipeline for finding boxes.
Uses ONLY: RGB, Depth, Camera Matrices, and the Robot's End-Effector pose.
"""

import argparse
import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# MATH & GEOMETRY UTILS
# ==========================================

def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array([[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],[2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],[2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)]], 
                    dtype=np.float32)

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
    depth_sq = depth_image.squeeze()  # FIX: Removes trailing dimension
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


# ==========================================
# GROUNDED SAM 2 PIPELINE
# ==========================================

class GroundedSAM2Pipeline:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading Grounding DINO...")
        # Note: You must have groundingdino and sam2 installed
        from groundingdino.util.inference import load_model as load_gdino
        import groundingdino.datasets.transforms as T
        
        # Adjust paths to where you downloaded the weights!
        self.gdino = load_gdino("/home/rae/rm65_stack_lab/third_party/Grounded-SAM-2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py", 
                                "/home/rae/rm65_stack_lab/weights/groundingdino_swint_ogc.pth").to(device)
        
        print("Loading SAM 2...")
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        
        sam2_model = build_sam2("sam2_hiera_t.yaml", "/home/rae/rm65_stack_lab/weights/sam2_hiera_tiny.pt", device=device)
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)
        
        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225]),
        ])

    def get_candidate_masks(self, image_rgb: np.ndarray, text_prompt="box"):
        h, w = image_rgb.shape[:2]
        
        # 1. Run Grounding DINO
        from groundingdino.util.inference import predict
        img_transformed, _ = self.transform(Image.fromarray(image_rgb), None)
        
        boxes_norm, logits, _ = predict(
            model=self.gdino,
            image=img_transformed.to(self.device),
            caption=text_prompt,
            box_threshold=0.3,
            text_threshold=0.25
        )
        
        if len(boxes_norm) == 0:
            return []
            
        # Convert normalized [cx, cy, w, h] to absolute[x1, y1, x2, y2]
        boxes_norm = boxes_norm.cpu().numpy()
        boxes_abs = np.zeros_like(boxes_norm)
        boxes_abs[:, 0] = (boxes_norm[:, 0] - boxes_norm[:, 2]/2) * w
        boxes_abs[:, 1] = (boxes_norm[:, 1] - boxes_norm[:, 3]/2) * h
        boxes_abs[:, 2] = (boxes_norm[:, 0] + boxes_norm[:, 2]/2) * w
        boxes_abs[:, 3] = (boxes_norm[:, 1] + boxes_norm[:, 3]/2) * h
        
        # 2. Run SAM 2
        self.sam2_predictor.set_image(image_rgb)
        masks, scores, _ = self.sam2_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes_abs,
            multimask_output=False
        )
        
        candidate_masks =[]
        for i in range(len(masks)):
            candidate_masks.append({
                "mask": masks[i][0].astype(np.uint8),
                "score": scores[i][0]
            })
            
        return candidate_masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-dir", type=str, required=True)
    parser.add_argument("--step", type=int, default=2)
    args = parser.parse_args()

    pipeline = GroundedSAM2Pipeline()

    step = args.step
    ep_dir = args.episode_dir
    print(f"\nLoading data from {ep_dir} at step {step}...")
    
    image_bgr = cv2.imread(f"{ep_dir}/head_rgb/frame_{step:05d}.png")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    depth_map = np.load(f"{ep_dir}/head_depth_raw/depth_{step:05d}.npy")
    
    intrinsics = np.load(f"{ep_dir}/head_camera_intrinsics.npy")
    cam_poses = np.load(f"{ep_dir}/head_camera_pose_world.npy")
    ee_poses = np.load(f"{ep_dir}/ee_pose_world.npy") 
    
    cam_pose = cam_poses[step]
    left_ee = ee_poses[step, 0:7]
    right_ee = ee_poses[step, 7:14]
    
    gripper_center_3d = 0.5 * (left_ee[:3] + right_ee[:3])
    gripper_pixel = project_world_point_to_image(gripper_center_3d, cam_pose, intrinsics)
    
    print(f"Gripper 3D Pos: {gripper_center_3d}")

    print("Extracting candidate masks with Grounded SAM 2...")
    candidate_masks = pipeline.get_candidate_masks(image_rgb, text_prompt="box")
    
    primary_mask = None
    target_mask = None
    best_primary_dist = 0.35 # Max allowed distance from hand to mask
    mask_logs =[]

    # --- STEP A: Find the Primary Box (3D Proximity) ---
    for i, candidate in enumerate(candidate_masks):
        m = candidate["mask"]
        pts_3d = backproject_masked_points(depth_map, m, cam_pose, intrinsics)
        
        if len(pts_3d) > 0:
            distances = np.linalg.norm(pts_3d - gripper_center_3d, axis=1)
            min_dist = np.min(distances)
            
            if min_dist < best_primary_dist:
                best_primary_dist = min_dist
                primary_mask = m

    if primary_mask is not None:
        mask_logs.append(f"Found Primary Box via 3D proximity (Closest point is {best_primary_dist:.3f}m from gripper).")
        
        # --- STEP B: Find the Target Box (Table Geometry) ---
        best_target_score = 0.0
        
        for i, candidate in enumerate(candidate_masks):
            m = candidate["mask"]
            if np.array_equal(m, primary_mask) or m.sum() < 50:
                continue
                
            pts_3d = backproject_masked_points(depth_map, m, cam_pose, intrinsics)
            median_z = np.median(pts_3d[:, 2]) if len(pts_3d) > 0 else 0.0
            
            mask_logs.append(f"Mask {i}: Median Z-Height = {median_z:.2f}m")
            
            # Is it resting on the table? (Z between 0.40m and 0.70m)
            if 0.40 < median_z < 0.70:
                if candidate["score"] > best_target_score:
                    best_target_score = candidate["score"]
                    target_mask = m
                    
        if target_mask is not None:
            mask_logs.append("-> Selected Target Box (Resting on Table).")
        else:
            mask_logs.append("WARNING: No target box found on the table.")
    else:
        mask_logs.append("WARNING: No mask found within 35cm of the 3D gripper position.")

    # --- 3. VISUALIZATION ---
    print("\n--- Mask Evaluation Logs ---")
    for log in mask_logs:
        print(log)

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle("Real-World Deployment: Grounded SAM 2 Inference", fontsize=16)
    
    axs[0].imshow(image_rgb)
    if gripper_pixel and (0 <= gripper_pixel[0] < image_rgb.shape[1]) and (0 <= gripper_pixel[1] < image_rgb.shape[0]):
        axs[0].plot(gripper_pixel[0], gripper_pixel[1], marker='*', color='yellow', markersize=15)
        
    axs[0].set_title("1. Original RGB + Gripper Projection")
    axs[0].axis('off')
    
    final_overlay = image_rgb.copy()
    if primary_mask is not None:
        red_layer = np.zeros_like(image_rgb)
        red_layer[primary_mask.astype(bool)] =[255, 0, 0]
        final_overlay = cv2.addWeighted(final_overlay, 1.0, red_layer, 0.6, 0)
        
    if target_mask is not None:
        green_layer = np.zeros_like(image_rgb)
        green_layer[target_mask.astype(bool)] = [0, 255, 0]
        final_overlay = cv2.addWeighted(final_overlay, 1.0, green_layer, 0.6, 0)
        
    axs[1].imshow(final_overlay)
    axs[1].set_title("2. Selected Masks (Red = Primary, Green = Target Box)")
    axs[1].axis('off')
    
    plt.tight_layout()
    plt.savefig("deployment_grounded_sam2_test.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()