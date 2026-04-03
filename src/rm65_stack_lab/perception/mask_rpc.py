"""Trusted-local socket RPC helpers for mask inference."""

from __future__ import annotations

import pickle
import socket
import struct
from typing import Any

import numpy as np


_HEADER = struct.Struct("!Q")


def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(num_bytes)
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Socket closed while receiving payload.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_object(sock: socket.socket, payload: Any) -> None:
    blob = pickle.dumps(payload, protocol=5)
    sock.sendall(_HEADER.pack(len(blob)))
    sock.sendall(blob)


def recv_object(sock: socket.socket) -> Any:
    header = _recv_exact(sock, _HEADER.size)
    (payload_size,) = _HEADER.unpack(header)
    payload = _recv_exact(sock, int(payload_size))
    return pickle.loads(payload)


class MaskRPCClient:
    """Simple per-request TCP client for local mask inference."""

    def __init__(self, *, host: str, port: int, timeout_sec: float = 2.0):
        self.host = str(host)
        self.port = int(port)
        self.timeout_sec = float(timeout_sec)

    def infer(
        self,
        *,
        image_rgb: np.ndarray,
        depth_map: np.ndarray,
        camera_pose_world: np.ndarray,
        intrinsics: np.ndarray,
        gripper_center_world: np.ndarray,
        text_prompt: str,
        primary_max_dist: float,
        table_z_min: float,
        table_z_max: float,
    ) -> dict[str, Any]:
        request = {
            "image_rgb": np.asarray(image_rgb, dtype=np.uint8),
            "depth_map": np.asarray(depth_map, dtype=np.float32),
            "camera_pose_world": np.asarray(camera_pose_world, dtype=np.float32),
            "intrinsics": np.asarray(intrinsics, dtype=np.float32),
            "gripper_center_world": np.asarray(gripper_center_world, dtype=np.float32),
            "text_prompt": str(text_prompt),
            "primary_max_dist": float(primary_max_dist),
            "table_z_min": float(table_z_min),
            "table_z_max": float(table_z_max),
        }
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as sock:
                sock.settimeout(self.timeout_sec)
                send_object(sock, request)
                return recv_object(sock)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
