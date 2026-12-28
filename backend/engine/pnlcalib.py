"""PnLCalib camera calibration (HRNetv2 keypoint + line models).

Vendored inference code lives in third_party/pnlcalib (GPL-2.0-or-later);
weights SV_kp + SV_lines are CC BY 4.0 from the PnLCalib release.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .pitch import PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M
from .project import pitch_to_image
from .types import Keypoints

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "third_party" / "pnlcalib"
WEIGHTS_DIR = ROOT / "models" / "pnlcalib"
KP_THRESHOLD = 0.3434
LINE_THRESHOLD = 0.7867
INPUT_SIZE = (540, 960)  # (h, w)
VIRTUAL_CONF = 0.9
OFF_FRAME_KEEP = 0.25


def available() -> bool:
    return (WEIGHTS_DIR / "SV_kp").exists() and (WEIGHTS_DIR / "SV_lines").exists()


def camera_to_homography(P: np.ndarray) -> np.ndarray:
    centre = np.array(
        [[1.0, 0.0, -PITCH_LENGTH_M / 2], [0.0, 1.0, -PITCH_WIDTH_M / 2], [0.0, 0.0, 1.0]]
    )
    H = P[:, [0, 1, 3]] @ centre
    return H / H[2, 2]


def homography_to_keypoints(H_p2i: np.ndarray, image_shape: tuple[int, ...]) -> Keypoints:
    h, w = image_shape[:2]
    xy = pitch_to_image(H_p2i, VERTICES_M)
    in_front = (np.column_stack([VERTICES_M, np.ones(len(VERTICES_M))]) @ H_p2i[2]) > 0
    mx, my = OFF_FRAME_KEEP * w, OFF_FRAME_KEEP * h
    near = (xy[:, 0] >= -mx) & (xy[:, 0] < w + mx) & (xy[:, 1] >= -my) & (xy[:, 1] < h + my)
    conf = np.where(in_front & near & np.isfinite(xy).all(axis=1), VIRTUAL_CONF, 0.0)
    return Keypoints(xy=np.nan_to_num(xy), conf=conf)


class PnLCalibDetector:
    """detect(frame) -> Keypoints from a solved camera (all-zero conf on failure)."""

    def __init__(self, refine_lines: bool = True):
        os.environ.setdefault("MPLBACKEND", "Agg")
        import yaml

        if not available():
            raise FileNotFoundError(
                f"PnLCalib weights missing in {WEIGHTS_DIR}: run `python scripts/fetch_models.py`"
            )
        import torch

        if str(CODE_DIR) not in sys.path:
            sys.path.insert(0, str(CODE_DIR))
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l

        self._torch = torch
        self.device = "cpu"
        if torch.cuda.is_available():
            try:
                self.device = "cuda"
            except Exception:
                self.device = "cpu"
        self.refine_lines = refine_lines
        self.model = self._load(get_cls_net, CODE_DIR / "config" / "hrnetv2_w48.yaml", WEIGHTS_DIR / "SV_kp", yaml)
        self.model_l = self._load(
            get_cls_net_l, CODE_DIR / "config" / "hrnetv2_w48_l.yaml", WEIGHTS_DIR / "SV_lines", yaml
        )

    def _load(self, build, cfg_path: Path, weights: Path, yaml):
        model = build(yaml.safe_load(cfg_path.read_text()))
        state = self._torch.load(weights, map_location="cpu")
        model.load_state_dict(state)
        return model.to(self.device).eval()

    def homography(self, frame: np.ndarray) -> np.ndarray | None:
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        torch = self._torch
        h0, w0 = frame.shape[:2]
        rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (INPUT_SIZE[1], INPUT_SIZE[0]))
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            heatmaps, heatmaps_l = self.model(x), self.model_l(x)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(heatmaps[:, :-1, :, :]), threshold=KP_THRESHOLD)
        lines = coords_to_dict(
            get_keypoints_from_heatmap_batch_maxpool_l(heatmaps_l[:, :-1, :, :]), threshold=LINE_THRESHOLD
        )
        kp, lines = complete_keypoints(kp[0], lines[0], w=INPUT_SIZE[1], h=INPUT_SIZE[0], normalize=True)
        cam = FramebyFrameCalib(iwidth=w0, iheight=h0, denormalize=True)
        cam.update(kp, lines)
        params = cam.heuristic_voting(refine_lines=self.refine_lines)
        if params is None:
            return None
        c = params["cam_params"]
        K = np.array(
            [
                [c["x_focal_length"], 0, c["principal_point"][0]],
                [0, c["y_focal_length"], c["principal_point"][1]],
                [0, 0, 1],
            ]
        )
        Rt = np.eye(4)[:-1]
        Rt[:, -1] = -np.array(c["position_meters"])
        P = K @ (np.array(c["rotation_matrix"]) @ Rt)
        H = camera_to_homography(P)
        return H if np.isfinite(H).all() else None

    def detect(self, frame: np.ndarray) -> Keypoints:
        try:
            H = self.homography(frame)
        except Exception:  # solver can raise on degenerate inputs
            logger.exception("PnLCalib failed on this frame")
            H = None
        if H is None:
            return Keypoints(xy=np.zeros((len(VERTICES_M), 2)), conf=np.zeros(len(VERTICES_M)))
        return homography_to_keypoints(H, frame.shape)
