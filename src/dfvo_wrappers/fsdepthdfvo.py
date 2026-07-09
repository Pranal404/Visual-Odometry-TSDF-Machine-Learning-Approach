import numpy as np
from glob import glob
import os
import cv2
import re

from .dataset import Dataset
from libs.general.utils import *


class FSDepthDFVO(Dataset):
    def __init__(self, *args, **kwargs):
        self.rgb_list = []
        self.depth_list = []
        self.rgb_d_pose_pair = {}
        self.data_dir = None

        super(FSDepthDFVO, self).__init__(*args, **kwargs)

    @staticmethod
    def frame_key(path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.search(r"(\d+)$", stem)
        return m.group(1) if m else stem

    def get_data_dir(self):
        seq_dir = os.path.join(
            self.cfg.directory.img_seq_dir,
            self.cfg.seq
        )

        left_dir = os.path.join(seq_dir, "Left")
        depth_dir = os.path.join(seq_dir, "depth")

        if not os.path.isdir(left_dir):
            raise FileNotFoundError(f"Left image folder not found: {left_dir}")
        if not os.path.isdir(depth_dir):
            raise FileNotFoundError(f"Depth folder not found: {depth_dir}")

        depth_src = self.cfg.depth.depth_src
        if depth_src not in [None, "gt"]:
            raise ValueError(f"Wrong depth src [{depth_src}] is given.")

        self.data_dir = {
            "img": left_dir,
            "depth": depth_dir,
            "depth_src": depth_src
        }

        return self.data_dir

    def synchronize_timestamps(self):
        if self.data_dir is None:
            self.get_data_dir()

        rgb_files = sorted(glob(os.path.join(self.data_dir["img"], "*.png")))
        depth_files = sorted(glob(os.path.join(self.data_dir["depth"], "*.png")))

        if len(rgb_files) == 0:
            raise RuntimeError(f"No left images found in {self.data_dir['img']}")
        if len(depth_files) == 0:
            raise RuntimeError(f"No depth images found in {self.data_dir['depth']}")

        rgb_map = {self.frame_key(p): p for p in rgb_files}
        depth_map = {self.frame_key(p): p for p in depth_files}

        common_keys = sorted(set(rgb_map.keys()) & set(depth_map.keys()))
        if len(common_keys) == 0:
            raise RuntimeError(
                "No matching left/depth filenames found.\n"
                "Expected names like 00000.png in both folders."
            )

        depth_miss = sorted(set(rgb_map.keys()) - set(depth_map.keys()))
        rgb_miss = sorted(set(depth_map.keys()) - set(rgb_map.keys()))

        if depth_miss:
            print(f"[WARN] Missing depth for {len(depth_miss)} left frames. Example: {depth_miss[:10]}")
        if rgb_miss:
            print(f"[WARN] Missing left image for {len(rgb_miss)} depth frames. Example: {rgb_miss[:10]}")

        self.rgb_list = [rgb_map[k] for k in common_keys]
        self.depth_list = [depth_map[k] for k in common_keys]

        print(f"[OK] Paired {len(self.rgb_list)} left frames with FoundationStereo depth maps.")

        self.rgb_d_pose_pair = {}
        for i in range(len(self.rgb_list)):
            self.rgb_d_pose_pair[i] = {
                "depth": self.depth_list[i],
                "pose": None
            }

    def get_timestamp(self, img_id):
        return img_id

    def get_image(self, timestamp):
        img_path = self.rgb_list[int(timestamp)]
        img = read_image(
            img_path,
            self.cfg.image.height,
            self.cfg.image.width
        )
        return img

    def get_intrinsics_param(self):
        seq_dir = os.path.join(
            self.cfg.directory.img_seq_dir,
            self.cfg.seq
        )

        intr_path = os.path.join(seq_dir, "Intrinsics.txt")
        if not os.path.isfile(intr_path):
            raise FileNotFoundError(f"Missing Intrinsics.txt in {seq_dir}")

        fx, fy, cx, cy = np.loadtxt(intr_path)
        return [cx, cy, fx, fy]

    def get_gt_poses(self):
        return None

    def get_depth(self, timestamp):
        depth_path = self.depth_list[int(timestamp)]

        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth: {depth_path}")

        # FoundationStereo wrapper saves uint16 PNG depth in millimeters
        if depth.dtype == np.uint16:
            depth_m = depth.astype(np.float32) / 1000.0
        else:
            depth_m = depth.astype(np.float32)

        depth_m = cv2.resize(
            depth_m,
            (self.cfg.image.width, self.cfg.image.height),
            interpolation=cv2.INTER_NEAREST
        )

        depth_m[~np.isfinite(depth_m)] = 0.0
        depth_m[depth_m <= 0] = 0.0
        
        #############
        depth_m[depth_m < self.cfg.depth.min_depth] = 0.0
        depth_m[depth_m > self.cfg.depth.max_depth] = 0.0
        #############

        return depth_m

    def __len__(self):
        return len(self.rgb_list)

    def save_result_traj(self, traj_txt, poses):
        os.makedirs(os.path.dirname(traj_txt), exist_ok=True)

        if isinstance(poses, dict):
            global_poses_arr = convert_SE3_to_arr(poses)
            save_traj(traj_txt, global_poses_arr, format="kitti")
            return

        if isinstance(poses, (list, tuple)):
            with open(traj_txt, "w") as f:
                for T in poses:
                    if hasattr(T, "matrix") and callable(getattr(T, "matrix")):
                        T_mat = np.asarray(T.matrix(), dtype=float)
                    else:
                        T_mat = np.asarray(T, dtype=float)

                    P = T_mat[:3, :]
                    f.write(" ".join(map(str, P.reshape(-1))) + "\n")
            return

        raise TypeError(f"Unsupported poses type: {type(poses)}")
