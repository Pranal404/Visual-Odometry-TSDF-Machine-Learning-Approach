"""
This script reconstructs COLMAP depth maps for an ordered DF-VO image sequence.
It copies and resizes the source images, extracts and matches visual features,
builds sparse reconstructions, selects the reconstruction containing the most
registered images, refines its camera poses, and runs dense PatchMatch stereo.
Finally, it aligns COLMAP scale with the corresponding DF-VO camera trajectory
and exports depth as floating-point NumPy files and millimetre PNG images.
"""

import argparse  # argparse reads --config from the command line.
import os  # os handles paths and file existence checks.
import shutil  # shutil copies images and can recreate workspaces.
import struct  # struct reads registered-image counts from COLMAP binary models.
import subprocess  # subprocess runs COLMAP commands.

import cv2  # cv2 reads/resizes/writes images.
import numpy as np  # numpy handles matrices, poses, and depth arrays.
import yaml  # yaml reads the COLMAP config file.


def LoadConfig(config_path):
    # LoadConfig reads a YAML file into a Python dictionary.
    with open(config_path, "r") as f:
        # with closes the config file automatically.
        return yaml.safe_load(f)
        # safe_load avoids unsafe YAML execution.


def RunCommand(cmd):
    # RunCommand executes one external command and stops if it fails.
    print("[CMD]", " ".join(cmd))
    # Print the command for reproducibility.

    subprocess.run(cmd, check=True)
    # check=True raises an exception on nonzero exit code.


def EnsureFolder(path):
    # EnsureFolder creates a folder path if needed.
    os.makedirs(path, exist_ok=True)
    # exist_ok=True allows the folder to already exist.


def EnsureEmptyFolder(path, overwrite):
    # EnsureEmptyFolder creates a clean folder when overwrite is enabled.
    if overwrite and os.path.isdir(path):
        # If overwrite is true and folder exists, delete old workspace.
        shutil.rmtree(path)

    os.makedirs(path, exist_ok=True)
    # Recreate folder after optional deletion.


def ReadPoseDump(path):
    # ReadPoseDump loads DF-VO pose dump.
    dump = np.load(path, allow_pickle=True)
    # allow_pickle=True supports object dtype image_names.

    names = [str(x) for x in dump["image_names"]]
    # Convert pose dump filenames into strings.

    twcs = dump["Twc"].astype(np.float64)
    # Twc is camera-to-world pose for each DF-VO frame.

    k = dump["K"].astype(np.float64)
    # K is the 3x3 intrinsics matrix.

    width = int(dump["W"])
    # Expected width from DF-VO.

    height = int(dump["H"])
    # Expected height from DF-VO.

    return names, twcs, k, width, height
    # Return pose dump fields.


def ColmapHelp(colmap_bin, command):
    # ColmapHelp returns help text for one COLMAP command.
    result = subprocess.run(
        [colmap_bin, command, "-h"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    # subprocess.run captures help output as text.

    return result.stdout or ""
    # Return empty string if help output is None.


def SupportsOption(help_text, option):
    # SupportsOption checks if this COLMAP build supports a command-line flag.
    return option in help_text
    # Simple string membership is enough here.


def CountRegisteredImages(model_dir):
    # CountRegisteredImages reads the registered-image count from images.bin.
    images_path = os.path.join(model_dir, "images.bin")
    # COLMAP stores registered image records in images.bin.

    if not os.path.isfile(images_path):
        # A missing images.bin means this is not a valid binary sparse model.
        return 0

    with open(images_path, "rb") as f:
        # Open the binary image model for reading.
        count_bytes = f.read(8)
        # The first eight bytes store an unsigned 64-bit image count.

    if len(count_bytes) != 8:
        # An incomplete header means the sparse model is corrupt.
        return 0

    return int(struct.unpack("<Q", count_bytes)[0])
    # Decode the little-endian unsigned count and return it as an integer.


def SelectLargestSparseModel(sparse_dir):
    # SelectLargestSparseModel chooses the reconstruction containing most images.
    candidates = []
    # candidates stores image count, numeric model number, and model path.

    for name in os.listdir(sparse_dir):
        # Inspect every entry created by the COLMAP mapper.
        if not name.isdigit():
            # Mapper reconstruction folders use numeric names such as 0 and 1.
            continue

        model_dir = os.path.join(sparse_dir, name)
        # Build the complete candidate model path.

        if not os.path.isdir(model_dir):
            # Ignore numeric entries that are not folders.
            continue

        image_count = CountRegisteredImages(model_dir)
        # Read how many images were registered in this reconstruction.

        candidates.append((image_count, int(name), model_dir))
        # Store the count and numeric name for deterministic selection.

        print(f"[SPARSE] model={name} registered_images={image_count}")
        # Report every candidate so model selection is visible in the log.

    if not candidates:
        # Dense reconstruction cannot continue without a sparse model.
        raise RuntimeError(f"COLMAP mapper produced no sparse models in {sparse_dir}.")

    image_count, model_number, model_dir = max(candidates, key=lambda item: (item[0], -item[1]))
    # Prefer the highest image count and use the lowest model number for a tie.

    if image_count < 3:
        # Scale alignment and stable dense stereo require at least three views.
        raise RuntimeError(f"Largest COLMAP sparse model has only {image_count} registered images.")

    print(f"[SPARSE] selected_model={model_number} registered_images={image_count}")
    # Report the reconstruction selected for bundle adjustment and PatchMatch.

    return model_dir
    # Return the complete path of the strongest sparse reconstruction.


def QvecToRotmat(qvec):
    # QvecToRotmat converts COLMAP quaternion [qw,qx,qy,qz] to a rotation matrix.
    qw, qx, qy, qz = qvec
    # Unpack quaternion components.

    rotation = np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )
    # This is the standard quaternion-to-rotation formula.

    return rotation
    # Return 3x3 rotation matrix.


def ParseColmapText(model_dir):
    # ParseColmapText reads cameras.txt and images.txt after COLMAP model_converter.
    cameras_path = os.path.join(model_dir, "cameras.txt")
    # cameras.txt stores camera intrinsics.

    images_path = os.path.join(model_dir, "images.txt")
    # images.txt stores camera poses and image names.

    k = None
    # k will hold the parsed intrinsics matrix.

    with open(cameras_path, "r") as f:
        # Open cameras.txt for reading.
        for line in f:
            # Loop through each line.
            line = line.strip()
            # strip removes leading/trailing whitespace.

            if not line or line.startswith("#"):
                # Skip empty and comment lines.
                continue

            parts = line.split()
            # split separates tokens by spaces.

            model = parts[1].upper()
            # Camera model name.

            params = list(map(float, parts[4:]))
            # Convert camera parameters from strings to floats.

            if model == "PINHOLE":
                # PINHOLE stores fx fy cx cy.
                fx, fy, cx, cy = params
            elif model == "SIMPLE_PINHOLE":
                # SIMPLE_PINHOLE stores f cx cy.
                f0, cx, cy = params
                fx = f0
                fy = f0
            else:
                # Keep this script simple and explicit.
                raise ValueError(f"Unsupported COLMAP camera model: {model}")

            k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Build 3x3 intrinsics matrix.

            break
            # Use first camera because we run single_camera=1.

    if k is None:
        # If no camera was parsed, the COLMAP model is invalid.
        raise RuntimeError("Could not parse cameras.txt.")

    twc_by_name = {}
    # Dictionary maps image filename to COLMAP Twc pose.

    with open(images_path, "r") as f:
        # Open images.txt for reading.
        while True:
            # Use a while loop because COLMAP image records use two lines.
            line = f.readline()
            # Read pose line.

            if not line:
                # Empty string means end of file.
                break

            line = line.strip()
            # Remove whitespace.

            if not line or line.startswith("#"):
                # Skip comments and blank lines.
                continue

            parts = line.split()
            # Split pose line into tokens.

            if len(parts) < 10:
                # A valid image line has at least 10 tokens.
                continue

            qvec = np.array(list(map(float, parts[1:5])), dtype=np.float64)
            # COLMAP quaternion is QW QX QY QZ.

            tvec = np.array(list(map(float, parts[5:8])), dtype=np.float64)
            # COLMAP translation vector is TX TY TZ.

            name = parts[9]
            # Image filename.

            rotation_cw = QvecToRotmat(qvec)
            # COLMAP stores world-to-camera rotation.

            tcw = tvec.reshape(3)
            # Make translation a length-3 vector.

            tcw_mat = np.eye(4, dtype=np.float64)
            # Start with 4x4 identity matrix.

            tcw_mat[:3, :3] = rotation_cw
            # Fill rotation block.

            tcw_mat[:3, 3] = tcw
            # Fill translation column.

            twc_by_name[name] = np.linalg.inv(tcw_mat)
            # Invert world-to-camera to camera-to-world.

            _ = f.readline()
            # Skip the following POINTS2D line.

    if not twc_by_name:
        # If no registered images were parsed, alignment cannot run.
        raise RuntimeError("Could not parse COLMAP image poses.")

    return k, twc_by_name
    # Return intrinsics and COLMAP poses.


def ReadColmapDepth(path):
    # ReadColmapDepth reads COLMAP dense .bin depth format.
    with open(path, "rb") as f:
        # Open binary depth file.
        def ReadInt():
            # ReadInt reads an integer until the '&' separator.
            chars = b""
            # Start empty byte buffer.

            while True:
                # Read bytes until separator.
                char = f.read(1)
                # Read one byte.

                if char == b"&":
                    # & separates header fields.
                    break

                if char == b"":
                    # Empty byte means unexpected end of file.
                    raise EOFError("Unexpected EOF while reading COLMAP depth header.")

                chars += char
                # Append byte.

            return int(chars.decode("utf-8"))
            # Decode bytes to string, then convert to integer.

        width = ReadInt()
        # Header width.

        height = ReadInt()
        # Header height.

        channels = ReadInt()
        # Header channel count.

        count = width * height * channels
        # Number of float32 values expected.

        data = np.fromfile(f, dtype=np.float32, count=count)
        # Read raw float32 payload.

    if data.size != count:
        # Validate complete read.
        raise RuntimeError(f"Bad COLMAP depth data size in {path}.")

    array = data.reshape((width, height, channels), order="F")
    # COLMAP stores dense arrays in Fortran order.

    array = np.transpose(array, (1, 0, 2))
    # Convert from W,H,C to H,W,C.

    if channels == 1:
        # Depth maps are single-channel.
        return array[:, :, 0]

    return array
    # Return multi-channel array if ever needed.


def Umeyama(P, Q, with_scale=True):
    # Umeyama estimates Sim(3) alignment Q approximately equals s R P + t.
    P = np.asarray(P, dtype=np.float64)
    # Convert source points to float64.

    Q = np.asarray(Q, dtype=np.float64)
    # Convert target points to float64.

    if P.shape != Q.shape or P.shape[1] != 3:
        # Both point sets must be Nx3.
        raise ValueError("Umeyama inputs must be matching Nx3 arrays.")

    count = P.shape[0]
    # Number of point correspondences.

    if count < 3:
        # Sim3 needs at least 3 points.
        raise ValueError("At least 3 points are required for alignment.")

    mean_p = P.mean(axis=0)
    # Source centroid.

    mean_q = Q.mean(axis=0)
    # Target centroid.

    X = P - mean_p
    # Centered source points.

    Y = Q - mean_q
    # Centered target points.

    sigma = (Y.T @ X) / count
    # Cross covariance matrix.

    U, D, Vt = np.linalg.svd(sigma)
    # SVD decomposes covariance.

    S = np.eye(3)
    # S corrects reflection if needed.

    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        # If determinant sign indicates reflection, flip last axis.
        S[2, 2] = -1.0

    rotation = U @ S @ Vt
    # Build valid rotation matrix.

    if with_scale:
        # Estimate scale if requested.
        var_p = (X * X).sum() / count
        # Source variance.

        scale = np.trace(np.diag(D) @ S) / max(var_p, 1e-12)
        # Umeyama scale formula.
    else:
        # Otherwise use unit scale.
        scale = 1.0

    translation = mean_q - scale * (rotation @ mean_p)
    # Translation aligns centroids.

    return float(scale), rotation, translation
    # Return Sim3 components.


def AlignScale(col_twc_by_name, dfvo_names, dfvo_twcs, cfg):
    # AlignScale estimates COLMAP-to-DFVO scale using camera centers.
    dfvo_by_name = {name: dfvo_twcs[idx] for idx, name in enumerate(dfvo_names)}
    # Build filename-to-DFVO-pose map.

    common = sorted(set(col_twc_by_name.keys()) & set(dfvo_by_name.keys()))
    # Use only frames registered by both COLMAP and DF-VO.

    if len(common) < 3:
        # Too few frames means scale cannot be estimated.
        raise RuntimeError(f"Too few common frames for COLMAP/DFVO scale alignment: {len(common)}")

    requested_step = max(1, int(cfg.get("align", {}).get("step", 1)))
    # Read the requested alignment subsampling step.

    maximum_step = max(1, len(common) // 3)
    # Limit subsampling so at least three camera centres remain.

    step = min(requested_step, maximum_step)
    # Use the requested step when safe, otherwise reduce it automatically.

    common = common[::step]
    # Subsample common frame list.

    if len(common) < 3:
        # Recheck after sampling to protect Umeyama from invalid input.
        raise RuntimeError(f"Too few sampled frames for COLMAP/DFVO scale alignment: {len(common)}")

    print(f"[ALIGN] requested_step={requested_step} used_step={step} sampled_frames={len(common)}")
    # Report any automatic adjustment made to alignment sampling.

    P = np.stack([col_twc_by_name[name][:3, 3] for name in common], axis=0)
    # COLMAP camera centers.

    Q = np.stack([dfvo_by_name[name][:3, 3] for name in common], axis=0)
    # DF-VO camera centers.

    scale1, rotation1, translation1 = Umeyama(P, Q, with_scale=True)
    # Initial alignment.

    Q_hat = (scale1 * (P @ rotation1.T)) + translation1
    # Predicted DF-VO centers.

    errors = np.linalg.norm(Q - Q_hat, axis=1)
    # Per-frame alignment error.

    keep_ratio = float(cfg.get("align", {}).get("keep_ratio", 0.8))
    # Fraction of lowest-error frames kept for robust pass.

    keep_ratio = min(1.0, max(0.3, keep_ratio))
    # Clamp keep_ratio for safety.

    keep_count = max(3, int(np.ceil(keep_ratio * len(common))))
    # Number of inlier frames to keep.

    good = np.argsort(errors)[:keep_count]
    # Indices of lowest-error frames.

    scale2, rotation2, translation2 = Umeyama(P[good], Q[good], with_scale=True)
    # Refined alignment on inliers.

    Q_hat2 = (scale2 * (P @ rotation2.T)) + translation2
    # Refined predictions.

    errors2 = np.linalg.norm(Q - Q_hat2, axis=1)
    # Final errors on all sampled frames.

    print(f"[ALIGN] scale={scale2:.6f} rms={np.sqrt(np.mean(errors2 * errors2)):.4f} common={len(common)}")
    # Print alignment summary.

    return float(scale2)
    # For depth export we mainly need metric scale.


def CopyImages(image_dir, workspace_images, names, width, height, resize_to_pose):
    # CopyImages prepares COLMAP workspace image folder.
    EnsureFolder(workspace_images)
    # Create workspace image folder.

    copied = []
    # Store filenames actually copied.

    for name in names:
        # Loop in DF-VO pose order.
        src = os.path.join(image_dir, name)
        # Source image path.

        if not os.path.isfile(src):
            # Skip if pose dump references an image not present.
            continue

        dst = os.path.join(workspace_images, name)
        # Destination workspace path.

        image = cv2.imread(src, cv2.IMREAD_COLOR)
        # Read source image.

        if image is None:
            # Skip unreadable files.
            continue

        if resize_to_pose and (image.shape[1] != width or image.shape[0] != height):
            # Resize only when requested and dimensions differ.
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

        cv2.imwrite(dst, image)
        # Write image to COLMAP workspace.

        copied.append(name)
        # Record copied filename.

    if not copied:
        # COLMAP cannot run without images.
        raise RuntimeError("No images copied into COLMAP workspace.")

    return copied
    # Return copied filenames.


def RunColmap(cfg, k, width, height, copied_names):
    # RunColmap executes COLMAP sparse + dense reconstruction.
    paths = cfg["paths"]
    # Read path section.

    colmap_bin = paths.get("colmap_bin", "colmap")
    # COLMAP executable path.

    workspace = os.path.abspath(paths["workspace"])
    # Absolute workspace path.

    images_ws = os.path.join(workspace, "images")
    # Workspace image folder.

    database = os.path.join(workspace, "database.db")
    # COLMAP database path.

    sparse_dir = os.path.join(workspace, "sparse")
    # Sparse model output folder.

    dense_dir = os.path.join(workspace, "dense")
    # Dense workspace output folder.

    model_txt = os.path.join(workspace, "model_txt")
    # Text model output folder.

    EnsureFolder(sparse_dir)
    # Create sparse folder.

    EnsureFolder(dense_dir)
    # Create dense folder.

    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    # Extract intrinsics.

    camera_params = f"{fx},{fy},{cx},{cy}"
    # COLMAP PINHOLE camera parameter string.

    RunCommand(
        [
            colmap_bin,
            "feature_extractor",
            "--database_path",
            database,
            "--image_path",
            images_ws,
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            "PINHOLE",
            "--ImageReader.camera_params",
            camera_params,
        ]
    )
    # Extract SIFT features using known intrinsics.

    matcher = cfg.get("colmap", {}).get("matcher", "sequential")
    # Choose matching method.

    if matcher == "sequential":
        # Sequential matcher is best for ordered video sequences.
        RunCommand([colmap_bin, "sequential_matcher", "--database_path", database, "--SequentialMatching.overlap", str(cfg.get("colmap", {}).get("overlap", 10))])
    elif matcher == "exhaustive":
        # Exhaustive matcher tries all pairs.
        RunCommand([colmap_bin, "exhaustive_matcher", "--database_path", database])
    else:
        # Unknown matcher name is a config error.
        raise ValueError("colmap.matcher must be sequential or exhaustive.")

    refine_focal = bool(cfg.get("colmap", {}).get("refine_focal_length", False))
    # Whether mapper can refine focal length.

    refine_pp = bool(cfg.get("colmap", {}).get("refine_principal_point", False))
    # Whether mapper can refine principal point.

    RunCommand(
        [
            colmap_bin,
            "mapper",
            "--database_path",
            database,
            "--image_path",
            images_ws,
            "--output_path",
            sparse_dir,
            "--Mapper.ba_refine_focal_length",
            "1" if refine_focal else "0",
            "--Mapper.ba_refine_principal_point",
            "1" if refine_pp else "0",
        ]
    )
    # Run sparse mapping.

    sparse_model = SelectLargestSparseModel(sparse_dir)
    # Select the reconstruction that registered the most sequence images.

    sparse_ba = sparse_model + "_ba"
    # Bundle-adjusted model output.

    EnsureFolder(sparse_ba)
    # Create BA output folder.

    ba_help = ColmapHelp(colmap_bin, "bundle_adjuster")
    # Read bundle_adjuster supported options.

    ba_cmd = [colmap_bin, "bundle_adjuster", "--input_path", sparse_model, "--output_path", sparse_ba]
    # Base bundle adjustment command.

    if SupportsOption(ba_help, "--BundleAdjustment.refine_focal_length"):
        # Some COLMAP builds support this option.
        ba_cmd += ["--BundleAdjustment.refine_focal_length", "1" if refine_focal else "0"]

    if SupportsOption(ba_help, "--BundleAdjustment.refine_principal_point"):
        # Some COLMAP builds support this option.
        ba_cmd += ["--BundleAdjustment.refine_principal_point", "1" if refine_pp else "0"]

    if SupportsOption(ba_help, "--BundleAdjustment.max_num_iterations"):
        # Limit BA iterations if supported.
        ba_cmd += ["--BundleAdjustment.max_num_iterations", str(cfg.get("colmap", {}).get("ba_iterations", 100))]

    RunCommand(ba_cmd)
    # Run bundle adjustment.

    sparse_for_dense = sparse_ba if os.path.isfile(os.path.join(sparse_ba, "cameras.bin")) else sparse_model
    # Use BA result if it exists; otherwise use mapper result.

    RunCommand(
        [
            colmap_bin,
            "image_undistorter",
            "--image_path",
            images_ws,
            "--input_path",
            sparse_for_dense,
            "--output_path",
            dense_dir,
            "--output_type",
            "COLMAP",
        ]
    )
    # Prepare dense workspace.

    pm = cfg.get("patchmatch", {})
    # PatchMatch config section.

    RunCommand(
        [
            colmap_bin,
            "patch_match_stereo",
            "--workspace_path",
            dense_dir,
            "--workspace_format",
            "COLMAP",
            "--PatchMatchStereo.geom_consistency",
            "true" if bool(pm.get("geom_consistency", True)) else "false",
            "--PatchMatchStereo.depth_min",
            str(pm.get("depth_min", 0.3)),
            "--PatchMatchStereo.depth_max",
            str(pm.get("depth_max", 4.0)),
        ]
    )
    # Run dense PatchMatch depth estimation.

    EnsureEmptyFolder(model_txt, overwrite=True)
    # Recreate text model folder.

    RunCommand([colmap_bin, "model_converter", "--input_path", sparse_for_dense, "--output_path", model_txt, "--output_type", "TXT"])
    # Convert sparse model to text for parsing.

    return dense_dir, model_txt
    # Return paths needed for export.


def ExportDepth(cfg, dense_dir, model_txt, dfvo_names, dfvo_twcs, width, height):
    # ExportDepth converts COLMAP .bin depth to standard .npy/.png depth.
    _, col_twc_by_name = ParseColmapText(model_txt)
    # Parse COLMAP image poses.

    scale = 1.0
    # Default depth scale.

    if bool(cfg.get("export", {}).get("scale_to_dfvo", True)):
        # If enabled, align COLMAP reconstruction scale to DF-VO trajectory scale.
        scale = AlignScale(col_twc_by_name, dfvo_names, dfvo_twcs, cfg)

    depth_dir = os.path.join(dense_dir, "stereo", "depth_maps")
    # COLMAP dense depth folder.

    depth_type = str(cfg.get("export", {}).get("depth_type", "geometric"))
    # geometric or photometric depth maps.

    suffix = ".geometric.bin" if depth_type == "geometric" else ".photometric.bin"
    # COLMAP filename suffix.

    depth_npy_dir = cfg["output"]["depth_npy_dir"]
    # Standard output depth_npy folder.

    depth_png_dir = cfg["output"]["depth_png_dir"]
    # Standard output depth_png folder.

    EnsureFolder(depth_npy_dir)
    # Create .npy folder.

    EnsureFolder(depth_png_dir)
    # Create .png folder.

    exported = 0
    # Count exported depth maps.

    skipped = 0
    # Count missing depth maps.

    for name in dfvo_names:
        # Export in DF-VO pose order.
        path = os.path.join(depth_dir, name + suffix)
        # COLMAP depth map path.

        if not os.path.isfile(path):
            # Skip frames without COLMAP depth.
            skipped += 1
            continue

        depth = ReadColmapDepth(path).astype(np.float32)
        # Read COLMAP depth map.

        depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0).astype(np.float32)
        # Remove invalid values.

        depth *= float(scale)
        # Apply COLMAP-to-DFVO scale if enabled.

        if depth.shape[:2] != (height, width):
            # PatchMatch depth should match DF-VO resolution because workspace images were resized.
            raise RuntimeError(f"COLMAP depth size mismatch for {name}: {depth.shape[:2]} expected {(height, width)}")

        stem = os.path.splitext(name)[0]
        # Remove image extension.

        np.save(os.path.join(depth_npy_dir, stem + ".npy"), depth)
        # Save raw meter depth.

        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        # Convert meters to uint16 millimetres.

        cv2.imwrite(os.path.join(depth_png_dir, stem + ".png"), depth_mm)
        # Save PNG depth.

        exported += 1
        # Increase exported count.

    print("COLMAP depth exported:", exported)
    # Print export count.

    print("COLMAP depth skipped :", skipped)
    # Print skipped count.


def Main():
    # Main is the script entry point.
    parser = argparse.ArgumentParser()
    # Create CLI parser.

    parser.add_argument("--config", required=True, type=str)
    # Require --config path.

    args = parser.parse_args()
    # Read CLI arguments.

    cfg = LoadConfig(args.config)
    # Load YAML config.

    dfvo_names, dfvo_twcs, k, width, height = ReadPoseDump(cfg["input"]["pose_dump"])
    # Read DF-VO poses and camera model.

    workspace = os.path.abspath(cfg["paths"]["workspace"])
    # Workspace path for COLMAP intermediate outputs.

    EnsureEmptyFolder(workspace, bool(cfg.get("run", {}).get("overwrite", False)))
    # Create or recreate workspace.

    workspace_images = os.path.join(workspace, "images")
    # Workspace image folder.

    copied_names = CopyImages(
        cfg["input"]["image_dir"],
        workspace_images,
        dfvo_names,
        width,
        height,
        bool(cfg.get("copy", {}).get("resize_to_pose", True)),
    )
    # Copy/resize sequence images into COLMAP workspace.

    print("Images copied:", len(copied_names))
    # Print copied image count.

    dense_dir, model_txt = RunColmap(cfg, k, width, height, copied_names)
    # Run COLMAP sparse, BA, dense PatchMatch.

    ExportDepth(cfg, dense_dir, model_txt, dfvo_names, dfvo_twcs, width, height)
    # Export standard depth maps.


if __name__ == "__main__":
    # This block runs only when file is executed directly.
    Main()
    # Start script.
