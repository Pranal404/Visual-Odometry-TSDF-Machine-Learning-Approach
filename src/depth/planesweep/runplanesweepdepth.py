import argparse  # argparse handles --config command-line input.
import os  # os handles paths and folders.
import sys  # sys allows adding this folder to the import path.

import cv2  # cv2 reads images and writes PNG outputs.
import numpy as np  # numpy loads pose dumps and saves depth arrays.
import yaml  # yaml reads the PlaneSweep config file.


# Add this script folder so "from planesweep import PlaneSweep" works.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

# Import the PlaneSweep estimator class from planesweep.py.
from planesweep import PlaneSweep


def LoadConfig(config_path):
    # LoadConfig opens and parses a YAML config file.
    with open(config_path, "r") as f:
        # "with" guarantees the file closes after reading.
        return yaml.safe_load(f)
        # safe_load converts YAML text into a Python dictionary.


def EnsureFolder(path):
    # EnsureFolder creates a directory path if missing.
    os.makedirs(path, exist_ok=True)
    # exist_ok=True means existing folders are accepted.


def ReadPoseDump(path):
    # ReadPoseDump loads DF-VO pose dump for the sequence.
    dump = np.load(path, allow_pickle=True)
    # np.load reads compressed .npz files.

    names = [str(x) for x in dump["image_names"]]
    # image_names stores the filenames in DF-VO processing order.

    twcs = dump["Twc"].astype(np.float64)
    # Twc matrices are camera-to-world poses.

    k = dump["K"].astype(np.float64)
    # K is the 3x3 camera intrinsic matrix.

    width = int(dump["W"])
    # W is expected image width.

    height = int(dump["H"])
    # H is expected image height.

    return names, twcs, k, width, height
    # Return all required fields.


def ReadGray(image_dir, name, width, height, resize_to_pose_size):
    # ReadGray loads one image, optionally resizes it, and converts it to grayscale.
    path = os.path.join(image_dir, name)
    # Build full image path.

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    # Read image in BGR color.

    if image is None:
        # If the image is missing or unreadable, stop.
        raise RuntimeError(f"Could not read image: {path}")

    size_mismatch = image.shape[1] != width or image.shape[0] != height
    # size_mismatch is True when the raw image size differs from pose dump W and H.

    if size_mismatch and bool(resize_to_pose_size):
        # Resize the image when the config explicitly allows pose-size conversion.
        image = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        # INTER_AREA is appropriate when reducing Astra RGB from 640x480 to 320x240.

    elif size_mismatch:
        # Reject mismatched images when automatic resizing is disabled.
        raise RuntimeError(f"Image size mismatch for {name}: got {image.shape[1]}x{image.shape[0]}, expected {width}x{height}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Convert BGR image to grayscale.

    return gray
    # Return grayscale image.


def CandidateOffsets(search_back, source_mode):
    # CandidateOffsets defines which neighbor frame offsets to test.
    offsets = []
    # Start with an empty list.

    for step in range(1, int(search_back) + 1):
        # range starts at 1 and includes search_back.
        if source_mode in ["backward", "both"]:
            # Backward uses previous frames.
            offsets.append(-step)

        if source_mode in ["forward", "both"]:
            # Forward uses future frames, valid for offline processing.
            offsets.append(step)

    return offsets
    # Return ordered offsets like [-1,+1,-2,+2].


def SelectSources(index, names, twcs, image_dir, width, height, resize_to_pose_size, max_sources, search_back, min_baseline, source_mode):
    # SelectSources chooses nearby frames with enough camera movement.
    ref_t = twcs[index][:3, 3]
    # Extract reference camera center.

    src_imgs = []
    # Store selected source images.

    src_twcs = []
    # Store selected source poses.

    offsets = CandidateOffsets(search_back, source_mode)
    # Build candidate temporal offsets.

    for offset in offsets:
        # Loop through candidate neighbors.
        src_index = index + offset
        # Convert offset into actual source frame index.

        if src_index < 0 or src_index >= len(names):
            # Skip indices outside the sequence.
            continue

        baseline = float(np.linalg.norm(twcs[src_index][:3, 3] - ref_t))
        # np.linalg.norm computes Euclidean camera translation distance.

        if baseline < float(min_baseline):
            # Skip frames with too little viewpoint change.
            continue

        src_img = ReadGray(image_dir, names[src_index], width, height, resize_to_pose_size)
        # Load source image.

        src_imgs.append(src_img)
        # Add source image to list.

        src_twcs.append(twcs[src_index])
        # Add matching source pose.

        if len(src_imgs) >= int(max_sources):
            # Stop once enough source views are selected.
            break

    return src_imgs, src_twcs
    # Return source images and source poses.


def SaveDepth(depth, conf, name, cfg):
    # SaveDepth writes depth and confidence outputs for one frame.
    stem = os.path.splitext(name)[0]
    # Remove extension from filename.

    out_cfg = cfg["output"]
    # Read output section once.

    depth_npy_dir = out_cfg["depth_npy_dir"]
    # Folder for float32 meter depth.

    conf_npy_dir = out_cfg["conf_npy_dir"]
    # Folder for float32 confidence.

    depth_png_dir = out_cfg["depth_png_dir"]
    # Folder for uint16 millimetre depth.

    if bool(out_cfg.get("save_npy", True)):
        # Save raw arrays when enabled.
        np.save(os.path.join(depth_npy_dir, stem + ".npy"), depth.astype(np.float32))
        # Save depth in meters.

        np.save(os.path.join(conf_npy_dir, stem + ".npy"), conf.astype(np.float32))
        # Save confidence map.

    if bool(out_cfg.get("save_png", True)):
        # Save PNG depth when enabled.
        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        # Convert meters to millimetres and clamp to uint16 range.

        cv2.imwrite(os.path.join(depth_png_dir, stem + ".png"), depth_mm)
        # Write uint16 PNG.


def Main():
    # Main is the command-line entry point.
    parser = argparse.ArgumentParser()
    # Create argument parser.

    parser.add_argument("--config", required=True, type=str)
    # The user must pass --config path.

    args = parser.parse_args()
    # Parse command-line arguments.

    cfg = LoadConfig(args.config)
    # Load YAML config.

    image_dir = cfg["input"]["image_dir"]
    # Folder containing RGB images for this sequence.

    pose_dump = cfg["input"]["pose_dump"]
    # DF-VO pose dump path.

    resize_to_pose_size = bool(cfg["input"].get("resize_to_pose_size", False))
    # Enable explicit RGB resizing to the W and H stored in the pose dump.

    names, twcs, k, width, height = ReadPoseDump(pose_dump)
    # Load pose dump values.

    EnsureFolder(cfg["output"]["depth_npy_dir"])
    # Create depth output folder.

    EnsureFolder(cfg["output"]["conf_npy_dir"])
    # Create confidence output folder.

    EnsureFolder(cfg["output"]["depth_png_dir"])
    # Create PNG depth output folder.

    ps_cfg = cfg["planesweep"]
    # Read planesweep settings.

    estimator = PlaneSweep(
        zmin=ps_cfg.get("zmin", 0.3),
        zmax=ps_cfg.get("zmax", 4.0),
        nplanes=ps_cfg.get("nplanes", 64),
        patchsize=ps_cfg.get("patchsize", 5),
        aggregate=ps_cfg.get("aggregate", "median"),
        usezncc=ps_cfg.get("usezncc", False),
    )
    # Create PlaneSweep estimator object.

    max_sources = int(ps_cfg.get("max_sources", 3))
    # Maximum number of neighbor views used per frame.

    search_back = int(ps_cfg.get("search_back", 10))
    # Number of temporal steps to search around each frame.

    min_baseline = float(ps_cfg.get("min_baseline", 0.03))
    # Minimum camera movement needed for a source frame.

    source_mode = str(ps_cfg.get("source_mode", "both"))
    # Source mode can be backward, forward, or both.

    produced = 0
    # Count generated depth maps.

    skipped = 0
    # Count frames skipped due to missing source views.

    for index, name in enumerate(names):
        # Loop over every DF-VO frame.
        ref_img = ReadGray(image_dir, name, width, height, resize_to_pose_size)
        # Load reference grayscale image.

        src_imgs, src_twcs = SelectSources(
            index,
            names,
            twcs,
            image_dir,
            width,
            height,
            resize_to_pose_size,
            max_sources,
            search_back,
            min_baseline,
            source_mode,
        )
        # Choose source views for this reference frame.

        if len(src_imgs) == 0:
            # Skip when no source frame has enough baseline.
            skipped += 1
            continue

        depth, conf = estimator.EstimateDepth(ref_img, src_imgs, k, twcs[index], src_twcs)
        # Estimate depth and confidence.

        SaveDepth(depth, conf, name, cfg)
        # Save outputs.

        produced += 1
        # Increase produced count.

        if produced % 20 == 0:
            # Print progress every 20 generated maps.
            valid = float(np.mean(depth > 0.0))
            # Compute valid-depth ratio.

            print(f"[PlaneSweep] produced={produced} frame={name} valid={100.0 * valid:.1f}%")

    print("Produced:", produced)
    # Print number of generated depth maps.

    print("Skipped :", skipped)
    # Print number of skipped frames.


if __name__ == "__main__":
    # This block runs only when file is executed directly.
    Main()
    # Start the script.
