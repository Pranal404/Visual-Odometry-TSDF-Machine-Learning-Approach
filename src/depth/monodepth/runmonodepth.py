"""
This script exports metric depth from the Astra fine-tuned Monodepth2 model.

The script loads the same DF-VO Monodepth2 network used during supervised
fine-tuning, reads image names and output resolution from a DF-VO pose dump,
reproduces the two-stage image resizing used during training, and predicts one
metric depth map for every sequence image. Predictions are saved as float32
NumPy arrays in metres and uint16 PNG images in millimetres. A JSON summary is
also written so the checkpoint, scale convention, frame count, depth range,
device, and output paths remain available for later thesis evaluation.
"""

import argparse  # argparse reads the required configuration path.
import json  # json writes a permanent inference summary.
import os  # os handles paths and file checks.
import shutil  # shutil clears old output folders when requested.
import sys  # sys makes the DF-VO repository importable.

import cv2  # cv2 reads, resizes, and writes images.
import numpy as np  # numpy stores and summarizes metric depth.
import torch  # torch runs Monodepth2 inference.
import yaml  # yaml reads the exporter configuration.


def LoadConfig(configpath):
    # LoadConfig reads the YAML configuration safely.
    with open(configpath, "r") as configfile:
        # Open the configuration for reading.
        return yaml.safe_load(configfile)
        # Convert YAML into a Python dictionary.


def PrepareFolder(path, overwrite):
    # PrepareFolder creates a clean output folder when requested.
    if overwrite and os.path.isdir(path):
        # Remove previous predictions only when overwrite is enabled.
        shutil.rmtree(path)

    os.makedirs(path, exist_ok=True)
    # Create the folder and any missing parent folders.


def ReadPoseDump(path):
    # ReadPoseDump loads image order and output dimensions from DF-VO.
    posedump = np.load(path, allow_pickle=True)
    # allow_pickle supports the stored image-name array.

    names = [str(name) for name in posedump["image_names"]]
    # Convert every stored image name into a normal Python string.

    width = int(posedump["W"])
    # Read the image width used by DF-VO.

    height = int(posedump["H"])
    # Read the image height used by DF-VO.

    return names, width, height
    # Return the exact frame order and prediction resolution.


def SelectDevice(requested):
    # SelectDevice chooses CUDA when requested and available.
    requested = str(requested).lower()
    # Normalize the configured device name.

    if requested == "auto":
        # Auto mode prefers CUDA but remains usable on CPU.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        # Explicit CUDA should fail instead of silently becoming slow.
        raise RuntimeError("CUDA was requested but is not available.")

    if requested not in {"cuda", "cpu"}:
        # Reject misspelled or unsupported device names.
        raise ValueError("model.device must be auto, cuda, or cpu.")

    return torch.device(requested)
    # Return the explicitly selected device.


def BuildModel(cfg, width, height, device):
    # BuildModel loads the fine-tuned network with the correct metric scale.
    repopath = os.path.abspath(cfg["model"].get("repository", "."))
    # Resolve the DF-VO repository path.

    if repopath not in sys.path:
        # Add the repository only when it is not already importable.
        sys.path.insert(0, repopath)

    from libs.deep_models.depth.monodepth2.monodepth2 import Monodepth2DepthNet
    # Import the exact Monodepth2 wrapper used by DF-VO and training.

    checkpoint = os.path.abspath(cfg["model"]["checkpoint"])
    # Resolve the checkpoint folder containing encoder.pth and depth.pth.

    encoderpath = os.path.join(checkpoint, "encoder.pth")
    # Build the expected encoder checkpoint path.

    decoderpath = os.path.join(checkpoint, "depth.pth")
    # Build the expected depth-decoder checkpoint path.

    if not os.path.isfile(encoderpath) or not os.path.isfile(decoderpath):
        # Stop clearly when either required checkpoint file is missing.
        raise FileNotFoundError(f"Monodepth2 checkpoint is incomplete: {checkpoint}")

    model = Monodepth2DepthNet(height, width)
    # Create the DF-VO depth network at the pose-dump resolution.

    model.device = device
    # Ensure checkpoint loading and inference use the selected device.

    dataset = str(cfg["model"].get("dataset", "tum"))
    # Read the depth-range convention used during Astra fine-tuning.

    if dataset != "tum":
        # Astra training used the TUM depth conversion range.
        raise ValueError("Astra fine-tuned inference requires model.dataset: tum.")

    model.initialize_network_model(checkpoint, dataset, False)
    # Load encoder and decoder weights in evaluation mode.

    multiplier = float(cfg["model"].get("stereo-baseline-multiplier", 1.0))
    # Read the scale multiplier applied after Monodepth2 prediction.

    if not np.isclose(multiplier, 1.0):
        # Prevent the KITTI 5.4 multiplier from corrupting metric Astra depth.
        raise ValueError("Astra fine-tuned inference requires stereo-baseline-multiplier: 1.0.")

    model.stereo_baseline_multiplier = multiplier
    # Apply the same metric multiplier used during supervised training.

    model.encoder.eval()
    # Disable training behaviour in the ResNet encoder.

    model.depth_decoder.eval()
    # Disable training behaviour in the depth decoder.

    return model, checkpoint
    # Return the ready network and resolved checkpoint path.


def ReadImage(path, width, height):
    # ReadImage reproduces the first resize used by the training dataset.
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    # Read the source image in OpenCV BGR order.

    if image is None:
        # Stop when an expected sequence image cannot be decoded.
        raise RuntimeError(f"Could not read RGB image: {path}")

    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    # Resize the source image to the DF-VO working resolution.

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert OpenCV BGR into the RGB ordering used during training.

    image = image.astype(np.float32) / 255.0
    # Convert pixels into float32 values between zero and one.

    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    # Convert HWC RGB into a BCHW tensor containing one image.

    return tensor
    # Return the working-resolution input tensor.


def PredictDepth(model, tensor, width, height, device):
    # PredictDepth reproduces training preprocessing and returns metric depth.
    tensor = tensor.to(device, non_blocking=device.type == "cuda")
    # Transfer the image tensor to the selected inference device.

    tensor = torch.nn.functional.interpolate(
        tensor,
        size=(model.feed_height, model.feed_width),
        mode="bilinear",
        align_corners=False,
    )
    # Stretch the working image to the checkpoint feed size exactly as training did.

    with torch.no_grad():
        # Disable gradient storage to reduce memory usage.
        depth = model.inference_depth(tensor)
        # Predict metric depth using the configured multiplier.

        depth = torch.nn.functional.interpolate(
            depth,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        # Resize prediction back to the pose-dump image size.

    depth = depth[0, 0].detach().cpu().numpy().astype(np.float32)
    # Remove batch and channel dimensions and return data to CPU memory.

    depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0).astype(np.float32)
    # Replace invalid or nonpositive predictions with zero.

    return depth
    # Return one metric depth image in metres.


def SaveDepth(depth, name, npydir, pngdir):
    # SaveDepth writes one raw metre map and one millimetre PNG.
    stem = os.path.splitext(name)[0]
    # Remove the source image extension.

    np.save(os.path.join(npydir, stem + ".npy"), depth)
    # Save float32 metric depth without quantization.

    depthmm = np.clip(depth * 1000.0, 0.0, 65535.0).astype(np.uint16)
    # Convert metres into the common uint16 millimetre representation.

    written = cv2.imwrite(os.path.join(pngdir, stem + ".png"), depthmm)
    # Save the millimetre depth image.

    if not written:
        # Stop if OpenCV could not write the output image.
        raise RuntimeError(f"Could not write depth PNG for {name}")


def SaveSummary(path, summary):
    # SaveSummary writes reproducibility information as formatted JSON.
    with open(path, "w") as summaryfile:
        # Open the summary output path for writing.
        json.dump(summary, summaryfile, indent=2)
        # Write readable JSON with stable indentation.


def RunExport(cfg):
    # RunExport performs fine-tuned Monodepth2 inference over one sequence.
    posedump = os.path.abspath(cfg["input"]["pose-dump"])
    # Resolve the Astra-tuned DF-VO pose dump path.

    imagedir = os.path.abspath(cfg["input"]["image-dir"])
    # Resolve the sequence RGB folder.

    names, width, height = ReadPoseDump(posedump)
    # Read exact image order and output dimensions.

    maxframes = int(cfg.get("run", {}).get("max-frames", 0))
    # Read an optional smoke-test frame limit.

    if maxframes > 0:
        # Limit processing only when a positive value is configured.
        names = names[:maxframes]

    overwrite = bool(cfg.get("run", {}).get("overwrite", False))
    # Read whether previous exported predictions should be removed.

    npydir = os.path.abspath(cfg["output"]["depth-npy-dir"])
    # Resolve the raw metric depth folder.

    pngdir = os.path.abspath(cfg["output"]["depth-png-dir"])
    # Resolve the millimetre depth folder.

    summarypath = os.path.abspath(cfg["output"]["summary-path"])
    # Resolve the inference summary path.

    PrepareFolder(npydir, overwrite)
    # Prepare the NumPy depth output.

    PrepareFolder(pngdir, overwrite)
    # Prepare the PNG depth output.

    os.makedirs(os.path.dirname(summarypath), exist_ok=True)
    # Ensure the summary parent folder exists.

    device = SelectDevice(cfg["model"].get("device", "auto"))
    # Select CUDA or CPU according to configuration and availability.

    model, checkpoint = BuildModel(cfg, width, height, device)
    # Load the Astra fine-tuned Monodepth2 checkpoint.

    framemedians = []
    # framemedians stores one median predicted depth per frame.

    frameminimums = []
    # frameminimums stores one minimum positive depth per frame.

    framemaximums = []
    # framemaximums stores one maximum positive depth per frame.

    print("Checkpoint       :", checkpoint)
    # Report the checkpoint used for inference.

    print("Device           :", device)
    # Report whether inference uses CUDA or CPU.

    print("Pose image size  :", (width, height))
    # Report the saved output resolution.

    print("Network feed size:", (model.feed_width, model.feed_height))
    # Report the checkpoint input resolution.

    print("Frames requested :", len(names))
    # Report the number of expected sequence predictions.

    for index, name in enumerate(names):
        # Process each image in exact pose-dump order.
        imagepath = os.path.join(imagedir, name)
        # Build the full RGB image path.

        if not os.path.isfile(imagepath):
            # Missing images would break frame-to-pose correspondence.
            raise FileNotFoundError(f"Missing pose-dump image: {imagepath}")

        tensor = ReadImage(imagepath, width, height)
        # Load and resize the RGB image as used during training.

        depth = PredictDepth(model, tensor, width, height, device)
        # Generate one metric depth prediction.

        SaveDepth(depth, name, npydir, pngdir)
        # Save raw and millimetre representations.

        valid = depth > 0.0
        # Select valid positive predictions.

        if np.any(valid):
            # Record frame statistics when prediction contains valid depth.
            framemedians.append(float(np.median(depth[valid])))
            # Store median predicted depth.

            frameminimums.append(float(np.min(depth[valid])))
            # Store minimum predicted depth.

            framemaximums.append(float(np.max(depth[valid])))
            # Store maximum predicted depth.

        if (index + 1) % 20 == 0 or index + 1 == len(names):
            # Print regular progress and the final frame.
            print(f"[MONODEPTH] exported={index + 1}/{len(names)} frame={name}")

    summary = {
        "method": "Monodepth2 fine-tuned using Astra depth supervision",
        "checkpoint": checkpoint,
        "pose-dump": posedump,
        "image-dir": imagedir,
        "depth-npy-dir": npydir,
        "depth-png-dir": pngdir,
        "device": str(device),
        "frame-count": len(names),
        "output-width": width,
        "output-height": height,
        "feed-width": int(model.feed_width),
        "feed-height": int(model.feed_height),
        "dataset-convention": "tum",
        "stereo-baseline-multiplier": 1.0,
        "median-frame-depth-metres": float(np.median(framemedians)),
        "minimum-predicted-depth-metres": float(np.min(frameminimums)),
        "maximum-predicted-depth-metres": float(np.max(framemaximums)),
    }
    # Store the settings and sequence-level prediction statistics.

    SaveSummary(summarypath, summary)
    # Save permanent inference metadata for later evaluation.

    print("Depth maps saved :", len(names))
    # Report the completed prediction count.

    print("Summary saved    :", summarypath)
    # Report the reproducibility summary path.


def Main():
    # Main is the command-line entry point.
    parser = argparse.ArgumentParser()
    # Create the command-line parser.

    parser.add_argument("--config", required=True, type=str)
    # Require the Monodepth2 exporter YAML path.

    arguments = parser.parse_args()
    # Parse command-line arguments.

    config = LoadConfig(arguments.config)
    # Load the selected sequence configuration.

    RunExport(config)
    # Export fine-tuned Monodepth2 depth maps.


if __name__ == "__main__":
    # Run only when this script is executed directly.
    Main()
    # Start the exporter.
