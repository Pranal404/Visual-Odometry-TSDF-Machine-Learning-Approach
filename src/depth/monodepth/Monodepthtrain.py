"""
This script fine-tunes DF-VO Monodepth2 using aligned Astra RGB and depth.

Training uses complete indoor sequences 01 to 20, while validation uses the
separate sequences 21 to 25. Astra uint16 depth is converted from millimetres
to metres and only configured valid sensor pixels contribute to supervision.

The script records the optimization loss and the most relevant metric-depth
measures: valid-depth ratio, mean absolute error, root mean squared error,
absolute relative error, and delta-one accuracy. It saves CSV and JSON history,
training plots, fixed qualitative validation panels, best and last
DF-VO-compatible weights, and a resumable training state. Learning-rate
scheduling, early stopping, gradient clipping, deterministic seeds, and mild
RGB augmentation improve reliability without changing network preprocessing.
"""

import argparse  # argparse reads the required training configuration path.
import csv  # csv writes one compact row of metrics for every epoch.
import glob  # glob lists RGB and depth PNG images.
import json  # json saves detailed history and the final experiment summary.
import os  # os handles paths and output folders.
import random  # random controls deterministic data augmentation.
import re  # re extracts matching frame numbers from filenames.
import shutil  # shutil optionally recreates the experiment folder.
import sys  # sys adds the DF-VO repository to Python's import search path.

import cv2  # cv2 reads, resizes, and visualizes RGB and depth images.
import matplotlib  # matplotlib creates noninteractive training plots.
matplotlib.use("Agg")  # Agg allows plot generation without opening a window.
import matplotlib.pyplot as plt  # pyplot draws loss and metric curves.
import numpy as np  # numpy handles image arrays and summary calculations.
import torch  # torch provides neural-network training and checkpoint support.
import torch.nn as nn  # nn supplies the supervised loss base class.
import yaml  # yaml reads the experiment configuration.
from torch.utils.data import DataLoader, Dataset  # DataLoader builds batches from the custom dataset.

RepositoryPath = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# Resolve the DF-VO root from libs/DepthEstimators/Monodepth/Monodepthtrain.py.

if RepositoryPath not in sys.path:
    # Add the repository root when the script is executed directly by filename.
    sys.path.insert(0, RepositoryPath)
    # Make the repository-local libs package importable.

from libs.deep_models.depth.monodepth2.monodepth2 import Monodepth2DepthNet
# Import the exact Monodepth2 wrapper used by DF-VO.


def LoadConfig(path):
    # LoadConfig safely reads the YAML experiment configuration.
    with open(path, "r") as configfile:
        # Open the configuration in read-only mode.
        return yaml.safe_load(configfile)
        # Convert YAML into a Python dictionary.


def FrameKey(path):
    # FrameKey extracts the trailing frame number used to pair RGB and depth.
    stem = os.path.splitext(os.path.basename(path))[0]
    # Remove the directory and file extension.

    match = re.search(r"(\d+)$", stem)
    # Search for one or more digits at the end of the filename.

    return match.group(1) if match else stem
    # Return the numeric key, or the complete stem when no number exists.


def ReadDepthMetres(path):
    # ReadDepthMetres loads Astra depth and converts millimetres to metres.
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    # Preserve the original uint16 sensor values.

    if depth is None:
        # Stop clearly when a depth image cannot be decoded.
        raise RuntimeError(f"Could not read Astra depth: {path}")

    if depth.dtype == np.uint16:
        # Astra depth PNG files use unsigned 16-bit millimetres.
        depth = depth.astype(np.float32) / 1000.0
        # Convert millimetres into float32 metres.
    else:
        # Preserve numeric values for any already-metric source.
        depth = depth.astype(np.float32)

    return depth
    # Return a two-dimensional metric depth image.


def BuildSequencePaths(rootpath, names):
    # BuildSequencePaths resolves configured sequence names under one root.
    paths = []
    # paths stores one absolute folder for every requested sequence.

    for name in names:
        # Process each configured sequence identifier.
        if os.path.isabs(str(name)):
            # Keep explicitly absolute sequence paths unchanged.
            paths.append(os.path.abspath(str(name)))
        else:
            # Join relative sequence names to the configured dataset root.
            paths.append(os.path.abspath(os.path.join(rootpath, str(name))))

    return paths
    # Return the resolved sequence folder list.


class AstraPairs(Dataset):
    # AstraPairs provides aligned RGB, depth, and valid masks to PyTorch.

    def __init__(self, sequencepaths, width, height, depthmin, depthmax, augment, brightness, contrast, flipprobability, maximumsamples):
        # Store the working image width.
        self.width = int(width)
        # Store the working image height.
        self.height = int(height)
        # Store the minimum supervised sensor depth.
        self.depthmin = float(depthmin)
        # Store the maximum supervised sensor depth.
        self.depthmax = float(depthmax)
        # Store whether random training augmentation is enabled.
        self.augment = bool(augment)
        # Store the maximum multiplicative brightness variation.
        self.brightness = float(brightness)
        # Store the maximum multiplicative contrast variation.
        self.contrast = float(contrast)
        # Store the probability of a joint horizontal flip.
        self.flipprobability = float(flipprobability)
        # Create the aligned sample collection.
        self.samples = []

        for sequencepath in sequencepaths:
            # Build the RGB folder path for this sequence.
            rgbdir = os.path.join(sequencepath, "rgb")
            # Build the depth folder path for this sequence.
            depthdir = os.path.join(sequencepath, "depth")
            # List all RGB PNG files in deterministic order.
            rgbpaths = sorted(glob.glob(os.path.join(rgbdir, "*.png")))
            # List all depth PNG files in deterministic order.
            depthpaths = sorted(glob.glob(os.path.join(depthdir, "*.png")))

            if not rgbpaths:
                # Reject sequences that contain no RGB images.
                raise FileNotFoundError(f"No RGB images found in {rgbdir}")

            if not depthpaths:
                # Reject sequences that contain no depth images.
                raise FileNotFoundError(f"No depth images found in {depthdir}")

            rgbmap = {FrameKey(path): path for path in rgbpaths}
            # Map frame identifiers to RGB paths.

            depthmap = {FrameKey(path): path for path in depthpaths}
            # Map frame identifiers to depth paths.

            keys = sorted(set(rgbmap.keys()) & set(depthmap.keys()))
            # Keep frame identifiers present in both folders.

            if not keys:
                # Pairing cannot continue without matching filenames.
                raise RuntimeError(f"No matching RGB and depth pairs in {sequencepath}")

            for key in keys:
                # Add every aligned frame pair to the dataset.
                self.samples.append({
                    "rgbpath": rgbmap[key],
                    "depthpath": depthmap[key],
                    "sequence": os.path.basename(sequencepath),
                    "frame": key,
                })
                # Store paths and stable identifiers for later reporting.

            print(f"[DATA] {sequencepath}: {len(keys)} matched pairs")
            # Report the number of usable frames in this sequence.

        if not self.samples:
            # Stop if no sequence supplied any valid pair.
            raise RuntimeError("No matched Astra RGB and depth pairs were found.")

        maximumsamples = int(maximumsamples)
        # Convert the optional sample limit into an integer.

        if maximumsamples > 0:
            # Limit samples only for quick implementation checks.
            self.samples = self.samples[:maximumsamples]
            # Keep the first deterministic samples from the sequence collection.

    def __len__(self):
        # __len__ reports the number of aligned RGB-depth samples.
        return len(self.samples)
        # Return the complete dataset size.

    def __getitem__(self, index):
        # __getitem__ loads and prepares one aligned training sample.
        sample = self.samples[index]
        # Read the stored paths and identifiers for this index.

        image = cv2.imread(sample["rgbpath"], cv2.IMREAD_COLOR)
        # Load the RGB source image in OpenCV BGR order.

        if image is None:
            # Stop when an expected RGB image cannot be decoded.
            raise RuntimeError(f"Could not read RGB image: {sample['rgbpath']}")

        image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        # Resize RGB to the common DF-VO working resolution.

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Convert BGR uint8 into normalized float32 RGB.

        depth = ReadDepthMetres(sample["depthpath"])
        # Load the aligned Astra depth in metres.

        depth = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        # Resize depth without inventing interpolated sensor measurements.

        valid = np.isfinite(depth) & (depth >= self.depthmin) & (depth <= self.depthmax)
        # Keep finite sensor depths inside the supervised range.

        depth = np.where(valid, depth, 0.0).astype(np.float32)
        # Replace invalid sensor depth with zero.

        if self.augment:
            # Apply mild RGB augmentation only to training samples.
            brightnessfactor = random.uniform(1.0 - self.brightness, 1.0 + self.brightness)
            # Draw one multiplicative brightness factor.

            image = np.clip(image * brightnessfactor, 0.0, 1.0)
            # Apply brightness variation while preserving the valid pixel range.

            contrastfactor = random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            # Draw one multiplicative contrast factor.

            channelmean = np.mean(image, axis=(0, 1), keepdims=True)
            # Compute the RGB channel mean used as the contrast centre.

            image = np.clip((image - channelmean) * contrastfactor + channelmean, 0.0, 1.0)
            # Apply contrast variation without changing depth supervision.

            if random.random() < self.flipprobability:
                # Jointly flip RGB, depth, and mask to preserve alignment.
                image = np.ascontiguousarray(image[:, ::-1])
                # Reverse RGB columns and restore contiguous memory.

                depth = np.ascontiguousarray(depth[:, ::-1])
                # Reverse depth columns with the RGB image.

                valid = np.ascontiguousarray(valid[:, ::-1])
                # Reverse the valid-depth mask with both images.

        imagetensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        # Convert RGB from HWC into a contiguous CHW tensor.

        depthtensor = torch.from_numpy(depth).unsqueeze(0)
        # Convert depth into a one-channel tensor.

        masktensor = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        # Convert the valid mask into a one-channel float tensor.

        return {
            "rgb": imagetensor,
            "depth": depthtensor,
            "mask": masktensor,
            "sequence": sample["sequence"],
            "frame": sample["frame"],
        }
        # Return tensors and identifiers for this aligned sample.


class MaskedSmoothL1(nn.Module):
    # MaskedSmoothL1 computes robust metric loss only on valid Astra pixels.

    def __init__(self, beta):
        # Initialize the parent PyTorch module.
        super().__init__()
        # Create a per-pixel Smooth L1 loss.
        self.loss = nn.SmoothL1Loss(reduction="none", beta=float(beta))

    def forward(self, prediction, truth, mask):
        # forward calculates the valid-pixel robust depth loss.
        values = self.loss(prediction, truth) * mask
        # Compute and mask per-pixel Smooth L1 error.

        denominator = torch.clamp(mask.sum(), min=1.0)
        # Prevent division by zero for an empty sensor mask.

        return values.sum() / denominator
        # Return the mean error over valid sensor pixels.


def LogDepthLoss(prediction, truth, mask):
    # LogDepthLoss emphasizes relative metric error across near and far depth.
    prediction = torch.clamp(prediction, min=1e-3)
    # Ensure predicted depth is positive before taking logarithms.

    truth = torch.clamp(truth, min=1e-3)
    # Ensure reference depth is positive before taking logarithms.

    values = torch.abs(torch.log(prediction) - torch.log(truth)) * mask
    # Compute valid-pixel absolute logarithmic error.

    denominator = torch.clamp(mask.sum(), min=1.0)
    # Prevent division by zero for an empty mask.

    return values.sum() / denominator
    # Return mean logarithmic depth error.


def EdgeSmoothnessLoss(prediction, image):
    # EdgeSmoothnessLoss encourages smooth depth except at RGB image edges.
    meanprediction = torch.mean(prediction, dim=(2, 3), keepdim=True)
    # Compute one average predicted depth per image.

    normalized = prediction / torch.clamp(meanprediction, min=1e-3)
    # Normalize depth so smoothness does not depend on scene scale.

    depthx = torch.abs(normalized[:, :, :, 1:] - normalized[:, :, :, :-1])
    # Compute horizontal depth gradients.

    depthy = torch.abs(normalized[:, :, 1:, :] - normalized[:, :, :-1, :])
    # Compute vertical depth gradients.

    imagex = torch.mean(torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]), dim=1, keepdim=True)
    # Compute average horizontal RGB gradients.

    imagey = torch.mean(torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]), dim=1, keepdim=True)
    # Compute average vertical RGB gradients.

    smoothx = depthx * torch.exp(-imagex)
    # Reduce horizontal smoothing at visible RGB boundaries.

    smoothy = depthy * torch.exp(-imagey)
    # Reduce vertical smoothing at visible RGB boundaries.

    return smoothx.mean() + smoothy.mean()
    # Return the combined edge-aware smoothness penalty.


class MetricAccumulator:
    # MetricAccumulator stores sufficient statistics for global depth metrics.

    def __init__(self):
        # Initialize every accumulated sum and count.
        self.pixelcount = 0
        # Count all valid reference pixels.
        self.totalpixels = 0
        # Count all pixels before masking.
        self.absolutesum = 0.0
        # Sum absolute metric errors.
        self.squaredsum = 0.0
        # Sum squared metric errors.
        self.absrelsum = 0.0
        # Sum absolute relative errors.
        self.deltaone = 0
        # Count pixels below the first delta threshold.

    def Update(self, prediction, truth, mask):
        # Update adds one batch of valid-pixel metric statistics.
        valid = mask > 0.5
        # Convert the float mask into a boolean selector.

        self.totalpixels += int(mask.numel())
        # Count every pixel in this batch.

        count = int(valid.sum().item())
        # Count valid reference pixels in this batch.

        if count == 0:
            # Ignore metric calculations for an empty valid mask.
            return

        predicted = torch.clamp(prediction[valid].detach().float(), min=1e-3)
        # Extract positive float32 predictions at valid sensor pixels.

        reference = torch.clamp(truth[valid].detach().float(), min=1e-3)
        # Extract positive float32 reference depths.

        difference = predicted - reference
        # Compute signed metric error.

        absolute = torch.abs(difference)
        # Compute absolute metric error.

        ratio = torch.maximum(predicted / reference, reference / predicted)
        # Compute the symmetric prediction-to-reference ratio.

        self.pixelcount += count
        # Add valid pixels to the global count.

        self.absolutesum += float(absolute.sum().item())
        # Add absolute errors.

        self.squaredsum += float((difference * difference).sum().item())
        # Add squared errors.

        self.absrelsum += float((absolute / reference).sum().item())
        # Add absolute relative errors.

        self.deltaone += int((ratio < 1.25).sum().item())
        # Count predictions within the first accuracy threshold.

    def Summary(self):
        # Summary converts accumulated statistics into named metrics.
        count = max(self.pixelcount, 1)
        # Protect divisions when no valid pixels were observed.

        total = max(self.totalpixels, 1)
        # Protect the valid-ratio denominator.

        return {
            "validratio": float(self.pixelcount / total),
            "mae": float(self.absolutesum / count),
            "rmse": float(np.sqrt(self.squaredsum / count)),
            "absrel": float(self.absrelsum / count),
            "delta1": float(self.deltaone / count),
        }
        # Return the core sequence-level metric-depth measures.


def SeedEverything(seed):
    # SeedEverything makes data order and augmentation reproducible.
    random.seed(seed)
    # Seed Python random operations.

    np.random.seed(seed)
    # Seed NumPy random operations.

    torch.manual_seed(seed)
    # Seed PyTorch CPU operations.

    torch.cuda.manual_seed_all(seed)
    # Seed all visible CUDA devices.

    torch.backends.cudnn.deterministic = True
    # Request deterministic CUDA convolution algorithms.

    torch.backends.cudnn.benchmark = False
    # Disable shape benchmarking that can vary algorithm selection.


def SeedWorker(workerid):
    # SeedWorker gives each DataLoader worker a reproducible random state.
    _ = workerid
    # Mark the worker identifier as intentionally unused.

    workerseed = torch.initial_seed() % (2 ** 32)
    # Derive one stable 32-bit seed from PyTorch.

    np.random.seed(workerseed)
    # Seed NumPy inside this worker.

    random.seed(workerseed)
    # Seed Python augmentation inside this worker.


def ForwardDepth(model, image, targetheight, targetwidth):
    # ForwardDepth reproduces DF-VO preprocessing and returns working-size depth.
    networkimage = torch.nn.functional.interpolate(
        image,
        size=(model.feed_height, model.feed_width),
        mode="bilinear",
        align_corners=False,
    )
    # Resize RGB to the checkpoint feed resolution.

    outputs = model.inference(networkimage)
    # Run the encoder and depth decoder.

    prediction = outputs["depth"][0] * model.stereo_baseline_multiplier
    # Convert scale-zero prediction into metric depth.

    prediction = torch.nn.functional.interpolate(
        prediction,
        size=(targetheight, targetwidth),
        mode="bilinear",
        align_corners=False,
    )
    # Resize prediction back to Astra working resolution.

    return prediction
    # Return one-channel metric depth for the complete batch.


def RunEpoch(model, loader, optimizer, scaler, smoothloss, cfg, device, training):
    # RunEpoch performs one complete training or validation pass.
    if training:
        # Enable training behaviour for weight updates.
        model.encoder.train()
        # Put the encoder into training mode.

        model.depth_decoder.train()
        # Put the decoder into training mode.
    else:
        # Disable stochastic training behaviour during validation.
        model.encoder.eval()
        # Put the encoder into evaluation mode.

        model.depth_decoder.eval()
        # Put the decoder into evaluation mode.

    metrictotal = MetricAccumulator()
    # Create global metric-depth accumulators for this epoch.

    losstotal = 0.0
    # Sum the total optimization loss over batches.

    batchcount = 0
    # Count processed batches.

    logweight = float(cfg["loss"].get("logweight", 0.2))
    # Read the logarithmic depth loss weight.

    edgeweight = float(cfg["loss"].get("edgeweight", 0.001))
    # Read the edge-aware smoothness loss weight.

    clipnorm = float(cfg["train"].get("clipnorm", 1.0))
    # Read the maximum gradient norm.

    ampenabled = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    # Enable mixed precision only when configured on CUDA.

    context = torch.enable_grad() if training else torch.no_grad()
    # Select gradient tracking for training and no-gradient mode for validation.

    with context:
        # Apply the selected gradient context to the entire epoch.
        for batch in loader:
            # Process each RGB-depth batch.
            image = batch["rgb"].to(device, non_blocking=device.type == "cuda")
            # Transfer RGB images to the selected device.

            truth = batch["depth"].to(device, non_blocking=device.type == "cuda")
            # Transfer metric reference depth to the selected device.

            mask = batch["mask"].to(device, non_blocking=device.type == "cuda")
            # Transfer valid-depth masks to the selected device.

            if training:
                # Clear gradients before computing the current batch.
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=ampenabled):
                # Use mixed precision on CUDA to reduce memory and improve speed.
                prediction = ForwardDepth(model, image, truth.shape[-2], truth.shape[-1])
                # Predict metric depth at the Astra working resolution.

                smoothvalue = smoothloss(prediction, truth, mask)
                # Compute robust supervised metric error.

                logvalue = LogDepthLoss(prediction, truth, mask)
                # Compute relative logarithmic depth error.

                edgevalue = EdgeSmoothnessLoss(prediction, image)
                # Compute edge-aware spatial regularization.

                loss = smoothvalue + logweight * logvalue + edgeweight * edgevalue
                # Combine configured loss components into the optimization objective.

            if training:
                # Backpropagate and update weights only during training.
                scaler.scale(loss).backward()
                # Scale the loss and compute gradients.

                scaler.unscale_(optimizer)
                # Restore true gradient magnitudes before clipping.

                torch.nn.utils.clip_grad_norm_(
                    list(model.encoder.parameters()) + list(model.depth_decoder.parameters()),
                    max_norm=clipnorm,
                )
                # Limit extreme gradients for stable fine-tuning.

                scaler.step(optimizer)
                # Apply the optimizer update when gradients are finite.

                scaler.update()
                # Update the automatic mixed-precision scale.

            metrictotal.Update(prediction, truth, mask)
            # Accumulate standard metric-depth evaluation values.

            losstotal += float(loss.detach().item())
            # Add total batch loss.

            batchcount += 1
            # Increment the processed batch count.

    denominator = max(batchcount, 1)
    # Protect mean loss calculations from empty loaders.

    summary = metrictotal.Summary()
    # Convert accumulated metric statistics into final values.

    summary["loss"] = float(losstotal / denominator)
    # Add the averaged combined optimization loss.

    return summary
    # Return all training or validation measurements.


def SaveWeights(model, outdir):
    # SaveWeights writes DF-VO-compatible encoder and decoder checkpoints.
    os.makedirs(outdir, exist_ok=True)
    # Create the checkpoint folder and parent folders.

    encoder = dict(model.encoder.state_dict())
    # Copy encoder parameters into a mutable dictionary.

    encoder["height"] = int(model.feed_height)
    # Store the network feed height required by DF-VO.

    encoder["width"] = int(model.feed_width)
    # Store the network feed width required by DF-VO.

    encoder["dataset"] = "tum"
    # Record the depth conversion convention used for Astra training.

    encoder["stereobaselinemultiplier"] = 1.0
    # Record the metric scale multiplier needed for inference.

    torch.save(encoder, os.path.join(outdir, "encoder.pth"))
    # Save encoder parameters and inference metadata.

    torch.save(model.depth_decoder.state_dict(), os.path.join(outdir, "depth.pth"))
    # Save depth-decoder parameters.


def SaveState(path, epoch, model, optimizer, scheduler, scaler, bestscore, badepochs, history):
    # SaveState writes everything required to resume an interrupted experiment.
    state = {
        "epoch": int(epoch),
        "encoder": model.encoder.state_dict(),
        "decoder": model.depth_decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "bestscore": float(bestscore),
        "badepochs": int(badepochs),
        "history": history,
    }
    # Build the complete resumable training state.

    torch.save(state, path)
    # Serialize the state to disk.


def LoadState(path, model, optimizer, scheduler, scaler, device):
    # LoadState restores an interrupted training experiment.
    state = torch.load(path, map_location=device)
    # Load the saved state onto the active device.

    model.encoder.load_state_dict(state["encoder"])
    # Restore encoder parameters.

    model.depth_decoder.load_state_dict(state["decoder"])
    # Restore depth-decoder parameters.

    optimizer.load_state_dict(state["optimizer"])
    # Restore Adam optimizer moments.

    scheduler.load_state_dict(state["scheduler"])
    # Restore learning-rate scheduler state.

    scaler.load_state_dict(state["scaler"])
    # Restore mixed-precision scaling state.

    return (
        int(state["epoch"]) + 1,
        float(state["bestscore"]),
        int(state["badepochs"]),
        list(state["history"]),
    )
    # Return the next epoch and restored experiment history.


def FlattenRow(epoch, learningrate, trainmetrics, valmetrics):
    # FlattenRow converts nested train and validation metrics into one CSV row.
    row = {
        "epoch": int(epoch),
        "learningrate": float(learningrate),
    }
    # Start with epoch and optimizer learning rate.

    for name, value in trainmetrics.items():
        # Add every training metric with an explicit prefix.
        row["train" + name] = float(value)

    for name, value in valmetrics.items():
        # Add every validation metric with an explicit prefix.
        row["val" + name] = float(value)

    return row
    # Return one flat history record.


def SaveHistory(outdir, history):
    # SaveHistory writes CSV, JSON, and publication-ready metric plots.
    jsonpath = os.path.join(outdir, "history.json")
    # Build the detailed JSON history path.

    with open(jsonpath, "w") as historyfile:
        # Open JSON history for replacement.
        json.dump(history, historyfile, indent=2)
        # Save all epoch records in readable JSON.

    csvpath = os.path.join(outdir, "history.csv")
    # Build the compact CSV history path.

    with open(csvpath, "w", newline="") as historyfile:
        # Open CSV history for replacement.
        writer = csv.DictWriter(historyfile, fieldnames=list(history[0].keys()))
        # Create a writer using stable keys from the first epoch.

        writer.writeheader()
        # Write the CSV column names.

        writer.writerows(history)
        # Write all recorded epoch rows.

    epochs = [row["epoch"] for row in history]
    # Extract epoch numbers for horizontal plot coordinates.

    plt.figure(figsize=(9, 5))
    # Create the optimization-loss figure.

    plt.plot(epochs, [row["trainloss"] for row in history], label="Training loss")
    # Plot total training loss.

    plt.plot(epochs, [row["valloss"] for row in history], label="Validation loss")
    # Plot total validation loss.

    plt.xlabel("Epoch")
    # Label the horizontal axis.

    plt.ylabel("Combined loss")
    # Label the vertical axis.

    plt.title("Monodepth2 Astra fine-tuning loss")
    # Add a descriptive figure title.

    plt.grid(True, alpha=0.3)
    # Add light grid lines for readability.

    plt.legend()
    # Identify training and validation curves.

    plt.tight_layout()
    # Prevent labels from being cropped.

    plt.savefig(os.path.join(outdir, "trainingloss.png"), dpi=180)
    # Save the loss figure.

    plt.close()
    # Release the figure memory.

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    # Create a four-panel validation metric figure.

    axes[0, 0].plot(epochs, [row["valmae"] for row in history], color="tab:blue")
    # Plot validation mean absolute error.

    axes[0, 0].set_title("Validation MAE")
    # Title the MAE panel.

    axes[0, 0].set_ylabel("Metres")
    # Label MAE units.

    axes[0, 1].plot(epochs, [row["valrmse"] for row in history], color="tab:red")
    # Plot validation root mean squared error.

    axes[0, 1].set_title("Validation RMSE")
    # Title the RMSE panel.

    axes[0, 1].set_ylabel("Metres")
    # Label RMSE units.

    axes[1, 0].plot(epochs, [row["valabsrel"] for row in history], color="tab:green")
    # Plot validation absolute relative error.

    axes[1, 0].set_title("Validation absolute relative error")
    # Title the relative-error panel.

    axes[1, 0].set_ylabel("Ratio")
    # Label relative-error units.

    axes[1, 1].plot(epochs, [row["valdelta1"] for row in history], color="tab:purple")
    # Plot validation delta-one accuracy.

    axes[1, 1].set_title("Validation delta 1 accuracy")
    # Title the accuracy panel.

    axes[1, 1].set_ylabel("Fraction")
    # Label accuracy units.

    for axis in axes.flat:
        # Apply common formatting to every metric panel.
        axis.set_xlabel("Epoch")
        # Label the horizontal axis.

        axis.grid(True, alpha=0.3)
        # Add light grid lines.

    figure.tight_layout()
    # Prevent panel labels from overlapping.

    figure.savefig(os.path.join(outdir, "validationmetrics.png"), dpi=180)
    # Save the validation metric figure.

    plt.close(figure)
    # Release the multi-panel figure memory.


def ColourDepth(depth, minimum, maximum):
    # ColourDepth converts one metric depth map into a thermal visualization.
    normalized = np.clip((depth - minimum) / max(maximum - minimum, 1e-6), 0.0, 1.0)
    # Normalize configured metric depth into zero to one.

    image = np.round(normalized * 255.0).astype(np.uint8)
    # Convert normalized depth into an eight-bit image.

    return cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    # Apply the Turbo thermal colour map.


def SaveQualitative(model, dataset, outdir, epoch, device, depthmin, depthmax, samplecount):
    # SaveQualitative writes fixed RGB, reference, prediction, and error panels.
    model.encoder.eval()
    # Put the encoder into evaluation mode.

    model.depth_decoder.eval()
    # Put the decoder into evaluation mode.

    indices = np.linspace(0, len(dataset) - 1, min(samplecount, len(dataset)), dtype=int)
    # Select fixed frames spread across validation sequences.

    epochdir = os.path.join(outdir, "qualitative", f"epoch{epoch:02d}")
    # Build the qualitative output folder for this epoch.

    os.makedirs(epochdir, exist_ok=True)
    # Create the qualitative output folder.

    with torch.no_grad():
        # Disable gradients during qualitative inference.
        for sampleindex, datasetindex in enumerate(indices):
            # Process each fixed validation sample.
            sample = dataset[int(datasetindex)]
            # Load one unaugmented validation sample.

            image = sample["rgb"].unsqueeze(0).to(device)
            # Add a batch dimension and move RGB to the active device.

            truth = sample["depth"][0].numpy()
            # Convert reference depth into a two-dimensional NumPy array.

            mask = sample["mask"][0].numpy() > 0.5
            # Convert the valid-depth mask into a boolean array.

            prediction = ForwardDepth(model, image, truth.shape[0], truth.shape[1])
            # Predict metric depth at Astra working resolution.

            prediction = prediction[0, 0].detach().cpu().numpy()
            # Convert prediction into a two-dimensional NumPy array.

            rgb = np.round(sample["rgb"].permute(1, 2, 0).numpy()[:, :, ::-1] * 255.0).astype(np.uint8)
            # Convert normalized RGB tensor back into OpenCV BGR.

            truthcolour = ColourDepth(truth, depthmin, depthmax)
            # Create the reference thermal depth panel.

            predictioncolour = ColourDepth(prediction, depthmin, depthmax)
            # Create the predicted thermal depth panel.

            error = np.zeros_like(truth, dtype=np.float32)
            # Start an empty absolute-error image.

            error[mask] = np.abs(prediction[mask] - truth[mask])
            # Fill valid pixels with absolute metric error.

            errorcolour = ColourDepth(error, 0.0, 1.0)
            # Visualize absolute error from zero to one metre.

            invalid = (~mask).astype(np.uint8) * 255
            # Build an image marking invalid sensor pixels.

            truthcolour[invalid > 0] = 0
            # Make invalid reference pixels black.

            errorcolour[invalid > 0] = 0
            # Make invalid error pixels black.

            panel = np.concatenate([rgb, truthcolour, predictioncolour, errorcolour], axis=1)
            # Place RGB, reference, prediction, and error side by side.

            labelheight = 28
            # Reserve a fixed-height title strip.

            labelled = np.zeros((panel.shape[0] + labelheight, panel.shape[1], 3), dtype=np.uint8)
            # Create the labelled output canvas.

            labelled[labelheight:] = panel
            # Place the visual panels below the title strip.

            panelwidth = rgb.shape[1]
            # Read one panel width for label positioning.

            labels = ["RGB", "Astra reference", "Monodepth2 prediction", "Absolute error"]
            # Define horizontal panel labels.

            for labelindex, label in enumerate(labels):
                # Draw one label above each visual panel.
                cv2.putText(
                    labelled,
                    label,
                    (labelindex * panelwidth + 8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                # Render readable horizontal text.

            filename = f"{sampleindex:02d}_{sample['sequence']}_{sample['frame']}.png"
            # Build a stable qualitative filename.

            cv2.imwrite(os.path.join(epochdir, filename), labelled)
            # Save the complete qualitative panel.


def PrintEpoch(epoch, learningrate, trainmetrics, valmetrics):
    # PrintEpoch reports the most important training and validation measurements.
    print(
        f"[EPOCH {epoch:02d}] "
        f"lr={learningrate:.2e} "
        f"trainloss={trainmetrics['loss']:.5f} "
        f"valloss={valmetrics['loss']:.5f} "
        f"valmae={valmetrics['mae']:.4f}m "
        f"valrmse={valmetrics['rmse']:.4f}m "
        f"valabsrel={valmetrics['absrel']:.4f} "
        f"valdelta1={valmetrics['delta1']:.4f}"
    )
    # Print one concise progress line suitable for a saved run log.


def Main():
    # Main configures data, optimization, metrics, and checkpoint management.
    parser = argparse.ArgumentParser()
    # Create the command-line parser.

    parser.add_argument("--config", required=True, type=str)
    # Require a YAML experiment configuration.

    arguments = parser.parse_args()
    # Parse the command-line values.

    config = LoadConfig(arguments.config)
    # Read the training configuration.

    seed = int(config["train"].get("seed", 42))
    # Read the global reproducibility seed.

    SeedEverything(seed)
    # Initialize deterministic random states.

    devicename = str(config["train"].get("device", "cuda")).lower()
    # Read the requested training device.

    if devicename == "cuda" and not torch.cuda.is_available():
        # Explicit CUDA training must not silently fall back to slow CPU execution.
        raise RuntimeError("CUDA was requested but is not available.")

    if devicename not in {"cuda", "cpu"}:
        # Reject unsupported or misspelled device names.
        raise ValueError("train.device must be cuda or cpu.")

    device = torch.device(devicename)
    # Create the configured PyTorch device.

    rootpath = os.path.abspath(config["data"]["rootdir"])
    # Resolve the Astra training dataset root.

    trainpaths = BuildSequencePaths(rootpath, config["data"]["trainseqs"])
    # Resolve independent training sequence folders.

    valpaths = BuildSequencePaths(rootpath, config["data"]["valseqs"])
    # Resolve independent validation sequence folders.

    if set(trainpaths) & set(valpaths):
        # Sequence-level overlap would invalidate validation generalization.
        raise RuntimeError("Training and validation sequence folders overlap.")

    width = int(config["data"]["width"])
    # Read the common Astra working width.

    height = int(config["data"]["height"])
    # Read the common Astra working height.

    depthmin = float(config["data"]["depthmin"])
    # Read the minimum supervised Astra depth.

    depthmax = float(config["data"]["depthmax"])
    # Read the maximum supervised Astra depth.

    augmentconfig = config.get("augmentation", {})
    # Read optional RGB augmentation settings.

    traindataset = AstraPairs(
        trainpaths,
        width,
        height,
        depthmin,
        depthmax,
        bool(augmentconfig.get("enable", True)),
        float(augmentconfig.get("brightness", 0.1)),
        float(augmentconfig.get("contrast", 0.1)),
        float(augmentconfig.get("flipprobability", 0.5)),
        int(config["data"].get("maximumtrainsamples", 0)),
    )
    # Build the augmented training dataset.

    valdataset = AstraPairs(
        valpaths,
        width,
        height,
        depthmin,
        depthmax,
        False,
        0.0,
        0.0,
        0.0,
        int(config["data"].get("maximumvalidationsamples", 0)),
    )
    # Build the fixed unaugmented validation dataset.

    batchsize = int(config["train"]["batch"])
    # Read the configured batch size.

    workercount = int(config["train"].get("workers", 4))
    # Read the number of parallel data-loading workers.

    generator = torch.Generator()
    # Create a reproducible DataLoader random generator.

    generator.manual_seed(seed)
    # Seed training sample shuffling.

    trainloader = DataLoader(
        traindataset,
        batch_size=batchsize,
        shuffle=True,
        num_workers=workercount,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=SeedWorker,
        generator=generator,
        persistent_workers=workercount > 0,
    )
    # Create reproducible shuffled training batches.

    valloader = DataLoader(
        valdataset,
        batch_size=batchsize,
        shuffle=False,
        num_workers=workercount,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=SeedWorker,
        persistent_workers=workercount > 0,
    )
    # Create deterministic validation batches.

    outputdir = os.path.abspath(config["train"]["outdir"])
    # Resolve the experiment output folder.

    overwrite = bool(config["train"].get("overwrite", False))
    # Read whether a previous experiment should be deleted.

    resumepath = str(config["train"].get("resumestate", "")).strip()
    # Read an optional interruption-recovery state path.

    if overwrite and os.path.isdir(outputdir) and not resumepath:
        # Remove an old experiment only for an explicit fresh run.
        shutil.rmtree(outputdir)

    os.makedirs(outputdir, exist_ok=True)
    # Create the experiment output folder.

    with open(os.path.join(outputdir, "trainingconfig.yml"), "w") as configfile:
        # Save the exact configuration used for this experiment.
        yaml.safe_dump(config, configfile, sort_keys=False)
        # Write readable YAML without alphabetically reordering sections.

    model = Monodepth2DepthNet(height, width)
    # Create the DF-VO Monodepth2 network.

    model.device = device
    # Ensure checkpoint loading uses CUDA.

    pretrainedpath = os.path.abspath(config["model"]["pretraineddir"])
    # Resolve the starting checkpoint folder.

    datasetconvention = str(config["model"].get("dataset", "tum"))
    # Read the required Monodepth2 metric depth convention.

    if datasetconvention != "tum":
        # Astra metric training requires the TUM depth range conversion.
        raise ValueError("model.dataset must be tum for Astra metric fine-tuning.")

    model.initialize_network_model(pretrainedpath, datasetconvention, True)
    # Load starting encoder and decoder weights in trainable mode.

    multiplier = float(config["model"].get("stereobaselinemultiplier", 1.0))
    # Read the post-prediction metric scale multiplier.

    if not np.isclose(multiplier, 1.0):
        # Reject the KITTI multiplier because Astra supervision is already metric.
        raise ValueError("model.stereobaselinemultiplier must be 1.0.")

    model.stereo_baseline_multiplier = multiplier
    # Apply the supervised Astra metric scale.

    parameters = list(model.encoder.parameters()) + list(model.depth_decoder.parameters())
    # Collect all trainable network parameters.

    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["train"]["learningrate"]),
        weight_decay=float(config["train"].get("weightdecay", 1e-6)),
    )
    # Create AdamW with mild regularization for continued fine-tuning.

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config["scheduler"].get("factor", 0.5)),
        patience=int(config["scheduler"].get("patience", 2)),
        min_lr=float(config["scheduler"].get("minimumlearningrate", 1e-7)),
    )
    # Reduce learning rate when validation MAE stops improving.

    ampenabled = bool(config["train"].get("amp", True)) and device.type == "cuda"
    # Enable mixed precision only for configured CUDA training.

    scaler = torch.amp.GradScaler("cuda", enabled=ampenabled)
    # Create the mixed-precision gradient scaler.

    smoothloss = MaskedSmoothL1(float(config["loss"].get("smoothbeta", 1.0))).to(device)
    # Create the robust supervised depth loss.

    startepoch = 1
    # Start a fresh experiment from epoch one by default.

    bestscore = float("inf")
    # Initialize the best validation MAE.

    badepochs = 0
    # Count epochs without meaningful validation improvement.

    history = []
    # Store flattened metric records for all completed epochs.

    if resumepath:
        # Restore a prior state when interruption recovery is requested.
        startepoch, bestscore, badepochs, history = LoadState(
            os.path.abspath(resumepath),
            model,
            optimizer,
            scheduler,
            scaler,
            device,
        )
        # Restore model, optimizer, scheduler, scaler, and history.

        print(f"[RESUME] next epoch={startepoch} best validation MAE={bestscore:.6f}")
        # Report the recovered experiment position.

    epochs = int(config["train"]["epochs"])
    # Read the maximum total epoch number.

    earlypatience = int(config["earlystopping"].get("patience", 6))
    # Read how many unimproved epochs are allowed.

    minimumchange = float(config["earlystopping"].get("minimumchange", 1e-4))
    # Read the minimum MAE reduction considered meaningful.

    saveevery = int(config["logging"].get("saveevery", 5))
    # Read the periodic checkpoint interval.

    qualitativeevery = int(config["logging"].get("qualitativeevery", 1))
    # Read the qualitative validation interval.

    qualitativecount = int(config["logging"].get("qualitativecount", 4))
    # Read the number of fixed qualitative examples.

    print("Training samples   :", len(traindataset))
    # Report training dataset size.

    print("Validation samples :", len(valdataset))
    # Report independent validation dataset size.

    print("Starting checkpoint:", pretrainedpath)
    # Report the initial model weights.

    print("Experiment output  :", outputdir)
    # Report where all results will be saved.

    for epoch in range(startepoch, epochs + 1):
        # Train and validate each requested epoch.
        learningrate = float(optimizer.param_groups[0]["lr"])
        # Record the learning rate used for this epoch.

        trainmetrics = RunEpoch(model, trainloader, optimizer, scaler, smoothloss, config, device, True)
        # Run one complete optimization pass.

        valmetrics = RunEpoch(model, valloader, optimizer, scaler, smoothloss, config, device, False)
        # Run one complete held-out validation pass.

        scheduler.step(valmetrics["mae"])
        # Adjust learning rate using validation metric-depth error.

        row = FlattenRow(epoch, learningrate, trainmetrics, valmetrics)
        # Convert nested measurements into one history record.

        history.append(row)
        # Add the current epoch to experiment history.

        SaveHistory(outputdir, history)
        # Update CSV, JSON, and plots after every epoch.

        PrintEpoch(epoch, learningrate, trainmetrics, valmetrics)
        # Print concise live training progress.

        improved = valmetrics["mae"] < bestscore - minimumchange
        # Determine whether validation MAE improved meaningfully.

        if improved:
            # Preserve the strongest metric-depth checkpoint.
            bestscore = float(valmetrics["mae"])
            # Update the best validation MAE.

            badepochs = 0
            # Reset the early-stopping counter.

            SaveWeights(model, os.path.join(outputdir, "best"))
            # Save DF-VO-compatible best weights.

            with open(os.path.join(outputdir, "bestmetrics.json"), "w") as metricsfile:
                # Open the best-metric summary for replacement.
                json.dump({"epoch": epoch, "train": trainmetrics, "validation": valmetrics}, metricsfile, indent=2)
                # Save the complete best-epoch metric record.

            print(f"[BEST] epoch={epoch} validation MAE={bestscore:.6f} m")
            # Report the new best checkpoint.
        else:
            # Count one epoch without meaningful validation improvement.
            badepochs += 1

        SaveWeights(model, os.path.join(outputdir, "last"))
        # Keep DF-VO-compatible weights for the most recent epoch.

        SaveState(
            os.path.join(outputdir, "trainingstate.pth"),
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            bestscore,
            badepochs,
            history,
        )
        # Save interruption-recovery state after every epoch.

        if saveevery > 0 and epoch % saveevery == 0:
            # Preserve periodic model snapshots for later analysis.
            SaveWeights(model, os.path.join(outputdir, f"epoch{epoch:02d}"))
            # Save one DF-VO-compatible periodic checkpoint.

        if qualitativeevery > 0 and epoch % qualitativeevery == 0:
            # Generate fixed qualitative validation examples at the configured interval.
            SaveQualitative(
                model,
                valdataset,
                outputdir,
                epoch,
                device,
                depthmin,
                depthmax,
                qualitativecount,
            )
            # Save RGB, Astra, prediction, and error panels.

        if badepochs >= earlypatience:
            # Stop when validation MAE has remained unimproved long enough.
            print(f"[EARLY STOP] no meaningful validation MAE improvement for {badepochs} epochs")
            # Report why training stopped before the maximum epoch.

            break
            # Exit the epoch loop while preserving best and last checkpoints.

    bestmetrics = {}
    # Prepare the final best-metric summary.

    bestmetricspath = os.path.join(outputdir, "bestmetrics.json")
    # Build the best-metric file path.

    if os.path.isfile(bestmetricspath):
        # Load best metrics when at least one epoch completed.
        with open(bestmetricspath, "r") as metricsfile:
            # Open the best-metric summary.
            bestmetrics = json.load(metricsfile)
            # Read the stored best-epoch measurements.

    summary = {
        "status": "complete",
        "trainingsequences": [os.path.basename(path) for path in trainpaths],
        "validationsequences": [os.path.basename(path) for path in valpaths],
        "trainingsamples": len(traindataset),
        "validationsamples": len(valdataset),
        "startingcheckpoint": pretrainedpath,
        "bestcheckpoint": os.path.join(outputdir, "best"),
        "lastcheckpoint": os.path.join(outputdir, "last"),
        "completedepochs": len(history),
        "best": bestmetrics,
    }
    # Build the final experiment summary.

    with open(os.path.join(outputdir, "trainingsummary.json"), "w") as summaryfile:
        # Open the final summary path.
        json.dump(summary, summaryfile, indent=2)
        # Save the complete experiment summary.

    print("Training complete.")
    # Report successful experiment completion.

    print("Best checkpoint:", os.path.join(outputdir, "best"))
    # Report the checkpoint intended for inference and TSDF.

    print("Metrics history:", os.path.join(outputdir, "history.csv"))
    # Report the primary table-ready training record.


if __name__ == "__main__":
    # Run training only when this file is executed directly.
    Main()
    # Start the complete training experiment.
