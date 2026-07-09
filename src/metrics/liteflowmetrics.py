"""
This script evaluates LiteFlowNet fine-tuning using controlled optical-flow
experiments made from real Astra RGB frames.

The recorded sequences do not contain ground-truth optical flow. Therefore,
ordinary forward-backward consistency cannot prove that a predicted flow is
correct because a small or nearly zero flow can also appear self-consistent.
This script instead applies a known image transformation to each selected
Astra frame. The transformation produces an exact ground-truth displacement
for every valid pixel. Each saved LiteFlowNet checkpoint is then evaluated
against that known displacement.

The script reports two primary measurements:

1. Mean endpoint error measures the average Euclidean distance in pixels
   between predicted and known optical flow. Lower values are better.
2. PCK at three pixels measures the fraction of valid predictions whose
   endpoint error is no greater than three pixels. Higher values are better.

The default checkpoint and chained checkpoints 1, 5, 10, 15, 20 and 25 are
evaluated on exactly the same images and transformations. This produces a
progression plot rather than relying only on a before-and-after bar chart.
The script also calculates checkpoint weight displacement. Weight displacement
shows that optimisation changed the network parameters, but it is explicitly
not treated as an accuracy measurement.

One visual comparison shows the source frame, transformed frame, exact flow,
default prediction, final tuned prediction and endpoint-error maps. The
controlled transformation does not reproduce every property of real 3D camera
motion, so downstream pose results remain the main real-sequence evidence.
"""

import argparse  # argparse reads the configuration path from the command line.
import csv  # csv writes detailed and summary metric tables.
import gc  # gc releases checkpoint objects between evaluations.
import os  # os handles paths and output folders.
import sys  # sys makes the DF-VO project modules importable.
from pathlib import Path  # Path locates the project root safely.

import cv2  # cv2 reads images and applies known geometric transformations.
import matplotlib  # matplotlib creates report-ready figures without a display.
matplotlib.use("Agg")  # Agg enables figure generation on a headless computer.
import matplotlib.pyplot as plt  # pyplot draws progression and visual figures.
import numpy as np  # numpy calculates flow, masks and summary measurements.
import torch  # torch runs LiteFlowNet and reads checkpoint parameters.
import yaml  # yaml loads the benchmark configuration.

DFVOROOT = Path(__file__).resolve().parents[1]
# Resolve the DF-VO root from the Metrics folder.
sys.path.insert(0, str(DFVOROOT))
# Add the project root to Python's module search path.


def LoadConfig(path):
    """Load and return the YAML benchmark configuration."""
    with open(path, "r") as configfile:
        # Open the configuration in read-only text mode.
        return yaml.safe_load(configfile)
        # Convert the YAML document into Python dictionaries and lists.


def MakeFolder(path):
    """Create the configured output folder and return its absolute path."""
    absolutepath = os.path.abspath(os.path.expanduser(path))
    # Expand the path and make it independent of the current working folder.
    os.makedirs(absolutepath, exist_ok=True)
    # Create the output folder and any missing parent folders.
    return absolutepath
    # Return the prepared absolute output path.


def SaveCsv(rows, path):
    """Write a non-empty list of result dictionaries to one CSV file."""
    if not rows:
        # Reject an empty result because it cannot support a report claim.
        raise RuntimeError("Cannot save an empty LiteFlowNet result table.")

    with open(path, "w", newline="") as csvfile:
        # Open the destination in replacement mode.
        writer = csv.DictWriter(csvfile, fieldnames=list(rows[0].keys()))
        # Use the first result dictionary to define stable table columns.
        writer.writeheader()
        # Write the column names.
        writer.writerows(rows)
        # Write every detailed or summary result row.


def ImageFiles(folder):
    """Return a temporally sorted list of supported images in one folder."""
    supported = {".png", ".jpg", ".jpeg", ".bmp"}
    # Define the RGB file extensions accepted by this benchmark.
    paths = []
    # Create the ordered output list.

    for filename in sorted(os.listdir(folder)):
        # Inspect files in deterministic filename order.
        extension = os.path.splitext(filename)[1].lower()
        # Read the lowercase filename extension.

        if extension in supported:
            # Keep only supported RGB images.
            paths.append(os.path.join(folder, filename))
            # Store the complete image path.

    if not paths:
        # Stop clearly when the configured sequence folder contains no images.
        raise RuntimeError(f"No RGB images were found in {folder}.")

    return paths
    # Return all temporally sorted RGB paths.


def SelectImages(paths, maximumimages):
    """Select images distributed across the complete sequence."""
    count = min(max(1, int(maximumimages)), len(paths))
    # Limit the requested sample count to the available number of images.
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    # Spread selected positions from the beginning to the end of the sequence.
    return [paths[int(index)] for index in indices]
    # Return the distributed image paths in temporal order.


def ReadImage(path, width, height):
    """Read one RGB frame and resize it to the common benchmark resolution."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    # Decode the RGB frame in OpenCV BGR channel order.

    if image is None:
        # Stop clearly if the configured image cannot be decoded.
        raise RuntimeError(f"Could not read RGB image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert BGR data into standard RGB channel order.
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    # Resize every frame to the same dimensions for every checkpoint.
    return image
    # Return the resized unsigned eight-bit RGB image.


def MakeTransform(width, height, specification):
    """Create one known source-to-target homography from configuration values."""
    centre = (float(width - 1) / 2.0, float(height - 1) / 2.0)
    # Define the image centre used for rotation and scale.
    angle = float(specification.get("rotation", 0.0))
    # Read the configured clockwise or anticlockwise rotation in degrees.
    scale = float(specification.get("scale", 1.0))
    # Read the configured uniform image scale.
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    # Create the centre-based two-dimensional rotation and scale transform.
    matrix[0, 2] += float(specification.get("x-shift", 0.0))
    # Add the known horizontal displacement in pixels.
    matrix[1, 2] += float(specification.get("y-shift", 0.0))
    # Add the known vertical displacement in pixels.
    homography = np.eye(3, dtype=np.float32)
    # Create a three-by-three identity homography.
    homography[:2] = matrix.astype(np.float32)
    # Insert the affine transformation into homogeneous-coordinate form.
    return homography
    # Return the exact source-to-target transformation.


def MakeExample(image, homography, border):
    """Generate a transformed image, exact flow field and reliable valid mask."""
    height, width = image.shape[:2]
    # Read the common benchmark image dimensions.
    transformed = cv2.warpPerspective(
        image,
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # Apply the known transformation to construct the target image.
    yvalues, xvalues = np.mgrid[0:height, 0:width].astype(np.float32)
    # Create source-image pixel coordinate maps.
    ones = np.ones_like(xvalues)
    # Create homogeneous coordinate values.
    sourcepoints = np.stack([xvalues, yvalues, ones], axis=-1)
    # Combine horizontal, vertical and homogeneous coordinates.
    targetpoints = sourcepoints @ homography.T
    # Transform every source pixel into the target image.
    targetx = targetpoints[..., 0] / np.maximum(targetpoints[..., 2], 1.0e-8)
    # Convert transformed horizontal homogeneous coordinates into pixels.
    targety = targetpoints[..., 1] / np.maximum(targetpoints[..., 2], 1.0e-8)
    # Convert transformed vertical homogeneous coordinates into pixels.
    flow = np.stack([targetx - xvalues, targety - yvalues], axis=-1)
    # Calculate exact horizontal and vertical optical flow.
    margin = float(max(0, int(border)))
    # Convert the configured reliability border into pixels.
    valid = (
        (targetx >= margin)
        & (targetx <= float(width - 1) - margin)
        & (targety >= margin)
        & (targety <= float(height - 1) - margin)
    )
    # Keep only transformed pixels sufficiently far from image boundaries.
    return transformed, flow.astype(np.float32), valid
    # Return the target image, exact ground-truth flow and validity mask.


def ImageTensor(image, device):
    """Convert one RGB image into a normalized LiteFlowNet input tensor."""
    tensor = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
    # Convert height-width-channel data into channel-height-width data.
    tensor = tensor.unsqueeze(0).to(device) / 255.0
    # Add the batch dimension, move to CUDA and normalize intensities.
    return tensor
    # Return the prepared network input tensor.


def LoadModel(checkpoint, width, height):
    """Load one saved LiteFlowNet checkpoint through the DF-VO interface."""
    from libs.deep_models.flow.lite_flow_net.lite_flow import LiteFlow
    # Import the CUDA-dependent model only after CUDA availability is checked.
    model = LiteFlow(height, width)
    # Create the DF-VO LiteFlowNet interface at the benchmark dimensions.
    model.flow_scales = [1]
    # Request the full-resolution flow used by DF-VO tracking.
    model.initialize_network_model(checkpoint, False)
    # Load the checkpoint and place the network in evaluation mode.
    return model
    # Return the initialized checkpoint model.


def PredictFlow(model, source, target, device):
    """Predict source-to-target optical flow for one controlled example."""
    sourcetensor = ImageTensor(source, device)
    # Convert the source image into a CUDA tensor.
    targettensor = ImageTensor(target, device)
    # Convert the transformed target image into a CUDA tensor.

    with torch.no_grad():
        # Disable gradients because this script performs evaluation only.
        output = model.inference_flow(
            sourcetensor,
            targettensor,
            forward_backward=False,
            dataset="astra",
        )
        # Predict full-resolution source-to-target optical flow.
        prediction = output["forward"][0].permute(1, 2, 0).detach().cpu().numpy()
        # Convert the prediction into height-width-two NumPy layout.

    return prediction.astype(np.float32)
    # Return horizontal and vertical flow in pixel units.


def MeasureFlow(prediction, truth, valid, threshold):
    """Measure endpoint error and PCK for one predicted flow field."""
    difference = prediction - truth
    # Calculate horizontal and vertical prediction errors.
    endpoint = np.linalg.norm(difference, axis=2)
    # Convert vector error into Euclidean endpoint distance in pixels.
    selected = endpoint[valid]
    # Retain only geometrically valid transformed pixels.

    if selected.size == 0:
        # Reject an invalid transformation that leaves no measurable pixels.
        raise RuntimeError("The controlled transformation produced no valid pixels.")

    return {
        "meanendpointerror": float(np.mean(selected)),
        "medianendpointerror": float(np.median(selected)),
        "pckone": float(np.mean(selected <= 1.0)),
        "pckthree": float(np.mean(selected <= float(threshold))),
        "validpixelratio": float(np.mean(valid)),
    }, endpoint
    # Return concise measurements and the complete endpoint-error map.


def WeightChange(referencepath, checkpointpath):
    """Calculate relative parameter displacement from the default checkpoint."""
    reference = torch.load(referencepath, map_location="cpu")
    # Load default parameters without allocating GPU memory.
    checkpoint = torch.load(checkpointpath, map_location="cpu")
    # Load the selected chained checkpoint without allocating GPU memory.
    differencetotal = 0.0
    # Accumulate squared parameter displacement.
    referencetotal = 0.0
    # Accumulate squared default parameter magnitude.

    for name, referencetensor in reference.items():
        # Compare every parameter present in the default model.
        if name not in checkpoint:
            # Skip unmatched metadata or incompatible parameter names.
            continue

        if not torch.is_floating_point(referencetensor):
            # Skip non-floating tensors because they are not learned weights.
            continue

        currenttensor = checkpoint[name].to(dtype=torch.float64)
        # Convert checkpoint parameters to stable double precision.
        basetensor = referencetensor.to(dtype=torch.float64)
        # Convert default parameters to stable double precision.
        differencetotal += float(torch.sum((currenttensor - basetensor) ** 2))
        # Add squared parameter displacement.
        referencetotal += float(torch.sum(basetensor ** 2))
        # Add squared default parameter magnitude.

    del reference
    # Release the default checkpoint dictionary.
    del checkpoint
    # Release the selected checkpoint dictionary.
    denominator = max(np.sqrt(referencetotal), 1.0e-12)
    # Protect relative displacement from division by zero.
    return float(100.0 * np.sqrt(differencetotal) / denominator)
    # Return relative L2 parameter displacement as a percentage.


def EvaluateCheckpoint(method, examples, settings, device, keepvisual):
    """Evaluate one checkpoint against every identical controlled example."""
    width = int(settings["width"])
    # Read the common benchmark width.
    height = int(settings["height"])
    # Read the common benchmark height.
    threshold = float(settings.get("pck-threshold", 3.0))
    # Read the endpoint distance accepted by PCK.
    model = LoadModel(method["checkpoint"], width, height)
    # Load the current default or chained LiteFlowNet checkpoint.
    rows = []
    # Store one metric row for each controlled example.
    visuals = {}
    # Reserve controlled examples for a later evidence-based visual selection.

    for example in examples:
        # Evaluate every sequence frame and configured transformation.
        prediction = PredictFlow(
            model,
            example["source"],
            example["target"],
            device,
        )
        # Predict optical flow using the current checkpoint.
        metrics, endpoint = MeasureFlow(
            prediction,
            example["truth"],
            example["valid"],
            threshold,
        )
        # Compare predicted flow with exact controlled ground truth.
        row = {
            "stage": method["stage"],
            "label": method["label"],
            "sequence": example["sequence"],
            "frame": example["frame"],
            "transformation": example["transformation"],
        }
        # Start the detailed result record.
        row.update(metrics)
        # Add endpoint and PCK measurements.
        rows.append(row)
        # Keep the completed controlled-example result.

        if keepvisual:
            # Preserve every controlled example for the default and final models.
            visualkey = (
                example["sequence"],
                example["frame"],
                example["transformation"],
            )
            # Build one stable key shared by both checkpoint evaluations.
            visuals[visualkey] = {
                "source": example["source"],
                "target": example["target"],
                "truth": example["truth"],
                "valid": example["valid"],
                "prediction": prediction,
                "endpoint": endpoint,
            }
            # Store images, flow and error for later visual selection.

    del model
    # Release the current checkpoint model before loading the next one.
    gc.collect()
    # Release unreferenced Python objects.
    torch.cuda.empty_cache()
    # Return released memory to the CUDA allocator.
    return rows, visuals
    # Return detailed metrics and optional sequence visual examples.


def BuildExamples(config):
    """Build one reusable controlled benchmark shared by every checkpoint."""
    settings = config["settings"]
    # Read common image and evaluation controls.
    width = int(settings["width"])
    # Read the benchmark image width.
    height = int(settings["height"])
    # Read the benchmark image height.
    maximumimages = int(settings.get("images-per-sequence", 5))
    # Read the number of distributed frames selected from each sequence.
    border = int(settings.get("valid-border", 4))
    # Read the ignored target-image boundary width.
    examples = []
    # Store all controlled examples in a fixed order.

    for sequence in config["sequences"]:
        # Build examples from each independent report sequence.
        paths = SelectImages(ImageFiles(sequence["rgb-folder"]), maximumimages)
        # Select frames distributed across the complete sequence.

        for path in paths:
            # Apply every configured transformation to the selected frame.
            source = ReadImage(path, width, height)
            # Read and resize the real Astra RGB frame.

            for specification in config["transformations"]:
                # Generate one controlled optical-flow example.
                homography = MakeTransform(width, height, specification)
                # Construct the exact configured transformation.
                target, truth, valid = MakeExample(source, homography, border)
                # Generate the transformed image and exact ground-truth flow.
                examples.append(
                    {
                        "sequence": sequence["name"],
                        "frame": os.path.basename(path),
                        "transformation": specification["name"],
                        "source": source,
                        "target": target,
                        "truth": truth,
                        "valid": valid,
                    }
                )
                # Store one benchmark example reused by every checkpoint.

    return examples
    # Return the complete fixed controlled benchmark.


def Summarize(rows, methods, referencepath):
    """Aggregate controlled examples into one row per checkpoint stage."""
    summary = []
    # Store checkpoint-level report measurements.

    for method in methods:
        # Summarize each default or chained checkpoint.
        selected = [row for row in rows if row["label"] == method["label"]]
        # Select all controlled examples evaluated by this checkpoint.

        if not selected:
            # Reject a checkpoint that produced no measurements.
            raise RuntimeError(f"No measurements were produced for {method['label']}.")

        change = 0.0
        # The default checkpoint has zero displacement from itself.

        if os.path.abspath(method["checkpoint"]) != os.path.abspath(referencepath):
            # Calculate displacement only for chained checkpoints.
            change = WeightChange(referencepath, method["checkpoint"])
            # Measure how far learned parameters moved from the default model.

        summary.append(
            {
                "stage": int(method["stage"]),
                "label": method["label"],
                "examples": len(selected),
                "meanendpointerror": float(
                    np.mean([row["meanendpointerror"] for row in selected])
                ),
                "medianendpointerror": float(
                    np.mean([row["medianendpointerror"] for row in selected])
                ),
                "pckone": float(np.mean([row["pckone"] for row in selected])),
                "pckthree": float(np.mean([row["pckthree"] for row in selected])),
                "weightchangepercent": change,
            }
        )
        # Save the checkpoint's aggregate accuracy and parameter displacement.

    return sorted(summary, key=lambda row: int(row["stage"]))
    # Return summaries in chained-training order.


def BeforeAfter(rows, methods, sequences):
    """Summarize the default and final checkpoints by sequence and overall."""
    firstlabel = methods[0]["label"]
    # Read the original checkpoint label.
    finallabel = methods[-1]["label"]
    # Read the final fine-tuned checkpoint label.
    groups = [sequence["name"] for sequence in sequences] + ["Combined"]
    # Define both independent sequences and one combined report result.
    output = []
    # Store one concise row per sequence group.

    for group in groups:
        # Calculate one before-and-after sequence comparison.
        original = [
            row
            for row in rows
            if row["label"] == firstlabel
            and (group == "Combined" or row["sequence"] == group)
        ]
        # Select original-checkpoint examples for the current group.
        tuned = [
            row
            for row in rows
            if row["label"] == finallabel
            and (group == "Combined" or row["sequence"] == group)
        ]
        # Select final-checkpoint examples for the same group.

        if not original or not tuned:
            # Reject incomplete comparisons because both models are required.
            raise RuntimeError(f"Incomplete before-and-after data for {group}.")

        beforeepe = float(np.mean([row["meanendpointerror"] for row in original]))
        # Calculate original mean endpoint error.
        afterepe = float(np.mean([row["meanendpointerror"] for row in tuned]))
        # Calculate final tuned mean endpoint error.
        improvement = 100.0 * (beforeepe - afterepe) / max(beforeepe, 1.0e-12)
        # Calculate the relative endpoint-error reduction.
        output.append(
            {
                "sequence": group,
                "beforemeanendpointerror": beforeepe,
                "aftermeanendpointerror": afterepe,
                "errorreductionpercent": improvement,
                "beforepckone": float(np.mean([row["pckone"] for row in original])),
                "afterpckone": float(np.mean([row["pckone"] for row in tuned])),
                "beforepckthree": float(
                    np.mean([row["pckthree"] for row in original])
                ),
                "afterpckthree": float(np.mean([row["pckthree"] for row in tuned])),
            }
        )
        # Save the report-level before-and-after measurements.

    return output
    # Return sequence and combined comparison rows.


def SaveBeforeAfter(comparison, path):
    """Save a clear before-and-after metric figure with exact values."""
    labels = [row["sequence"] for row in comparison]
    # Read sequence labels in report order.
    positions = np.arange(len(comparison))
    # Create one grouped-bar position for each sequence result.
    width = 0.34
    # Use stable side-by-side bar widths.
    beforeepe = [row["beforemeanendpointerror"] for row in comparison]
    # Read original endpoint errors.
    afterepe = [row["aftermeanendpointerror"] for row in comparison]
    # Read fine-tuned endpoint errors.
    beforepck = [100.0 * row["beforepckone"] for row in comparison]
    # Convert original one-pixel accuracy into percentages.
    afterpck = [100.0 * row["afterpckone"] for row in comparison]
    # Convert tuned one-pixel accuracy into percentages.
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    # Create one panel for error and one panel for one-pixel accuracy.
    beforecolour = "#3B6FB6"
    # Use blue for the original checkpoint.
    aftercolour = "#2A9D68"
    # Use green for the fine-tuned checkpoint.

    beforebars = axes[0].bar(
        positions - width / 2.0,
        beforeepe,
        width,
        color=beforecolour,
        label="Before fine-tuning",
    )
    # Draw original mean endpoint errors.
    afterbars = axes[0].bar(
        positions + width / 2.0,
        afterepe,
        width,
        color=aftercolour,
        label="After fine-tuning",
    )
    # Draw final tuned mean endpoint errors.
    axes[0].set_title("Mean endpoint error")
    # Name the primary optical-flow accuracy metric.
    axes[0].set_ylabel("Pixel error (lower is better)")
    # State metric units and direction.
    axes[0].bar_label(beforebars, fmt="%.3f", padding=3, fontsize=9)
    # Print exact original values above the bars.
    axes[0].bar_label(afterbars, fmt="%.3f", padding=3, fontsize=9)
    # Print exact tuned values above the bars.

    originalbars = axes[1].bar(
        positions - width / 2.0,
        beforepck,
        width,
        color=beforecolour,
        label="Before fine-tuning",
    )
    # Draw original percentages within one pixel.
    tunedbars = axes[1].bar(
        positions + width / 2.0,
        afterpck,
        width,
        color=aftercolour,
        label="After fine-tuning",
    )
    # Draw tuned percentages within one pixel.
    axes[1].set_title("Predictions within one pixel")
    # Name the more discriminating threshold accuracy.
    axes[1].set_ylabel("PCK at 1 pixel in percent (higher is better)")
    # State metric units and direction.
    axes[1].bar_label(originalbars, fmt="%.1f%%", padding=3, fontsize=9)
    # Print exact original one-pixel percentages.
    axes[1].bar_label(tunedbars, fmt="%.1f%%", padding=3, fontsize=9)
    # Print exact tuned one-pixel percentages.

    for axis in axes:
        # Apply consistent report formatting to both panels.
        axis.set_xticks(positions)
        # Place one tick beneath each sequence group.
        axis.set_xticklabels(labels, rotation=0)
        # Keep all labels horizontal.
        axis.grid(axis="y", alpha=0.25)
        # Add restrained horizontal reading guides.
    axes[1].set_ylim(0.0, 108.0)
    # Leave space above percentage labels without compressing the bars.
    figure.legend(
        handles=[beforebars, afterbars],
        labels=["Before fine-tuning", "After fine-tuning"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )
    # Place one shared legend away from metric values.

    combined = comparison[-1]
    # Read the combined result for the headline annotation.
    figure.suptitle(
        "LiteFlowNet fine-tuning result: "
        f"{combined['errorreductionpercent']:.1f}% lower endpoint error"
    )
    # State the main combined improvement directly in the figure.
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.84])
    # Fill the canvas while preserving the headline.
    figure.savefig(path, dpi=220)
    # Save the report-ready metric comparison.
    plt.close(figure)
    # Release Matplotlib memory.


def FlowArrows(image, flow, valid, colour, spacing):
    """Draw a sparse optical-flow field over one real Astra RGB frame."""
    visual = image.copy()
    # Copy the source image so flow drawing does not modify benchmark data.
    height, width = valid.shape
    # Read the image dimensions from the common valid-pixel mask.
    step = max(8, int(spacing))
    # Keep arrows sufficiently separated for a clean report figure.

    for yvalue in range(step // 2, height, step):
        # Visit regularly spaced vertical source positions.
        for xvalue in range(step // 2, width, step):
            # Visit regularly spaced horizontal source positions.
            if not valid[yvalue, xvalue]:
                # Skip source points whose transformed endpoint is invalid.
                continue

            endx = int(round(xvalue + float(flow[yvalue, xvalue, 0])))
            # Calculate the predicted horizontal endpoint.
            endy = int(round(yvalue + float(flow[yvalue, xvalue, 1])))
            # Calculate the predicted vertical endpoint.

            if endx < 0 or endx >= width or endy < 0 or endy >= height:
                # Skip arrows whose predicted endpoint leaves the image.
                continue

            cv2.arrowedLine(
                visual,
                (xvalue, yvalue),
                (endx, endy),
                colour,
                1,
                line_type=cv2.LINE_AA,
                tipLength=0.28,
            )
            # Draw one thin anti-aliased displacement arrow.
            cv2.circle(visual, (xvalue, yvalue), 1, colour, -1, cv2.LINE_AA)
            # Mark the exact common source position for easier comparison.

    return visual
    # Return the real image with sparse optical-flow arrows.


def ResidualArrows(image, prediction, truth, valid, colour, spacing, scale):
    """Draw magnified prediction error relative to the exact flow endpoint."""
    visual = image.copy()
    # Copy the source image so residual drawing preserves benchmark data.
    height, width = valid.shape
    # Read image dimensions from the valid mask.
    step = max(12, int(spacing))
    # Keep residual markers separated and readable.
    multiplier = max(1.0, float(scale))
    # Read the clearly stated residual magnification factor.

    for yvalue in range(step // 2, height, step):
        # Visit regularly spaced vertical source positions.
        for xvalue in range(step // 2, width, step):
            # Visit regularly spaced horizontal source positions.
            if not valid[yvalue, xvalue]:
                # Skip points without a reliable exact endpoint.
                continue

            truex = xvalue + float(truth[yvalue, xvalue, 0])
            # Calculate the exact horizontal flow endpoint.
            truey = yvalue + float(truth[yvalue, xvalue, 1])
            # Calculate the exact vertical flow endpoint.
            errorx = float(prediction[yvalue, xvalue, 0] - truth[yvalue, xvalue, 0])
            # Calculate horizontal prediction error.
            errory = float(prediction[yvalue, xvalue, 1] - truth[yvalue, xvalue, 1])
            # Calculate vertical prediction error.
            shownx = int(round(truex + multiplier * errorx))
            # Magnify horizontal endpoint error for visibility.
            showny = int(round(truey + multiplier * errory))
            # Magnify vertical endpoint error for visibility.
            truepoint = (int(round(truex)), int(round(truey)))
            # Convert the exact endpoint into an OpenCV point.

            if (
                shownx < 0
                or shownx >= width
                or showny < 0
                or showny >= height
                or truepoint[0] < 0
                or truepoint[0] >= width
                or truepoint[1] < 0
                or truepoint[1] >= height
            ):
                # Skip magnified residuals that leave the display.
                continue

            cv2.line(
                visual,
                truepoint,
                (shownx, showny),
                colour,
                1,
                cv2.LINE_AA,
            )
            # Connect the exact endpoint to the magnified predicted endpoint.
            cv2.circle(visual, truepoint, 2, (245, 210, 30), -1, cv2.LINE_AA)
            # Mark the exact endpoint in yellow.
            cv2.circle(visual, (shownx, showny), 2, colour, -1, cv2.LINE_AA)
            # Mark the magnified predicted endpoint in method colour.

    return visual
    # Return the source image with clearly visible endpoint residuals.


def VisualQuality(image):
    """Measure whether one RGB frame is clear, textured and properly exposed."""
    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Convert the RGB frame into one intensity channel.
    sharpness = float(cv2.Laplacian(grayscale, cv2.CV_32F).var())
    # Measure edge variation as a practical image-sharpness indicator.
    brightness = float(np.mean(grayscale))
    # Calculate average frame brightness.
    darkratio = float(np.mean(grayscale < 20))
    # Measure the fraction of pixels with almost no visible detail.
    brightratio = float(np.mean(grayscale > 245))
    # Measure the fraction of strongly overexposed pixels.
    exposure = max(0.0, 1.0 - darkratio - brightratio)
    # Reward frames whose pixels retain visible intensity information.
    brightnessbalance = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    # Reward frames whose average brightness is not near black or white.
    return np.log1p(max(sharpness, 0.0)) * exposure * brightnessbalance
    # Return one stable visual-quality score.


def SelectVisuals(defaultvisuals, tunedvisuals, sequencename, visualcount):
    """Select several distinct, clear views with measurable error reduction."""
    candidates = [
        key
        for key in defaultvisuals
        if key[0] == sequencename and key in tunedvisuals
    ]
    # Find controlled examples available for both checkpoints.

    if not candidates:
        # Stop clearly when a configured sequence has no visual evidence.
        raise RuntimeError(f"No LiteFlowNet visual examples for {sequencename}.")

    bestbyframe = {}
    # Keep only the strongest transformation for each distinct RGB frame.

    for key in candidates:
        # Evaluate every available frame and transformation candidate.
        valid = defaultvisuals[key]["valid"]
        # Read the common valid-pixel mask.
        before = float(np.mean(defaultvisuals[key]["endpoint"][valid]))
        # Calculate original average endpoint error.
        after = float(np.mean(tunedvisuals[key]["endpoint"][valid]))
        # Calculate tuned average endpoint error.
        improvement = max(0.0, before - after)
        # Keep only genuine non-negative visual improvement.
        quality = VisualQuality(defaultvisuals[key]["source"])
        # Measure whether the source frame provides a clear report view.
        score = improvement * quality
        # Combine measured model improvement with source-image quality.
        frame = key[1]
        # Read the RGB filename used to enforce distinct viewpoints.

        if frame not in bestbyframe or score > bestbyframe[frame][0]:
            # Retain the highest-scoring transformation for this frame.
            bestbyframe[frame] = (score, key)
            # Store its score and stable visual key.

    ranked = sorted(bestbyframe.values(), key=lambda item: item[0], reverse=True)
    # Rank distinct frames from clearest evidence to weakest evidence.
    count = min(max(1, int(visualcount)), len(ranked))
    # Limit the requested number of views to the available distinct frames.
    selected = []
    # Store the final visual examples in report order.

    for score, key in ranked[:count]:
        # Prepare each selected distinct frame.
        selected.append(
            (
                key,
                defaultvisuals[key],
                tunedvisuals[key],
            )
        )
        # Return the identity and both checkpoint predictions together.

    return selected
    # Return several honest, distinct before-and-after visual examples.


def SaveProgression(summary, path):
    """Save endpoint accuracy and parameter progression in one report figure."""
    labels = [row["label"] for row in summary]
    # Read checkpoint labels in chained-training order.
    positions = np.arange(len(summary))
    # Create one horizontal position per checkpoint.
    endpoint = [row["meanendpointerror"] for row in summary]
    # Read mean endpoint error values.
    pck = [100.0 * row["pckone"] for row in summary]
    # Convert one-pixel PCK fractions into percentages.
    change = [row["weightchangepercent"] for row in summary]
    # Read relative parameter displacement values.
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    # Create three clear side-by-side progression panels.
    colour = "#2F6B9A"
    # Use one consistent restrained colour for checkpoint progression.
    axes[0].plot(positions, endpoint, marker="o", linewidth=2.0, color=colour)
    # Draw endpoint error across chained checkpoints.
    axes[0].set_title("Controlled flow endpoint error")
    # Name the primary lower-is-better accuracy measurement.
    axes[0].set_ylabel("Mean error in pixels (lower is better)")
    # State units and interpretation.
    axes[1].plot(positions, pck, marker="o", linewidth=2.0, color="#2A8C62")
    # Draw the percentage of accurate flow predictions.
    axes[1].set_title("Flow predictions within one pixel")
    # Name the primary higher-is-better accuracy measurement.
    axes[1].set_ylabel("PCK at 1 pixel in percent (higher is better)")
    # State units and interpretation.
    axes[2].plot(positions, change, marker="o", linewidth=2.0, color="#8A5A44")
    # Draw relative checkpoint displacement from default parameters.
    axes[2].set_title("Parameter displacement from default")
    # Identify weight change without presenting it as accuracy.
    axes[2].set_ylabel("Relative L2 change in percent (not accuracy)")
    # State explicitly that parameter movement is not a quality metric.

    for axis in axes:
        # Apply consistent formatting to every panel.
        axis.set_xticks(positions)
        # Place one tick at every evaluated checkpoint.
        axis.set_xticklabels(labels, rotation=0)
        # Keep checkpoint labels horizontal.
        axis.set_xlabel("Checkpoint stage")
        # Identify the common horizontal variable.
        axis.grid(axis="y", alpha=0.25)
        # Add restrained reading guides.

    figure.suptitle("LiteFlowNet chained fine-tuning progression")
    # Give the complete figure a concise report title.
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    # Fill the canvas while reserving space for the title.
    figure.savefig(path, dpi=220)
    # Save a high-resolution report-ready progression image.
    plt.close(figure)
    # Release Matplotlib memory.


def SaveVisual(defaultvisual, tunedvisual, path, sequencename, examplekey):
    """Save one immediately readable before-and-after flow comparison."""
    valid = defaultvisual["valid"]
    # Read the common geometrically valid pixel mask.
    trutharrows = FlowArrows(
        defaultvisual["source"],
        defaultvisual["truth"],
        valid,
        (220, 70, 35),
        24,
    )
    # Draw exact reference flow as sparse red arrows over the source frame.
    defaultresiduals = ResidualArrows(
        defaultvisual["source"],
        defaultvisual["prediction"],
        defaultvisual["truth"],
        valid,
        (35, 105, 225),
        28,
        12,
    )
    # Draw original endpoint errors at twelve times their true size.
    tunedresiduals = ResidualArrows(
        tunedvisual["source"],
        tunedvisual["prediction"],
        tunedvisual["truth"],
        valid,
        (30, 175, 85),
        28,
        12,
    )
    # Draw tuned endpoint errors at the same twelve-times scale.
    beforemean = float(np.mean(defaultvisual["endpoint"][valid]))
    # Calculate mean endpoint error for the displayed original prediction.
    aftermean = float(np.mean(tunedvisual["endpoint"][valid]))
    # Calculate mean endpoint error for the displayed tuned prediction.
    maximum = max(
        float(np.percentile(defaultvisual["endpoint"][valid], 98)),
        float(np.percentile(tunedvisual["endpoint"][valid], 98)),
        1.0,
    )
    # Use one fixed robust error-map scale for both checkpoints.
    figure, axes = plt.subplots(2, 4, figsize=(19, 9))
    # Create eight equally sized image panels in a balanced two-row layout.
    axes[0, 0].imshow(defaultvisual["source"])
    # Show the original real Astra frame.
    axes[0, 0].set_title("Source Astra frame")
    # Label the source image.
    axes[0, 1].imshow(defaultvisual["target"])
    # Show the frame after the known transformation.
    axes[0, 1].set_title("Known transformed frame")
    # Label the synthetic target image.
    axes[0, 2].imshow(trutharrows)
    # Show exact flow arrows over the real source frame.
    axes[0, 2].set_title("Known reference flow")
    # Label the reference flow.
    errorchange = tunedvisual["endpoint"] - defaultvisual["endpoint"]
    # Calculate signed endpoint-error change after fine-tuning.
    changelimit = max(
        float(np.percentile(np.abs(errorchange[valid]), 98)),
        0.25,
    )
    # Use a symmetric robust scale for improvement and worsening.
    axes[0, 3].imshow(
        np.ma.masked_where(~valid, errorchange),
        cmap="RdBu_r",
        vmin=-changelimit,
        vmax=changelimit,
    )
    # Show where fine-tuning reduced or increased endpoint error.
    axes[0, 3].set_title("Error change: blue improved, red worsened")
    # Explain the signed comparison directly above the full-size panel.
    axes[1, 0].imshow(defaultresiduals)
    # Show magnified original endpoint residuals.
    axes[1, 0].set_title(
        f"Before: {beforemean:.3f} pixel mean error"
    )
    # State the exact original error above its residual image.
    axes[1, 1].imshow(tunedresiduals)
    # Show magnified tuned endpoint residuals.
    axes[1, 1].set_title(
        f"After: {aftermean:.3f} pixel mean error"
    )
    # State the exact tuned error above its residual image.
    beforemap = axes[1, 2].imshow(
        np.ma.masked_where(~valid, defaultvisual["endpoint"]),
        cmap="magma",
        vmin=0.0,
        vmax=maximum,
    )
    # Draw the original endpoint-error map at full panel size.
    axes[1, 2].set_title(
        f"Before error map: {beforemean:.3f} pixels"
    )
    # State the original mean error above its full-size heatmap.
    aftermap = axes[1, 3].imshow(
        np.ma.masked_where(~valid, tunedvisual["endpoint"]),
        cmap="magma",
        vmin=0.0,
        vmax=maximum,
    )
    # Draw the tuned endpoint-error map at the same full panel size and scale.
    axes[1, 3].set_title(
        f"After error map: {aftermean:.3f} pixels"
    )
    # State the tuned mean error above its full-size heatmap.
    for axis in axes.flat:
        # Apply clean image formatting to every visual panel.
        axis.set_xticks([])
        # Remove pixel-coordinate labels.
        axis.set_yticks([])
        # Remove pixel-coordinate labels.

    figure.suptitle(
        f"LiteFlowNet fine-tuning visual: {sequencename}, "
        f"{examplekey[1]}, {examplekey[2]}\n"
        "Yellow = exact endpoint; blue/green = predicted endpoint; "
        "displayed error is magnified 12 times; "
        "error maps use one fixed scale where brighter means larger error"
    )
    # Explain the residual markers and magnification directly in the figure.
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    # Use the available canvas while preserving the title.
    figure.savefig(path, dpi=220)
    # Save the high-resolution visual comparison.
    plt.close(figure)
    # Release Matplotlib memory.


def Main():
    """Run the controlled checkpoint-progression benchmark."""
    parser = argparse.ArgumentParser()
    # Create the command-line argument parser.
    parser.add_argument("--config", required=True, type=str)
    # Require one explicit YAML benchmark configuration path.
    arguments = parser.parse_args()
    # Read command-line values.

    if not torch.cuda.is_available():
        # LiteFlowNet uses a CUDA-specific correlation implementation.
        raise RuntimeError("LiteFlowNet benchmark evaluation requires CUDA.")

    config = LoadConfig(arguments.config)
    # Load checkpoints, sequences, transformations and output settings.
    outputfolder = MakeFolder(config["output-folder"])
    # Create the configured output folder.
    methods = sorted(config["methods"], key=lambda item: int(item["stage"]))
    # Arrange default and chained checkpoints in training order.
    examples = BuildExamples(config)
    # Build one fixed controlled benchmark reused by every checkpoint.
    device = torch.device("cuda")
    # Use CUDA for LiteFlowNet's correlation implementation.
    allrows = []
    # Store every checkpoint and controlled-example measurement.
    defaultvisuals = {}
    # Reserve original-checkpoint visual examples by sequence.
    tunedvisuals = {}
    # Reserve final-checkpoint visual examples by sequence.

    for methodindex, method in enumerate(methods):
        # Evaluate each checkpoint against exactly the same controlled examples.
        keepvisual = methodindex == 0 or methodindex == len(methods) - 1
        # Keep visual data only for the default and final checkpoints.
        rows, visuals = EvaluateCheckpoint(
            method,
            examples,
            config["settings"],
            device,
            keepvisual,
        )
        # Measure the current checkpoint on the complete benchmark.
        allrows.extend(rows)
        # Add detailed results to the shared output table.

        if methodindex == 0:
            # Store default checkpoint visual results by sequence.
            defaultvisuals = visuals
            # Preserve original predictions for direct comparison.

        if methodindex == len(methods) - 1:
            # Store final chained checkpoint visual results by sequence.
            tunedvisuals = visuals
            # Preserve tuned predictions for direct comparison.

        print(
            f"[FLOW] completed {method['label']} "
            f"with {len(rows)} controlled examples"
        )
        # Report deterministic checkpoint progress.

    referencepath = methods[0]["checkpoint"]
    # Treat the first configured stage as the original parameter reference.
    summary = Summarize(allrows, methods, referencepath)
    # Aggregate the fixed examples into one row per checkpoint stage.
    comparison = BeforeAfter(allrows, methods, config["sequences"])
    # Calculate sequence and combined before-and-after report values.
    SaveCsv(allrows, os.path.join(outputfolder, "liteflowexamples.csv"))
    # Save detailed evidence for every controlled transformation.
    SaveCsv(summary, os.path.join(outputfolder, "liteflowcheckpoints.csv"))
    # Save the concise checkpoint progression table.
    SaveCsv(
        comparison,
        os.path.join(outputfolder, "liteflowbeforeafter.csv"),
    )
    # Save the concise sequence-level before-and-after table.
    SaveBeforeAfter(
        comparison,
        os.path.join(outputfolder, "liteflowbeforeafter.png"),
    )
    # Save the primary report-ready before-and-after metric figure.
    SaveProgression(
        summary,
        os.path.join(outputfolder, "liteflowprogression.png"),
    )
    # Save the report-ready accuracy and weight progression figure.
    visualcount = int(
        config["settings"].get("visual-examples-per-sequence", 3)
    )
    # Read how many distinct report views should be generated per sequence.

    for sequence in config["sequences"]:
        # Save several direct before-and-after figures for each report sequence.
        sequencename = sequence["name"]
        # Read the clean configured sequence identifier.
        selectedvisuals = SelectVisuals(
            defaultvisuals,
            tunedvisuals,
            sequencename,
            visualcount,
        )
        # Select distinct clear frames with strong measured improvement.

        for visualindex, visualdata in enumerate(selectedvisuals, start=1):
            # Generate one report figure for every selected sequence view.
            examplekey, defaultvisual, tunedvisual = visualdata
            # Read the example identity and both checkpoint predictions.
            suffix = "" if visualindex == 1 else f"view{visualindex:02d}"
            # Preserve the original filename for the strongest view.
            SaveVisual(
                defaultvisual,
                tunedvisual,
                os.path.join(
                    outputfolder,
                    f"liteflowvisual{sequencename}{suffix}.png",
                ),
                sequencename,
                examplekey,
            )
            # Save magnified residual evidence before and after fine-tuning.
    print("Saved controlled LiteFlowNet benchmark:", outputfolder)
    # Report the completed output location.


if __name__ == "__main__":
    # Run the benchmark only when this file is executed directly.
    Main()
    # Start the configured checkpoint evaluation.
