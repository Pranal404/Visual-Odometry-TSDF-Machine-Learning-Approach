"""
This script evaluates depth and TSDF results for all final reconstruction methods.

The same implementation evaluates Plane Sweep, COLMAP PatchMatch, Astra
fine-tuned Monodepth2, and original Astra sensor depth on sequence 05 and
sequence 06. Astra is treated as a practical sensor reference rather than
absolute ground truth.

Local depth evaluation reports only:
1. Valid depth coverage inside the common configured metric range.
2. Mean absolute depth error against the Astra sensor reference.
3. Frame-to-frame temporal consistency after geometric reprojection.

Global TSDF evaluation reports only:
1. Symmetric mean surface distance to the Astra TSDF reference.
2. Astra-reference surface completeness inside a configured distance.
3. Largest connected triangle-component ratio.

The script writes concise CSV and JSON summaries, local and global comparison
figures, and one same-scale depth and absolute-error visualization per sequence.
It reads existing outputs and never modifies depth maps, poses, or meshes.
"""

import argparse  # argparse reads the required configuration path.
import csv  # csv writes concise table-ready metric files.
import json  # json writes complete structured metric summaries.
import os  # os handles file paths and existence checks.
import re  # re extracts common frame numbers from RGB and depth filenames.

import cv2  # cv2 reads PNG depth while preserving uint16 values.
import matplotlib  # matplotlib generates report-ready comparison figures.
matplotlib.use("Agg")  # Agg saves figures without opening a graphical window.
import matplotlib.pyplot as plt  # pyplot draws depth images and metric plots.
import numpy as np  # numpy performs depth, pose, and geometric calculations.
import open3d as o3d  # open3d loads meshes and measures surface distances.
import yaml  # yaml reads the multi-sequence metric configuration.


def LoadConfig(path):
    # LoadConfig safely reads the YAML metric configuration.
    with open(path, "r") as configfile:
        # Open the configuration in read-only text mode.
        return yaml.safe_load(configfile)
        # Convert YAML into Python dictionaries and lists.


def MakeFolder(path):
    # MakeFolder creates an output folder and missing parent folders.
    os.makedirs(path, exist_ok=True)
    # exist_ok allows the evaluator to update an existing metric folder.

    return path
    # Return the path for convenient use by the caller.


def SaveJson(data, path):
    # SaveJson writes a readable structured metric result.
    MakeFolder(os.path.dirname(path))
    # Ensure the output parent folder exists.

    with open(path, "w") as jsonfile:
        # Open the destination in replacement mode.
        json.dump(data, jsonfile, indent=2)
        # Write formatted JSON using two-space indentation.


def SaveCsv(rows, path):
    # SaveCsv writes a list of metric dictionaries as a table.
    MakeFolder(os.path.dirname(path))
    # Ensure the table output folder exists.

    if not rows:
        # Handle an empty result without raising an exception.
        with open(path, "w") as csvfile:
            # Create an empty output file.
            csvfile.write("")
            # Leave the file empty to show that no rows were produced.

        return
        # Stop because there are no column names or values.

    with open(path, "w", newline="") as csvfile:
        # Open the CSV destination in replacement mode.
        writer = csv.DictWriter(csvfile, fieldnames=list(rows[0].keys()))
        # Use the first row keys as stable table columns.

        writer.writeheader()
        # Write the column-name row.

        writer.writerows(rows)
        # Write every metric result row.


def FrameKey(path):
    # FrameKey extracts a common trailing frame number from a filename.
    stem = os.path.splitext(os.path.basename(path))[0]
    # Remove the directory and extension from the filename.

    match = re.search(r"(\d+)$", stem)
    # Find one or more digits at the end of the filename.

    return match.group(1) if match else stem
    # Return the numeric identifier or the complete stem when no digits exist.


def BuildDepthMap(folder):
    # BuildDepthMap indexes supported depth files by common frame number.
    depthmap = {}
    # depthmap stores one selected file path for each frame.

    if not os.path.isdir(folder):
        # Return an empty mapping when the configured folder is absent.
        return depthmap

    for filename in sorted(os.listdir(folder)):
        # Inspect every file in deterministic order.
        extension = os.path.splitext(filename)[1].lower()
        # Read the lowercase file extension.

        if extension not in {".npy", ".png", ".tif", ".tiff"}:
            # Ignore files that are not supported depth representations.
            continue

        path = os.path.join(folder, filename)
        # Build the complete candidate depth path.

        key = FrameKey(path)
        # Extract the common frame identifier.

        if key not in depthmap or extension == ".npy":
            # Prefer float32 NumPy depth when both NumPy and PNG exist.
            depthmap[key] = path
            # Store this depth path for the frame.

    return depthmap
    # Return the complete frame-to-depth lookup.


def ReadDepth(path):
    # ReadDepth loads NumPy metre depth or uint16 millimetre depth.
    extension = os.path.splitext(path)[1].lower()
    # Read the lowercase depth-file extension.

    if extension == ".npy":
        # NumPy estimator outputs are already stored in metres.
        depth = np.load(path).astype(np.float32)
        # Load and standardize the prediction data type.
    else:
        # PNG and TIFF depth require OpenCV unchanged loading.
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        # Preserve uint16 millimetre values.

        if depth is None:
            # Stop clearly when an expected reference depth cannot be read.
            raise RuntimeError(f"Could not read depth file: {path}")

        if depth.dtype == np.uint16:
            # Astra sensor PNG depth uses millimetres.
            depth = depth.astype(np.float32) / 1000.0
            # Convert sensor depth into metres.
        else:
            # Treat any floating image representation as metric depth.
            depth = depth.astype(np.float32)
            # Standardize the data type.

    if depth.ndim == 3:
        # Handle an accidental one-channel third dimension.
        depth = depth[:, :, 0]
        # Keep the first depth channel.

    return depth
    # Return a two-dimensional float32 metric depth map.


def ResizeDepth(depth, width, height):
    # ResizeDepth matches depth to pose dimensions without smoothing values.
    if depth.shape == (height, width):
        # Return unchanged data when dimensions already match.
        return depth

    return cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    # Use nearest-neighbour interpolation to avoid inventing depth values.


def ReadPoseDump(path):
    # ReadPoseDump loads image names, camera poses, intrinsics, and dimensions.
    posedump = np.load(path, allow_pickle=True)
    # Load the compressed DF-VO pose archive.

    names = [str(name) for name in posedump["image_names"]]
    # Convert stored image names into normal Python strings.

    poses = posedump["Twc"].astype(np.float64)
    # Read camera-to-world poses using stable double precision.

    intrinsics = posedump["K"].astype(np.float64)
    # Read the 3 by 3 camera intrinsic matrix.

    width = int(posedump["W"])
    # Read the pose image width.

    height = int(posedump["H"])
    # Read the pose image height.

    return names, poses, intrinsics, width, height
    # Return all fields needed by local geometric evaluation.


def ValidMask(depth, minimum, maximum):
    # ValidMask selects finite positive depth inside the common range.
    return np.isfinite(depth) & (depth >= minimum) & (depth <= maximum)
    # Return one boolean value for every depth pixel.


def DepthAt(methodmap, name, width, height):
    # DepthAt loads one method depth using the pose image frame identifier.
    key = FrameKey(name)
    # Convert the pose image name into the common frame key.

    path = methodmap.get(key)
    # Look up the estimator or sensor depth path.

    if path is None:
        # Return no depth when this method did not produce the frame.
        return None

    depth = ReadDepth(path)
    # Load metric depth from the selected file.

    return ResizeDepth(depth, width, height)
    # Return depth at the common pose resolution.


def ReprojectDepth(sourcedepth, sourcepose, targetpose, intrinsics, minimum, maximum):
    # ReprojectDepth z-buffers source depth into the target camera image.
    height, width = sourcedepth.shape
    # Read the source depth image dimensions.

    valid = ValidMask(sourcedepth, minimum, maximum)
    # Select source pixels suitable for geometric reprojection.

    yvalues, xvalues = np.nonzero(valid)
    # Extract valid source pixel coordinates.

    if xvalues.size == 0:
        # Return an empty projection when source depth has no valid pixels.
        return np.zeros((height, width), dtype=np.float32)

    depthvalues = sourcedepth[yvalues, xvalues].astype(np.float64)
    # Extract the corresponding metric depth values.

    fx = float(intrinsics[0, 0])
    # Read horizontal focal length.

    fy = float(intrinsics[1, 1])
    # Read vertical focal length.

    cx = float(intrinsics[0, 2])
    # Read horizontal principal point.

    cy = float(intrinsics[1, 2])
    # Read vertical principal point.

    sourcepoints = np.stack([
        (xvalues.astype(np.float64) - cx) * depthvalues / fx,
        (yvalues.astype(np.float64) - cy) * depthvalues / fy,
        depthvalues,
    ], axis=1)
    # Back-project source pixels into source-camera 3D coordinates.

    sourcerotation = sourcepose[:3, :3]
    # Read source camera-to-world rotation.

    sourcetranslation = sourcepose[:3, 3]
    # Read source camera position in world coordinates.

    worldpoints = sourcepoints @ sourcerotation.T + sourcetranslation
    # Transform source-camera points into world coordinates.

    targetrotation = targetpose[:3, :3]
    # Read target camera-to-world rotation.

    targettranslation = targetpose[:3, 3]
    # Read target camera position in world coordinates.

    targetpoints = (worldpoints - targettranslation) @ targetrotation
    # Transform world points into target-camera coordinates.

    targetz = targetpoints[:, 2]
    # Extract target-camera forward depth.

    infront = targetz > 1e-6
    # Keep only points lying in front of the target camera.

    targetpoints = targetpoints[infront]
    # Remove target points behind the camera.

    targetz = targetz[infront]
    # Keep matching positive target depth values.

    targetx = np.rint(fx * targetpoints[:, 0] / targetz + cx).astype(np.int64)
    # Project target-camera X coordinates into image columns.

    targety = np.rint(fy * targetpoints[:, 1] / targetz + cy).astype(np.int64)
    # Project target-camera Y coordinates into image rows.

    inside = (
        (targetx >= 0)
        & (targetx < width)
        & (targety >= 0)
        & (targety < height)
        & (targetz >= minimum)
        & (targetz <= maximum)
    )
    # Keep projections inside the image and common metric range.

    targetx = targetx[inside]
    # Keep valid projected columns.

    targety = targety[inside]
    # Keep valid projected rows.

    targetz = targetz[inside]
    # Keep valid projected depths.

    flatindex = targety * width + targetx
    # Convert two-dimensional pixels into flat target indices.

    zbuffer = np.full(height * width, np.inf, dtype=np.float64)
    # Initialize every target pixel with infinite depth.

    np.minimum.at(zbuffer, flatindex, targetz)
    # Keep only the nearest reprojected source surface at each target pixel.

    projected = zbuffer.reshape(height, width)
    # Restore the target image shape.

    projected[~np.isfinite(projected)] = 0.0
    # Convert unfilled target pixels into invalid zero depth.

    return projected.astype(np.float32)
    # Return the source depth geometrically predicted in the target frame.


def ComputeLocal(sequence, method, astra, names, poses, intrinsics, width, height, settings):
    # ComputeLocal calculates the three agreed local depth measurements.
    minimum = float(settings["minimum-depth"])
    # Read the common minimum metric depth.

    maximum = float(settings["maximum-depth"])
    # Read the common maximum metric depth.

    pixelcount = int(width * height * len(names))
    # Count all possible sequence depth pixels including missing frames.

    validcount = 0
    # Count method pixels inside the common range.

    availableframes = 0
    # Count pose frames with a corresponding method depth map.

    absoluteerrorsum = 0.0
    # Accumulate absolute method-to-Astra depth error.

    comparedpixels = 0
    # Count pixels valid in both method and Astra depth.

    comparedframes = 0
    # Count frames contributing at least one reference comparison.

    for name in names:
        # Evaluate every frame in exact pose order.
        methoddepth = DepthAt(method["depthmap"], name, width, height)
        # Load the method depth for this pose frame.

        if methoddepth is None:
            # Missing depth contributes zero coverage and no error pixels.
            continue

        availableframes += 1
        # Record that this method produced a depth map.

        methodvalid = ValidMask(methoddepth, minimum, maximum)
        # Select valid method pixels.

        validcount += int(np.count_nonzero(methodvalid))
        # Add valid method pixels to sequence coverage.

        astradepth = DepthAt(astra["depthmap"], name, width, height)
        # Load the matching Astra sensor depth.

        if astradepth is None:
            # Skip error calculation when sensor depth is unavailable.
            continue

        astravalid = ValidMask(astradepth, minimum, maximum)
        # Select valid Astra sensor pixels.

        commonvalid = methodvalid & astravalid
        # Keep pixels valid in both method and sensor reference.

        commoncount = int(np.count_nonzero(commonvalid))
        # Count mutually valid comparison pixels.

        if commoncount == 0:
            # Skip frames without any comparable pixel.
            continue

        absoluteerrorsum += float(np.abs(methoddepth[commonvalid] - astradepth[commonvalid]).sum())
        # Add absolute metric disagreement with Astra depth.

        comparedpixels += commoncount
        # Add mutually valid pixels.

        comparedframes += 1
        # Record one frame contributing to reference error.

    temporalerrorsum = 0.0
    # Accumulate adjacent-frame reprojection disagreement.

    temporalpixels = 0
    # Count valid pixels contributing to temporal consistency.

    temporalpairs = 0
    # Count adjacent frame pairs contributing temporal measurements.

    pairstep = max(1, int(settings.get("temporal-pair-step", 1)))
    # Read optional pair sampling used to reduce runtime.

    for sourceindex in range(0, len(names) - 1, pairstep):
        # Evaluate selected source frames against their immediate next frame.
        targetindex = sourceindex + 1
        # Use the adjacent target frame.

        sourcedepth = DepthAt(method["depthmap"], names[sourceindex], width, height)
        # Load source-frame method depth.

        targetdepth = DepthAt(method["depthmap"], names[targetindex], width, height)
        # Load adjacent target-frame method depth.

        if sourcedepth is None or targetdepth is None:
            # Skip pairs missing either depth map.
            continue

        projected = ReprojectDepth(
            sourcedepth,
            poses[sourceindex],
            poses[targetindex],
            intrinsics,
            minimum,
            maximum,
        )
        # Geometrically predict target depth using source depth and shared poses.

        projectedvalid = ValidMask(projected, minimum, maximum)
        # Select valid reprojected target pixels.

        targetvalid = ValidMask(targetdepth, minimum, maximum)
        # Select valid measured or estimated target pixels.

        commonvalid = projectedvalid & targetvalid
        # Keep pixels where both target depths are available.

        commoncount = int(np.count_nonzero(commonvalid))
        # Count temporal comparison pixels.

        if commoncount == 0:
            # Skip pairs without overlapping projected depth.
            continue

        temporalerrorsum += float(np.abs(projected[commonvalid] - targetdepth[commonvalid]).sum())
        # Add adjacent-frame metric depth disagreement.

        temporalpixels += commoncount
        # Add valid temporal pixels.

        temporalpairs += 1
        # Record one measured adjacent pair.

    reference = bool(method.get("reference", False))
    # Identify the Astra sensor-reference method.

    return {
        "sequence": sequence["name"],
        "method": method["label"],
        "reference": reference,
        "poseframes": len(names),
        "availableframes": availableframes,
        "coverage": float(validcount / max(pixelcount, 1)),
        "astramae": 0.0 if reference else float(absoluteerrorsum / max(comparedpixels, 1)),
        "comparedframes": comparedframes,
        "comparedpixels": comparedpixels,
        "temporalmae": float(temporalerrorsum / max(temporalpixels, 1)),
        "temporalpairs": temporalpairs,
        "temporalpixels": temporalpixels,
    }
    # Return concise local results and the counts needed for interpretation.


def LoadMesh(path):
    # LoadMesh reads one nonempty triangle mesh for global evaluation.
    if not os.path.isfile(path):
        # Stop clearly when a configured reconstruction mesh is missing.
        raise FileNotFoundError(f"Missing TSDF mesh: {path}")

    mesh = o3d.io.read_triangle_mesh(path)
    # Load vertices, triangles, and optional colours.

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        # Surface metrics require a nonempty triangle mesh.
        raise RuntimeError(f"TSDF mesh is empty or has no triangles: {path}")

    return mesh
    # Return the validated triangle mesh.


def SampleSurface(mesh, count, seed):
    # SampleSurface draws deterministic approximately uniform surface points.
    if hasattr(o3d.utility, "random"):
        # Use Open3D random seeding when supported by the installed version.
        o3d.utility.random.seed(int(seed))
        # Set a repeatable surface-sampling seed.

    cloud = mesh.sample_points_uniformly(number_of_points=int(count))
    # Sample points uniformly by triangle surface area.

    return cloud
    # Return the sampled surface point cloud.


def PointDistances(source, target):
    # PointDistances measures each source point to its nearest target point.
    values = source.compute_point_cloud_distance(target)
    # Use Open3D's nearest-neighbour distance implementation.

    return np.asarray(values, dtype=np.float64)
    # Convert distances into a NumPy array in metres.


def LargestComponentRatio(mesh):
    # LargestComponentRatio measures how much mesh area belongs to one component.
    labels, counts, _ = mesh.cluster_connected_triangles()
    # Label triangle components and count triangles in each component.

    _ = labels
    # Mark the triangle labels as intentionally unused.

    counts = np.asarray(counts, dtype=np.int64)
    # Convert component triangle counts into a NumPy array.

    if counts.size == 0:
        # Return zero for a mesh with no connected triangle component.
        return 0.0, 0

    ratio = float(np.max(counts) / max(np.sum(counts), 1))
    # Divide the largest component triangle count by all triangle counts.

    return ratio, int(counts.size)
    # Return the dominant-surface ratio and component count.


def ComputeGlobal(sequence, method, referencecloud, settings, methodindex):
    # ComputeGlobal calculates the three agreed whole-mesh measurements.
    mesh = LoadMesh(method["mesh"])
    # Load the evaluated TSDF triangle mesh.

    samplecount = int(settings["surface-samples"])
    # Read the common surface point sample count.

    seed = int(settings.get("random-seed", 42)) + int(methodindex)
    # Derive a deterministic method-specific sampling seed.

    methodcloud = SampleSurface(mesh, samplecount, seed)
    # Sample the evaluated mesh surface.

    referencemethod = bool(method.get("reference", False))
    # Identify the Astra reference mesh.

    if referencemethod:
        # Astra agrees exactly with itself by definition.
        symmetricdistance = 0.0
        # Set reference self-distance to zero.

        completeness = 1.0
        # Set reference self-completeness to one.
    else:
        # Measure evaluated surface to Astra surface.
        methodtoreference = PointDistances(methodcloud, referencecloud)
        # Calculate nearest Astra distance for every evaluated point.

        referencetomethod = PointDistances(referencecloud, methodcloud)
        # Calculate nearest evaluated distance for every Astra point.

        symmetricdistance = float(
            0.5 * (np.mean(methodtoreference) + np.mean(referencetomethod))
        )
        # Average both directional mean distances in metres.

        threshold = float(settings["completeness-threshold"])
        # Read the maximum distance defining reference surface recovery.

        completeness = float(np.mean(referencetomethod <= threshold))
        # Measure the Astra surface fraction recovered within the threshold.

    componentratio, componentcount = LargestComponentRatio(mesh)
    # Measure mesh dominance and fragmentation.

    return {
        "sequence": sequence["name"],
        "method": method["label"],
        "reference": referencemethod,
        "symmetricdistance": symmetricdistance,
        "completeness": completeness,
        "largestcomponentratio": componentratio,
        "componentcount": componentcount,
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
    }
    # Return concise global metrics and supporting geometry counts.


def MethodColours(methods):
    # MethodColours assigns stable nonambiguous colours to every method.
    palette = ["#2878B5", "#F28E2B", "#2E8B57", "#C73E1D"]
    # Define blue, orange, green, and red method colours.

    return {
        method["label"]: palette[index % len(palette)]
        for index, method in enumerate(methods)
    }
    # Return a method-label to colour lookup.


def SaveGroupedBars(rows, methods, sequences, metrics, path, title):
    # SaveGroupedBars creates one horizontal-label comparison figure.
    colours = MethodColours(methods)
    # Build stable colours shared by local and global figures.

    figure, axes = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 5.2))
    # Create one side-by-side panel per selected metric.

    if len(metrics) == 1:
        # Convert a single axis into an iterable list.
        axes = [axes]

    methodlabels = [method["label"] for method in methods]
    # Keep complete method names in configured report order.

    plotlabels = [method.get("plot-label", method["label"]) for method in methods]
    # Read optional wrapped labels used only for figure axes.

    xvalues = np.arange(len(methodlabels), dtype=np.float64)
    # Build horizontal method positions.

    sequencecount = len(sequences)
    # Count compared sequences.

    barwidth = 0.8 / max(sequencecount, 1)
    # Divide available group width between sequences.

    for metricindex, metric in enumerate(metrics):
        # Draw one metric panel at a time.
        axis = axes[metricindex]
        # Select the current subplot.

        for sequenceindex, sequence in enumerate(sequences):
            # Draw one bar per method for this sequence.
            values = []
            # values stores the configured method order.

            for label in methodlabels:
                # Find this sequence and method result.
                matches = [
                    row for row in rows
                    if row["sequence"] == sequence["name"] and row["method"] == label
                ]
                # Select the matching metric row.

                values.append(float(matches[0][metric["key"]]) if matches else np.nan)
                # Add the metric value or NaN when no result exists.

            offset = (sequenceindex - (sequencecount - 1) / 2.0) * barwidth
            # Centre sequence bars around each method.

            axis.bar(
                xvalues + offset,
                values,
                width=barwidth,
                label=sequence["label"],
                color=[colours[label] for label in methodlabels],
                alpha=1.0 if sequenceindex == 0 else 0.58,
                edgecolor="black",
                linewidth=0.4,
            )
            # Draw sequence bars using method colour and sequence opacity.

        axis.set_title(metric["title"])
        # Add a concise metric title.

        axis.set_ylabel(metric["ylabel"])
        # Label metric units.

        axis.set_xticks(xvalues)
        # Place one tick below each method group.

        axis.set_xticklabels(plotlabels, rotation=0, ha="center", fontsize=8)
        # Keep all method labels horizontal.

        axis.grid(True, axis="y", alpha=0.25)
        # Add light horizontal grid lines.

    axes[0].legend()
    # Add one sequence legend to the first panel.

    figure.suptitle(title)
    # Add the complete comparison title.

    figure.tight_layout()
    # Prevent labels and panels from overlapping.

    figure.savefig(path, dpi=180)
    # Save the report-ready comparison figure.

    plt.close(figure)
    # Release figure memory.


def CommonVisualFrames(sequence, methods):
    # CommonVisualFrames returns ordered frames available for every configured method.
    commonkeys = None
    # commonkeys will hold the intersection of method frame identifiers.

    for method in methods:
        # Intersect available frame identifiers across all methods.
        keys = set(method["depthmap"].keys())
        # Read this method's available frames.

        commonkeys = keys if commonkeys is None else commonkeys & keys
        # Update the common frame intersection.

    if not commonkeys:
        # Stop when no single frame is available for all compared methods.
        raise RuntimeError(f"No common depth frame exists for {sequence['name']}.")

    return sorted(commonkeys, key=lambda key: int(key))
    # Return common frame identifiers in temporal order.


def FindVisualFrames(sequence, methods, requested, count):
    # FindVisualFrames selects one requested frame and additional temporal variations.
    commonkeys = CommonVisualFrames(sequence, methods)
    # Read all frame identifiers shared by every compared method.

    requestedvalue = int(requested)
    # Convert the requested frame identifier into an integer.

    primary = min(commonkeys, key=lambda key: abs(int(key) - requestedvalue))
    # Select the common frame closest to the requested position.

    selected = [primary]
    # Keep the requested representative frame as the first output.

    targetcount = max(1, min(int(count), len(commonkeys)))
    # Restrict the requested figure count to the available common frames.

    firstindex = int(round(0.10 * (len(commonkeys) - 1)))
    # Avoid selecting the unstable first few sequence frames.

    lastindex = int(round(0.90 * (len(commonkeys) - 1)))
    # Avoid selecting the final few sequence frames.

    candidatepool = commonkeys[firstindex:lastindex + 1]
    # Keep the useful interior sequence range for supporting evidence.

    while len(selected) < targetcount:
        # Repeatedly select the frame most separated from existing selections.
        unused = [key for key in candidatepool if key not in selected]
        # Build the remaining interior common-frame candidates.

        if not unused:
            # Fall back to sequence boundaries only when the interior is exhausted.
            unused = [key for key in commonkeys if key not in selected]
            # Keep the configured figure count valid for very short sequences.

        candidate = max(
            unused,
            key=lambda key: min(
                abs(int(key) - int(existing))
                for existing in selected
            ),
        )
        # Select the frame farthest from its nearest already-selected frame.

        selected.append(candidate)
        # Add the maximally separated temporal variation.

    return selected
    # Return the primary frame followed by temporal variations.


def DepthComparisonPath(folder, selectedkey, primary):
    # DepthComparisonPath creates stable report filenames for visual evidence.
    if primary:
        # Preserve the original filename for the requested representative frame.
        return os.path.join(folder, "depthcomparison.png")
        # Return the established report figure path.

    return os.path.join(folder, "depthcomparisonframe" + selectedkey + ".png")
    # Include the frame identifier in each additional figure filename.


def RemoveDepthComparisonFigures(folder):
    # RemoveDepthComparisonFigures deletes stale variation figures before regeneration.
    if not os.path.isdir(folder):
        # Stop when the sequence output folder does not yet exist.
        return

    for filename in os.listdir(folder):
        # Inspect every existing sequence metric output.
        if filename.startswith("depthcomparisonframe") and filename.endswith(".png"):
            # Select only automatically generated additional comparison figures.
            os.remove(os.path.join(folder, filename))
            # Remove the stale figure without touching metric tables or the main figure.


def SaveDepthComparisonFrame(sequence, methods, astra, names, width, height, settings, selectedkey, outpath):
    # SaveDepthComparisonFrame draws one tightly packed eight-panel comparison.

    matchingnames = [name for name in names if FrameKey(name) == selectedkey]
    # Find the pose image name corresponding to the selected key.

    if not matchingnames:
        # Stop when the selected common key is absent from the pose dump.
        raise RuntimeError(f"Visual frame {selectedkey} is absent from pose names.")

    name = matchingnames[0]
    # Use the unique matching pose image name.

    astradepth = DepthAt(astra["depthmap"], name, width, height)
    # Load the Astra sensor reference depth.

    minimum = float(settings["minimum-depth"])
    # Read the shared depth visualization minimum.

    maximum = float(settings["maximum-depth"])
    # Read the shared depth visualization maximum.

    errorlimit = float(settings.get("error-visual-maximum", 0.5))
    # Read the maximum absolute error shown by the colour scale.

    methodcount = len(methods)
    # Count rows required by the configured reconstruction methods.

    imageaspect = float(height) / max(float(width), 1.0)
    # Calculate the source-image height-to-width ratio.

    figurewidth = 15.0
    # Use a wide report canvas for two large image columns.

    panelwidth = 6.30
    # Reserve most horizontal space for each image column.

    figureheight = max(
        8.0,
        (panelwidth * imageaspect * methodcount) + 1.05,
    )
    # Match canvas height to four proportional source images plus headings.

    figure = plt.figure(
        figsize=(figurewidth, figureheight),
        facecolor="white",
    )
    # Create the ratio-aware canvas without automatic layout expansion.

    grid = figure.add_gridspec(
        methodcount,
        4,
        width_ratios=[1.0, 0.035, 1.0, 0.035],
        left=0.025,
        right=0.940,
        bottom=0.018,
        top=0.955,
        wspace=0.075,
        hspace=0.065,
    )
    # Allocate two image columns and one slim colour-bar column beside each.

    depthaxes = []
    # Store the left depth-image axes.

    erroraxes = []
    # Store the right absolute-error axes.

    for index in range(methodcount):
        # Create one aligned pair of image axes per method.
        depthaxes.append(figure.add_subplot(grid[index, 0]))
        # Add the left metric-depth panel.

        erroraxes.append(figure.add_subplot(grid[index, 2]))
        # Add the right absolute-error panel.

    depthbaraxis = figure.add_subplot(grid[:, 1])
    # Place the depth colour bar directly beside the complete left column.

    errorbaraxis = figure.add_subplot(grid[:, 3])
    # Place the error colour bar directly beside the complete right column.

    for index, method in enumerate(methods):
        # Draw each method using the same scale.
        depth = DepthAt(method["depthmap"], name, width, height)
        # Load the selected method depth.

        valid = ValidMask(depth, minimum, maximum)
        # Select valid method depth for visualization.

        shown = np.where(valid, depth, np.nan)
        # Hide invalid method depth from the colour map.

        depthimage = depthaxes[index].imshow(
            shown,
            cmap="turbo",
            vmin=minimum,
            vmax=maximum,
            interpolation="nearest",
            aspect="equal",
        )
        # Draw metric depth using one shared range.

        depthaxes[index].set_title(
            method["label"] + " depth",
            fontsize=12,
            pad=2,
        )
        # Label the left method panel using compact horizontal text.

        depthaxes[index].axis("off")
        # Hide pixel axes for a clean visual comparison.

        astravalid = ValidMask(astradepth, minimum, maximum)
        # Select valid Astra reference pixels.

        commonvalid = valid & astravalid
        # Keep mutually valid error pixels.

        absoluteerror = np.full(depth.shape, np.nan, dtype=np.float32)
        # Initialize hidden invalid error values.

        absoluteerror[commonvalid] = np.abs(depth[commonvalid] - astradepth[commonvalid])
        # Fill valid pixels with absolute metric disagreement.

        errorimage = erroraxes[index].imshow(
            absoluteerror,
            cmap="inferno",
            vmin=0.0,
            vmax=errorlimit,
            interpolation="nearest",
            aspect="equal",
        )
        # Draw absolute error using one shared range.

        errortitle = method["label"] + " reference mask" if method.get("reference", False) else method["label"] + " absolute error"
        # Use precise wording for reference and estimated methods.

        erroraxes[index].set_title(
            errortitle,
            fontsize=12,
            pad=2,
        )
        # Label the error panel.

        erroraxes[index].axis("off")
        # Hide pixel axes.

    depthbar = figure.colorbar(depthimage, cax=depthbaraxis)
    # Draw one full-height depth colour bar immediately beside the left panels.

    depthbar.set_label("Depth (m)", fontsize=12, labelpad=8)
    # Label the depth scale with enough separation from its tick values.

    depthbar.ax.tick_params(labelsize=10)
    # Keep depth-scale numbers readable without widening the bar.

    errorbar = figure.colorbar(errorimage, cax=errorbaraxis)
    # Draw one full-height error colour bar immediately beside the right panels.

    errorbar.set_label("Absolute error (m)", fontsize=12, labelpad=8)
    # Label the error scale with enough right-side clearance.

    errorbar.ax.tick_params(labelsize=10)
    # Keep error-scale numbers readable without widening the bar.

    figure.suptitle(
        sequence["label"] + " frame " + selectedkey + " depth and Astra-reference error",
        fontsize=16,
        y=0.985,
    )
    # Identify the sequence and selected frame.

    figure.savefig(
        outpath,
        dpi=180,
        facecolor="white",
    )
    # Save the representative local visual comparison.

    plt.close(figure)
    # Release figure memory.


def SaveDepthComparisons(sequence, methods, astra, names, width, height, settings, folder):
    # SaveDepthComparisons creates the primary figure and additional temporal evidence.
    figurecount = int(settings.get("visual-frame-count", 4))
    # Read how many distinct comparison frames should be generated per sequence.

    selectedkeys = FindVisualFrames(
        sequence,
        methods,
        sequence.get("visual-frame", len(names) // 2),
        figurecount,
    )
    # Select the requested frame plus well-spaced temporal variations.

    RemoveDepthComparisonFigures(folder)
    # Remove old variation figures so outputs match the current configuration.

    for index, selectedkey in enumerate(selectedkeys):
        # Render every selected frame with an identical layout and colour scale.
        outpath = DepthComparisonPath(
            folder,
            selectedkey,
            index == 0,
        )
        # Preserve depthcomparison.png for the primary frame and name additions by frame.

        SaveDepthComparisonFrame(
            sequence,
            methods,
            astra,
            names,
            width,
            height,
            settings,
            selectedkey,
            outpath,
        )
        # Save one tightly packed eight-panel comparison figure.

        print(f"[VISUAL] {sequence['name']} frame={selectedkey} path={outpath}")
        # Report each generated visual-evidence file.


def PrepareMethods(sequence, configuredmethods):
    # PrepareMethods resolves sequence-specific paths and indexes depth files.
    methods = []
    # methods stores prepared method dictionaries in report order.

    for configured in configuredmethods:
        # Resolve each configured method for this sequence.
        depthfolder = configured["depth-folder"].format(**sequence)
        # Substitute sequence values into the depth-folder template.

        meshpath = configured["mesh"].format(**sequence)
        # Substitute sequence values into the mesh path template.

        method = {
            "key": configured["key"],
            "label": configured["label"],
            "reference": bool(configured.get("reference", False)),
            "depthfolder": depthfolder,
            "depthmap": BuildDepthMap(depthfolder),
            "mesh": meshpath,
        }
        # Build the prepared method record.

        if not method["depthmap"]:
            # Stop when a configured method has no depth maps.
            raise RuntimeError(f"No depth files found for {sequence['name']} {method['label']}: {depthfolder}")

        methods.append(method)
        # Add the prepared method to report order.

    return methods
    # Return all prepared methods for this sequence.


def Main():
    # Main runs local and global evaluation for all configured sequences.
    parser = argparse.ArgumentParser()
    # Create the command-line parser.

    parser.add_argument("--config", required=True, type=str)
    # Require the consolidated metric configuration path.

    arguments = parser.parse_args()
    # Parse command-line values.

    config = LoadConfig(arguments.config)
    # Load the multi-sequence evaluation configuration.

    outputroot = MakeFolder(os.path.abspath(config["output-folder"]))
    # Create the common metric output folder.

    settings = config["settings"]
    # Read shared local and global metric settings.

    sequences = config["sequences"]
    # Read evaluated sequence definitions.

    configuredmethods = config["methods"]
    # Read final depth and TSDF method definitions.

    alllocal = []
    # alllocal stores local rows across both sequences.

    allglobal = []
    # allglobal stores global rows across both sequences.

    summary = {
        "reference-note": "Astra depth and Astra TSDF are practical sensor references, not absolute ground truth.",
        "config": os.path.abspath(arguments.config),
        "settings": settings,
        "sequences": {},
    }
    # Start the complete structured result.

    for sequence in sequences:
        # Evaluate one sequence at a time.
        sequencefolder = MakeFolder(os.path.join(outputroot, sequence["name"]))
        # Create this sequence's metric output folder.

        methods = PrepareMethods(sequence, configuredmethods)
        # Resolve and validate all four method outputs.

        referencematches = [method for method in methods if method["reference"]]
        # Find the configured Astra sensor-reference method.

        if len(referencematches) != 1:
            # Exactly one reference is required for meaningful comparisons.
            raise RuntimeError("Exactly one method must have reference: true.")

        astra = referencematches[0]
        # Store the Astra reference method.

        posedumppath = sequence["pose-dump"].format(**sequence)
        # Resolve the sequence's common Astra-tuned DF-VO pose dump.

        names, poses, intrinsics, width, height = ReadPoseDump(posedumppath)
        # Load shared image order, poses, camera model, and dimensions.

        localrows = []
        # localrows stores this sequence's local method results.

        for method in methods:
            # Compute local measurements for each method.
            result = ComputeLocal(
                sequence,
                method,
                astra,
                names,
                poses,
                intrinsics,
                width,
                height,
                settings,
            )
            # Calculate coverage, Astra MAE, and temporal reprojection MAE.

            localrows.append(result)
            # Add this method to the sequence table.

            alllocal.append(result)
            # Add this method to the combined table.

            print(
                f"[LOCAL] {sequence['name']} {method['label']} "
                f"coverage={result['coverage']:.4f} "
                f"astramae={result['astramae']:.4f} "
                f"temporalmae={result['temporalmae']:.4f}"
            )
            # Print concise local progress and results.

        referencemesh = LoadMesh(astra["mesh"])
        # Load the Astra TSDF reference mesh.

        referencecloud = SampleSurface(
            referencemesh,
            int(settings["surface-samples"]),
            int(settings.get("random-seed", 42)),
        )
        # Sample one common Astra reference surface for all method comparisons.

        globalrows = []
        # globalrows stores this sequence's global method results.

        for methodindex, method in enumerate(methods):
            # Compute whole-mesh measurements for each method.
            result = ComputeGlobal(
                sequence,
                method,
                referencecloud,
                settings,
                methodindex + 1,
            )
            # Calculate surface distance, completeness, and component dominance.

            globalrows.append(result)
            # Add this method to the sequence global table.

            allglobal.append(result)
            # Add this method to the combined global table.

            print(
                f"[GLOBAL] {sequence['name']} {method['label']} "
                f"distance={result['symmetricdistance']:.4f} "
                f"completeness={result['completeness']:.4f} "
                f"largest={result['largestcomponentratio']:.4f}"
            )
            # Print concise global progress and results.

        SaveCsv(localrows, os.path.join(sequencefolder, "localmetrics.csv"))
        # Save the sequence local metric table.

        SaveCsv(globalrows, os.path.join(sequencefolder, "globalmetrics.csv"))
        # Save the sequence global metric table.

        SaveDepthComparisons(
            sequence,
            methods,
            astra,
            names,
            width,
            height,
            settings,
            sequencefolder,
        )
        # Save the primary and additional same-scale depth and error visuals.

        sequencesummary = {
            "pose-dump": posedumppath,
            "local": localrows,
            "global": globalrows,
        }
        # Build this sequence's structured summary.

        SaveJson(sequencesummary, os.path.join(sequencefolder, "summary.json"))
        # Save the sequence JSON summary.

        summary["sequences"][sequence["name"]] = sequencesummary
        # Add the sequence to the complete result.

    SaveCsv(alllocal, os.path.join(outputroot, "localmetrics.csv"))
    # Save one combined local table for both sequences.

    SaveCsv(allglobal, os.path.join(outputroot, "globalmetrics.csv"))
    # Save one combined global table for both sequences.

    SaveGroupedBars(
        alllocal,
        configuredmethods,
        sequences,
        [
            {"key": "coverage", "title": "Valid depth coverage", "ylabel": "Fraction"},
            {"key": "astramae", "title": "Depth agreement with Astra", "ylabel": "MAE (m)"},
            {"key": "temporalmae", "title": "Adjacent-frame consistency", "ylabel": "Reprojection MAE (m)"},
        ],
        os.path.join(outputroot, "localcomparison.png"),
        "Local depth evaluation",
    )
    # Save the combined local comparison figure.

    SaveGroupedBars(
        allglobal,
        configuredmethods,
        sequences,
        [
            {"key": "symmetricdistance", "title": "Surface agreement with Astra TSDF", "ylabel": "Symmetric distance (m)"},
            {"key": "completeness", "title": "Astra surface completeness", "ylabel": "Fraction within threshold"},
            {"key": "largestcomponentratio", "title": "Largest connected component", "ylabel": "Triangle fraction"},
        ],
        os.path.join(outputroot, "globalcomparison.png"),
        "Global TSDF evaluation",
    )
    # Save the combined global comparison figure.

    SaveJson(summary, os.path.join(outputroot, "summary.json"))
    # Save the complete two-sequence result.

    print("Depth and TSDF metrics complete:", outputroot)
    # Report the final output folder.


if __name__ == "__main__":
    # Run only when this evaluator is executed directly.
    Main()
    # Start the consolidated depth and TSDF evaluation.
