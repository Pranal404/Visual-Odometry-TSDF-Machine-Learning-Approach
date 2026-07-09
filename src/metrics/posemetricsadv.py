"""
Advanced pose metrics for DF-VO thesis experiments.

This script is intentionally separate from posemetricsbasics.py.

How this script works, step by step:

1. Read a YAML config file.
2. Load one or more DF-VO posedump files.
3. Treat reference-based metrics as disabled unless the config explicitly enables them.
4. For each run, compute local motion statistics.
5. For each run, save raw trajectory and local stability outputs.
6. If enabled, compute reference-based ATE and RPE as baseline comparisons only.
7. Save per-run CSV files, JSON summaries, and plots.
8. If more than one run is configured, save comparison tables and overlay plots.

Syntax notes:

- import loads a Python library.
- def creates a function.
- A function name starts with a capital letter in this file.
- A dictionary stores named values.
- A list stores ordered values.
- for repeats work over each item.
- if chooses a block only when a condition is true.
- return sends a result back to the caller.
- Path objects make file paths safer than plain strings.
- NumPy arrays store numeric matrices and trajectories.
- Matrix multiplication uses the @ operator.
"""

# Explanation: This line imports a standard library module used later in the script.
import csv
# Explanation: This line imports a standard library module used later in the script.
import json
# Explanation: This line imports a standard library module used later in the script.
import sys
# Explanation: This line imports a specific helper from a Python module.
from pathlib import Path

# Explanation: This line imports a standard library module used later in the script.
import matplotlib
# Explanation: This line selects the non-interactive plotting backend so images can be saved without opening a window.
matplotlib.use("Agg")
# Explanation: This line imports a standard library module used later in the script.
import matplotlib.pyplot as plt
# Explanation: This line imports a standard library module used later in the script.
import numpy as np
# Explanation: This line imports a standard library module used later in the script.
import yaml


# Explanation: This line starts the LoadConfig function.
def LoadConfig(configpath):
    """
    Load a YAML config file.

    Step wise:
    1. Convert the text path into a Path object.
    2. Open the file.
    3. Parse YAML into Python dictionaries and lists.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(configpath).expanduser()
    # Explanation: This line opens a managed resource and closes it automatically after the block.
    with pathobject.open("r", encoding="utf-8") as fileobject:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        configdata = yaml.safe_load(fileobject)
    # Explanation: This line sends the computed value back to the function caller.
    return configdata


# Explanation: This line starts the MakeFolder function.
def MakeFolder(folderpath):
    """
    Create a folder when it does not already exist.

    Step wise:
    1. Convert the input into a Path object.
    2. Create parent folders too.
    3. Return the folder path for later use.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(folderpath).expanduser()
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject.mkdir(parents=True, exist_ok=True)
    # Explanation: This line sends the computed value back to the function caller.
    return pathobject


# Explanation: This line starts the RemoveFile function.
def RemoveFile(filepath):
    """
    Remove a stale output file when it exists.

    Step wise:
    1. Convert the path into a Path object.
    2. Check whether the file exists.
    3. Delete only that file.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(filepath).expanduser()
    # Explanation: This line checks whether the stale output file exists.
    if pathobject.exists():
        # Explanation: This line removes the stale output file.
        pathobject.unlink()


# Explanation: This line starts the SaveJson function.
def SaveJson(dataobject, outputpath):
    """
    Save a dictionary as readable JSON.

    Step wise:
    1. Build the output path.
    2. Make sure the parent folder exists.
    3. Write indented JSON text.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(outputpath).expanduser()
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(pathobject.parent)
    # Explanation: This line opens a managed resource and closes it automatically after the block.
    with pathobject.open("w", encoding="utf-8") as fileobject:
        # Explanation: This line writes the JSON data with readable indentation.
        json.dump(dataobject, fileobject, indent=2)


# Explanation: This line starts the SaveCsv function.
def SaveCsv(rowlist, outputpath):
    """
    Save a list of dictionaries as a CSV table.

    Step wise:
    1. Use the first row keys as column names.
    2. Write one header row.
    3. Write one data row for every dictionary.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(outputpath).expanduser()
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(pathobject.parent)
    # Explanation: This line checks a condition before running the indented block below.
    if len(rowlist) == 0:
        # Explanation: This line creates or updates a Path object for filesystem access.
        pathobject.write_text("", encoding="utf-8")
        # Explanation: This line exits the current function without returning a value.
        return
    # Explanation: This line opens a managed resource and closes it automatically after the block.
    with pathobject.open("w", newline="", encoding="utf-8") as fileobject:
        # Explanation: This line writes CSV headers or rows to the output table.
        writerobject = csv.DictWriter(fileobject, fieldnames=list(rowlist[0].keys()))
        # Explanation: This line writes CSV headers or rows to the output table.
        writerobject.writeheader()
        # Explanation: This line writes CSV headers or rows to the output table.
        writerobject.writerows(rowlist)


# Explanation: This line starts the LoadDfvoPoses function.
def LoadDfvoPoses(posepath):
    """
    Load camera poses from a DF-VO npz posedump.

    Step wise:
    1. Open the npz file.
    2. Prefer the Twc key because DF-VO exports camera-to-world poses there.
    3. Fall back to other likely pose keys if needed.
    4. Return an N x 4 x 4 pose array.
    """
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(posepath).expanduser()
    # Explanation: This line checks a condition before running the indented block below.
    if not pathobject.exists():
        # Explanation: This line stops execution with a clear error message.
        raise FileNotFoundError(f"Pose dump not found: {pathobject}")
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    posedata = np.load(pathobject, None, True)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    keylist = ["Twc", "poses", "pose", "predposes", "trajectory", "traj"]
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for keyname in keylist:
        # Explanation: This line checks a condition before running the indented block below.
        if keyname in posedata.files:
            # Explanation: This line sends the computed value back to the function caller.
            return NormalizePoses(np.asarray(posedata[keyname], dtype=np.float64))
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for keyname in posedata.files:
        # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
        candidate = np.asarray(posedata[keyname])
        # Explanation: This line checks a condition before running the indented block below.
        if candidate.ndim >= 3 and candidate.shape[-2:] == (4, 4):
            # Explanation: This line sends the computed value back to the function caller.
            return NormalizePoses(candidate.astype(np.float64))
    # Explanation: This line stops execution with a clear error message.
    raise KeyError(f"No 4x4 pose array found inside: {pathobject}")


# Explanation: This line starts the LoadReference function.
def LoadReference(referencepath):
    """
    Load reference camera-to-world poses from transforms.json.

    Step wise:
    1. Return None when the reference path is blank or missing.
    2. Read JSON.
    3. Collect every frame transform matrix.
    4. Return an N x 4 x 4 pose array.
    """
    # Explanation: This line checks a condition before running the indented block below.
    if str(referencepath).strip() == "":
        # Explanation: This line sends the computed value back to the function caller.
        return None
    # Explanation: This line creates or updates a Path object for filesystem access.
    pathobject = Path(referencepath).expanduser()
    # Explanation: This line checks a condition before running the indented block below.
    if not pathobject.exists():
        # Explanation: This line sends the computed value back to the function caller.
        return None
    # Explanation: This line opens a managed resource and closes it automatically after the block.
    with pathobject.open("r", encoding="utf-8") as fileobject:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        dataobject = json.load(fileobject)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    poselist = []
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for frameobject in dataobject.get("frames", []):
        # Explanation: This line creates or updates a variable used by the metric calculation.
        matrixobject = frameobject.get("transform_matrix")
        # Explanation: This line checks a condition before running the indented block below.
        if matrixobject is not None:
            # Explanation: This line creates or updates a variable used by the metric calculation.
            poselist.append(np.asarray(matrixobject, dtype=np.float64))
    # Explanation: This line checks a condition before running the indented block below.
    if len(poselist) == 0:
        # Explanation: This line sends the computed value back to the function caller.
        return None
    # Explanation: This line sends the computed value back to the function caller.
    return NormalizePoses(np.stack(poselist, axis=0))


# Explanation: This line starts the NormalizePoses function.
def NormalizePoses(posearray):
    """
    Make sure pose data has shape N x 4 x 4.

    Step wise:
    1. Convert input to floating point.
    2. Accept N x 4 x 4 directly.
    3. Accept N x 16 by reshaping into matrices.
    4. Reject anything else clearly.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    posearray = np.asarray(posearray, dtype=np.float64)
    # Explanation: This line checks a condition before running the indented block below.
    if posearray.ndim == 3 and posearray.shape[-2:] == (4, 4):
        # Explanation: This line sends the computed value back to the function caller.
        return posearray
    # Explanation: This line checks a condition before running the indented block below.
    if posearray.ndim == 2 and posearray.shape[1] == 16:
        # Explanation: This line sends the computed value back to the function caller.
        return posearray.reshape((-1, 4, 4))
    # Explanation: This line stops execution with a clear error message.
    raise ValueError(f"Unsupported pose shape: {posearray.shape}")


# Explanation: This line starts the RotationAngle function.
def RotationAngle(rotationmatrix):
    """
    Convert a rotation matrix into an angle in degrees.

    Step wise:
    1. Use the matrix trace formula.
    2. Clamp the cosine value to avoid floating point overflow.
    3. Convert radians to degrees.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    tracevalue = (np.trace(rotationmatrix) - 1.0) / 2.0
    # Explanation: This line creates or updates a variable used by the metric calculation.
    tracevalue = float(np.clip(tracevalue, -1.0, 1.0))
    # Explanation: This line sends the computed value back to the function caller.
    return float(np.degrees(np.arccos(tracevalue)))


# Explanation: This line starts the GetCenters function.
def GetCenters(posearray):
    """
    Extract camera centers from camera-to-world poses.

    Step wise:
    1. Normalize the pose array.
    2. Return the translation column from every pose.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posearray = NormalizePoses(posearray)
    # Explanation: This line sends the computed value back to the function caller.
    return posearray[:, :3, 3]


# Explanation: This line starts the Summarize function.
def Summarize(values):
    """
    Summarize a numeric list.

    Step wise:
    1. Convert values into a NumPy array.
    2. Return count, mean, median, min, max, standard deviation, and RMSE.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    valuearray = np.asarray(values, dtype=np.float64)
    # Explanation: This line checks a condition before running the indented block below.
    if valuearray.size == 0:
        # Explanation: This line sends the computed value back to the function caller.
        return {"count": 0}
    # Explanation: This line sends the computed value back to the function caller.
    return {
        # Explanation: This line provides one value inside a multi-line Python expression.
        "count": int(valuearray.size),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "mean": float(np.mean(valuearray)),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "median": float(np.median(valuearray)),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "min": float(np.min(valuearray)),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "max": float(np.max(valuearray)),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "std": float(np.std(valuearray)),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "rmse": float(np.sqrt(np.mean(valuearray ** 2))),
    # Explanation: This line closes a multi-line Python expression.
    }


# Explanation: This line starts the PathLength function.
def PathLength(centerarray):
    """
    Compute total trajectory length from camera centers.

    Step wise:
    1. Compute distance between neighboring centers.
    2. Sum all distances.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    centerarray = np.asarray(centerarray, dtype=np.float64)
    # Explanation: This line checks a condition before running the indented block below.
    if centerarray.shape[0] < 2:
        # Explanation: This line sends the computed value back to the function caller.
        return 0.0
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    steps = np.linalg.norm(centerarray[1:] - centerarray[:-1], axis=1)
    # Explanation: This line sends the computed value back to the function caller.
    return float(np.sum(steps))


# Explanation: This line starts the AlignCenters function.
def AlignCenters(sourcecenters, referencecenters):
    """
    Align source centers to reference centers with Sim3.

    Step wise:
    1. Trim both trajectories to the same length.
    2. Remove each trajectory mean.
    3. Use SVD to find the best rotation.
    4. Estimate scale.
    5. Estimate translation.
    6. Return aligned centers and point errors.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    paircount = min(sourcecenters.shape[0], referencecenters.shape[0])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    sourcearray = sourcecenters[:paircount]
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencearray = referencecenters[:paircount]
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    sourcemean = np.mean(sourcearray, axis=0)
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    referencemean = np.mean(referencearray, axis=0)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    sourcecentered = sourcearray - sourcemean
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencecentered = referencearray - referencemean
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    covmatrix = sourcecentered.T @ referencecentered / float(paircount)
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    leftmatrix, singularvalues, rightmatrix = np.linalg.svd(covmatrix)
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    rotationmatrix = rightmatrix.T @ leftmatrix.T
    # Explanation: This line checks a condition before running the indented block below.
    if np.linalg.det(rotationmatrix) < 0:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        rightmatrix[-1, :] *= -1.0
        # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
        rotationmatrix = rightmatrix.T @ leftmatrix.T
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    sourcevariance = np.mean(np.sum(sourcecentered ** 2, axis=1))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    scalevalue = float(np.sum(singularvalues) / max(sourcevariance, 1e-12))
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    translationvector = referencemean - scalevalue * (rotationmatrix @ sourcemean)
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    alignedcenters = (scalevalue * (rotationmatrix @ sourcearray.T)).T + translationvector
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    errorarray = np.linalg.norm(alignedcenters - referencearray, axis=1)
    # Explanation: This line sends the computed value back to the function caller.
    return alignedcenters, errorarray, scalevalue, rotationmatrix, translationvector


# Explanation: This line starts the AlignPoses function.
def AlignPoses(posearray, scalevalue, rotationmatrix, translationvector):
    """
    Apply the Sim3 center alignment to full camera poses.

    Step wise:
    1. Copy each pose.
    2. Rotate every camera orientation by the alignment rotation.
    3. Scale, rotate, and translate every camera center.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posearray = NormalizePoses(posearray)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    alignedposes = posearray.copy()
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for poseindex in range(posearray.shape[0]):
        # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
        alignedposes[poseindex, :3, :3] = rotationmatrix @ posearray[poseindex, :3, :3]
        # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
        alignedposes[poseindex, :3, 3] = scalevalue * (rotationmatrix @ posearray[poseindex, :3, 3]) + translationvector
    # Explanation: This line sends the computed value back to the function caller.
    return alignedposes


# Explanation: This line starts the ComputeLocalMotion function.
def ComputeLocalMotion(posearray):
    """
    Compute local frame-to-frame motion without a reference.

    Step wise:
    1. Compare each pose to the next pose.
    2. Store translation magnitude and rotation angle.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posearray = NormalizePoses(posearray)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    rowlist = []
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for frameindex in range(posearray.shape[0] - 1):
        # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
        relativepose = np.linalg.inv(posearray[frameindex]) @ posearray[frameindex + 1]
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        rowlist.append({
            # Explanation: This line provides one value inside a multi-line Python expression.
            "frame": int(frameindex),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "nextframe": int(frameindex + 1),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationm": float(np.linalg.norm(relativepose[:3, 3])),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationdeg": RotationAngle(relativepose[:3, :3]),
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        })
    # Explanation: This line sends the computed value back to the function caller.
    return rowlist


# Explanation: This line starts the CountSpikes function.
def CountSpikes(values, factorvalue):
    """
    Count local motion spikes using a robust median absolute deviation rule.

    Step wise:
    1. Compute median value.
    2. Compute median absolute deviation.
    3. Mark a spike when value is above median plus factor times deviation.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    valuearray = np.asarray(values, dtype=np.float64)
    # Explanation: This line checks a condition before running the indented block below.
    if valuearray.size == 0:
        # Explanation: This line sends the computed value back to the function caller.
        return {"count": 0, "threshold": 0.0}
    # Explanation: This line creates or updates a variable used by the metric calculation.
    medianvalue = float(np.median(valuearray))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    madvalue = float(np.median(np.abs(valuearray - medianvalue)))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    thresholdvalue = medianvalue + float(factorvalue) * max(madvalue, 1e-12)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    spikecount = int(np.sum(valuearray > thresholdvalue))
    # Explanation: This line sends the computed value back to the function caller.
    return {"count": spikecount, "threshold": float(thresholdvalue)}


# Explanation: This line starts the ComputeRpe function.
def ComputeRpe(posearray, referencearray, intervallist):
    """
    Compute Relative Pose Error for fixed frame intervals.

    Step wise:
    1. For each interval, compare relative motion over that interval.
    2. Translation error is the difference between relative translations.
    3. Rotation error is the angle between relative rotations.
    4. Return one row per interval.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posearray = NormalizePoses(posearray)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencearray = NormalizePoses(referencearray)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    paircount = min(posearray.shape[0], referencearray.shape[0])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    rowlist = []
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for intervalvalue in intervallist:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        transerrors = []
        # Explanation: This line creates or updates a variable used by the metric calculation.
        roterrors = []
        # Explanation: This line starts a loop that repeats the indented block for each item.
        for frameindex in range(0, paircount - int(intervalvalue)):
            # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
            posemove = np.linalg.inv(posearray[frameindex]) @ posearray[frameindex + int(intervalvalue)]
            # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
            refmove = np.linalg.inv(referencearray[frameindex]) @ referencearray[frameindex + int(intervalvalue)]
            # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
            errormove = np.linalg.inv(refmove) @ posemove
            # Explanation: This line is part of the pose metric calculation or plotting workflow.
            transerrors.append(float(np.linalg.norm(errormove[:3, 3])))
            # Explanation: This line is part of the pose metric calculation or plotting workflow.
            roterrors.append(RotationAngle(errormove[:3, :3]))
        # Explanation: This line creates or updates a variable used by the metric calculation.
        transsummary = Summarize(transerrors)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        rotsummary = Summarize(roterrors)
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        rowlist.append({
            # Explanation: This line provides one value inside a multi-line Python expression.
            "interval": int(intervalvalue),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "paircount": transsummary.get("count", 0),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationmeanm": transsummary.get("mean", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationmedianm": transsummary.get("median", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationrmsem": transsummary.get("rmse", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationmaxm": transsummary.get("max", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationmeandeg": rotsummary.get("mean", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationmediandeg": rotsummary.get("median", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationrmsedeg": rotsummary.get("rmse", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationmaxdeg": rotsummary.get("max", ""),
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        })
    # Explanation: This line sends the computed value back to the function caller.
    return rowlist


# Explanation: This line starts the SaveLine function.
def SaveLine(xvalues, yvalues, titletext, xlabel, ylabel, outputpath):
    """
    Save one line plot.

    Step wise:
    1. Open a Matplotlib figure.
    2. Draw the values.
    3. Label the figure.
    4. Save the image.
    """
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(Path(outputpath).expanduser().parent)
    # Explanation: This line creates a new Matplotlib figure for a plot.
    plt.figure(figsize=(10, 4))
    # Explanation: This line draws a trajectory or metric curve on the current plot.
    plt.plot(xvalues, yvalues, marker="o", markersize=2, linewidth=1)
    # Explanation: This line sets the title of the plot.
    plt.title(titletext)
    # Explanation: This line labels the horizontal axis of the plot.
    plt.xlabel(xlabel)
    # Explanation: This line labels the vertical axis of the plot.
    plt.ylabel(ylabel)
    # Explanation: This line adds a grid so the plot is easier to read.
    plt.grid(True, alpha=0.3)
    # Explanation: This line adjusts spacing so labels and titles fit cleanly.
    plt.tight_layout()
    # Explanation: This line saves the current plot image to disk.
    plt.savefig(str(outputpath), dpi=180)
    # Explanation: This line closes the figure to free plotting memory.
    plt.close()


# Explanation: This line starts the SaveTrajectory function.
def SaveTrajectory(centerarray, labeltext, outputpath):
    """
    Save one top-down trajectory plot.

    Step wise:
    1. Plot X position on the horizontal axis.
    2. Plot Z position on the vertical axis.
    3. Use equal axis scaling.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    centerarray = np.asarray(centerarray, dtype=np.float64)
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(Path(outputpath).expanduser().parent)
    # Explanation: This line creates a new Matplotlib figure for a plot.
    plt.figure(figsize=(7, 7))
    # Explanation: This line draws a trajectory or metric curve on the current plot.
    plt.plot(centerarray[:, 0], centerarray[:, 2], marker="o", markersize=2, linewidth=1.2, label=labeltext)
    # Explanation: This line labels the horizontal axis of the plot.
    plt.xlabel("X position")
    # Explanation: This line labels the vertical axis of the plot.
    plt.ylabel("Z position")
    # Explanation: This line sets the title of the plot.
    plt.title(labeltext)
    # Explanation: This line keeps the plot axes scaled consistently.
    plt.axis("equal")
    # Explanation: This line adds a grid so the plot is easier to read.
    plt.grid(True, alpha=0.3)
    # Explanation: This line adds the legend that identifies each run.
    plt.legend()
    # Explanation: This line adjusts spacing so labels and titles fit cleanly.
    plt.tight_layout()
    # Explanation: This line saves the current plot image to disk.
    plt.savefig(str(outputpath), dpi=180)
    # Explanation: This line closes the figure to free plotting memory.
    plt.close()


# Explanation: This line starts the BuildDfvoPlan function.
def BuildDfvoPlan(centerarray):
    """
    Convert camera centers into DF-VO map-style plan coordinates.

    Step wise:
    1. Read X from each camera center.
    2. Read Z from each camera center.
    3. Negate Z to match DF-VO map.png screen direction.
    4. Return a two-column array for plotting.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    centerarray = np.asarray(centerarray, dtype=np.float64)
    # Explanation: This line sends the computed value back to the function caller.
    return np.stack([centerarray[:, 0], -centerarray[:, 2]], axis=1)


# Explanation: This line starts the NormalizePlan function.
def NormalizePlan(planarray):
    """
    Normalize one plan-view trajectory for shape comparison.

    Step wise:
    1. Move the first point to the origin.
    2. Compute the total path length in the plan view.
    3. Divide by that path length so all runs use the same visual scale.

    Why this exists:
    Raw metric trajectories can have very different path lengths. That is useful
    for drift evidence, but it can hide shape differences. This normalized view
    shows whether the path shape changed between experiments.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    planarray = np.asarray(planarray, dtype=np.float64)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    shiftedarray = planarray - planarray[0]
    # Explanation: This line checks a condition before running the indented block below.
    if shiftedarray.shape[0] < 2:
        # Explanation: This line sends the computed value back to the function caller.
        return shiftedarray
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    steparray = np.linalg.norm(shiftedarray[1:] - shiftedarray[:-1], axis=1)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    lengthvalue = float(np.sum(steparray))
    # Explanation: This line checks a condition before running the indented block below.
    if lengthvalue <= 1e-12:
        # Explanation: This line sends the computed value back to the function caller.
        return shiftedarray
    # Explanation: This line sends the computed value back to the function caller.
    return shiftedarray / lengthvalue


# Explanation: This line starts the AlignPlan function.
def AlignPlan(sourceplan, referenceplan):
    """
    Align one 2D plan trajectory to a reference 2D plan trajectory.

    Step wise:
    1. Trim both trajectories to the same number of points.
    2. Move both trajectories to their own mean center.
    3. Use SVD to find the best 2D rotation.
    4. Use one scale value so the path sizes match visually.
    5. Use one translation vector so the aligned path sits on the reference.

    Why this exists:
    A start-point-only plot can make similar trajectories look separated when
    heading or scale differs. This function creates a clean visual comparison
    of path shape in one common plan-view frame.
    """
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    sourceplan = np.asarray(sourceplan, dtype=np.float64)
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    referenceplan = np.asarray(referenceplan, dtype=np.float64)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    paircount = min(sourceplan.shape[0], referenceplan.shape[0])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    sourcearray = sourceplan[:paircount]
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencearray = referenceplan[:paircount]
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    sourcemean = np.mean(sourcearray, axis=0)
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    referencemean = np.mean(referencearray, axis=0)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    sourcecentered = sourcearray - sourcemean
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencecentered = referencearray - referencemean
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    covmatrix = sourcecentered.T @ referencecentered / float(paircount)
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    leftmatrix, singularvalues, rightmatrix = np.linalg.svd(covmatrix)
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    rotationmatrix = rightmatrix.T @ leftmatrix.T
    # Explanation: This line checks a condition before running the indented block below.
    if np.linalg.det(rotationmatrix) < 0:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        rightmatrix[-1, :] *= -1.0
        # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
        rotationmatrix = rightmatrix.T @ leftmatrix.T
    # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
    sourcevariance = np.mean(np.sum(sourcecentered ** 2, axis=1))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    scalevalue = float(np.sum(singularvalues) / max(sourcevariance, 1e-12))
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    translationvector = referencemean - scalevalue * (rotationmatrix @ sourcemean)
    # Explanation: This line uses matrix multiplication for pose, alignment, or trajectory math.
    alignedplan = (scalevalue * (rotationmatrix @ sourcearray.T)).T + translationvector
    # Explanation: This line sends the computed value back to the function caller.
    return alignedplan


# Explanation: This line starts the ChooseReferencePlan function.
def ChooseReferencePlan(results):
    """
    Choose the visual reference trajectory for plan-view alignment.

    Step wise:
    1. Prefer the Monodepth2 tuned run because it is the middle experiment.
    2. Fall back to the first configured run if that run is not present.
    3. Return the reference plan array.
    """
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for resultobject in results:
        # Explanation: This line checks a condition before running the indented block below.
        if "monodepth2" in resultobject["id"].lower():
            # Explanation: This line sends the computed value back to the function caller.
            return BuildDfvoPlan(resultobject["centers"])
    # Explanation: This line sends the computed value back to the function caller.
    return BuildDfvoPlan(results[0]["centers"])


# Explanation: This line starts the SaveDfvoPlanOverlay function.
def SaveDfvoPlanOverlay(results, outputpath):
    """
    Save a DF-VO style plan-view overlay for multiple runs.

    Step wise:
    1. Read raw camera centers from every run.
    2. Use X as the horizontal plot value.
    3. Use negative Z as the vertical plot value, matching DF-VO map.png.
    4. Align each 2D plan trajectory to the same visual reference.
    5. Draw every run with its configured colour.
    6. Save exactly one trajectory comparison image.

    Why negative Z:
    DF-VO draws map.png with image coordinates. In image coordinates, positive
    vertical screen direction goes downward, so DF-VO draws y as negative z.

    Why 2D alignment:
    The thesis image should show path-shape differences clearly. Scale and
    metric drift are still reported in the numeric ATE, RPE, and path-length
    table, so this plot is only the visual shape comparison.
    """
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(Path(outputpath).expanduser().parent)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referenceplan = ChooseReferencePlan(results)
    # Explanation: This line creates a new Matplotlib figure for a plot.
    plt.figure(figsize=(7, 7))
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for resultobject in results:
        # Explanation: This line performs a NumPy numeric operation on arrays or matrices.
        centerarray = np.asarray(resultobject["centers"], dtype=np.float64)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        planarray = BuildDfvoPlan(centerarray)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        planarray = AlignPlan(planarray, referenceplan)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        colorvalue = resultobject["color"] if resultobject["color"] else None
        # Explanation: This line draws a trajectory or metric curve on the current plot.
        plt.plot(
            # Explanation: This line provides one value inside a multi-line Python expression.
            planarray[:, 0],
            # Explanation: This line provides one value inside a multi-line Python expression.
            planarray[:, 1],
            # Explanation: This line creates or updates a variable used by the metric calculation.
            marker="o",
            # Explanation: This line creates or updates a variable used by the metric calculation.
            markersize=2,
            # Explanation: This line creates or updates a variable used by the metric calculation.
            linewidth=1.2,
            # Explanation: This line creates or updates a variable used by the metric calculation.
            label=resultobject["label"],
            # Explanation: This line creates or updates a variable used by the metric calculation.
            color=colorvalue,
        # Explanation: This line closes a multi-line Python expression.
        )
    # Explanation: This line labels the horizontal axis of the plot.
    plt.xlabel("Aligned X")
    # Explanation: This line labels the vertical axis of the plot.
    plt.ylabel("Aligned negative Z")
    # Explanation: This line sets the title of the plot.
    plt.title("DF-VO plan-view trajectory comparison")
    # Explanation: This line keeps the plot axes scaled consistently.
    plt.axis("equal")
    # Explanation: This line adds a grid so the plot is easier to read.
    plt.grid(True, alpha=0.3)
    # Explanation: This line adds the legend that identifies each run.
    plt.legend()
    # Explanation: This line adjusts spacing so labels and titles fit cleanly.
    plt.tight_layout()
    # Explanation: This line saves the current plot image to disk.
    plt.savefig(str(outputpath), dpi=180)
    # Explanation: This line closes the figure to free plotting memory.
    plt.close()


# Explanation: This line starts the SaveMotionStabilityVisual function.
def SaveMotionStabilityVisual(results, outputpath):
    """
    Save a no-ground-truth trajectory stability visual.

    Step wise:
    1. Draw each estimated trajectory without a red reference line.
    2. Colour each trajectory by cumulative estimated path length.
    3. Plot frame-to-frame translation below the trajectory.
    4. Save one figure that supports qualitative pose stability discussion.

    Important:
    This is not ground-truth drift. It shows estimated path shape and local
    motion stability because external ground-truth camera poses are unavailable.
    """
    # Explanation: This line makes sure the required output folder exists.
    MakeFolder(Path(outputpath).expanduser().parent)
    # Explanation: This line creates an empty list for precomputed plot data.
    plotdata = []
    # Explanation: This line creates the largest cumulative distance for a shared colour scale.
    maxdistance = 0.0
    # Explanation: This line starts a loop over every pose result.
    for resultobject in results:
        # Explanation: This line converts estimated camera centers into a numeric array.
        centerarray = np.asarray(resultobject["centers"], dtype=np.float64)
        # Explanation: This line checks whether there are enough points for a trajectory.
        if centerarray.shape[0] < 2:
            # Explanation: This line skips results that cannot form a trajectory.
            continue
        # Explanation: This line converts 3D camera centers into DF-VO plan-view coordinates.
        planarray = BuildDfvoPlan(centerarray)
        # Explanation: This line computes frame-to-frame estimated translation.
        stepvalues = np.linalg.norm(centerarray[1:] - centerarray[:-1], axis=1)
        # Explanation: This line creates a cumulative path distance value for every pose.
        distancevalues = np.concatenate(([0.0], np.cumsum(stepvalues)))
        # Explanation: This line updates the largest distance value across methods.
        maxdistance = max(maxdistance, float(np.max(distancevalues)))
        # Explanation: This line stores precomputed arrays for plotting.
        plotdata.append({
            # Explanation: This line provides one value inside a multi-line Python expression.
            "result": resultobject,
            # Explanation: This line provides one value inside a multi-line Python expression.
            "plan": planarray,
            # Explanation: This line provides one value inside a multi-line Python expression.
            "distance": distancevalues,
            # Explanation: This line provides one value inside a multi-line Python expression.
            "steps": stepvalues,
        # Explanation: This line closes a multi-line Python expression.
        })
    # Explanation: This line checks whether there is anything to plot.
    if len(plotdata) == 0:
        # Explanation: This line returns early when no valid trajectory exists.
        return
    # Explanation: This line protects the colour scale from a zero maximum.
    maxdistance = max(maxdistance, 1e-6)
    # Explanation: This line creates two subplot rows for every method.
    figobject, axislist = plt.subplots(2, len(plotdata), figsize=(6 * len(plotdata), 9), squeeze=False)
    # Explanation: This line creates an empty variable for the colour-mapped scatter object.
    scatterobject = None
    # Explanation: This line starts a loop over every precomputed method plot.
    for columnindex, dataobject in enumerate(plotdata):
        # Explanation: This line selects the trajectory axis for this method.
        mapaxis = axislist[0, columnindex]
        # Explanation: This line selects the local motion axis for this method.
        timeaxis = axislist[1, columnindex]
        # Explanation: This line reads the original method result object.
        resultobject = dataobject["result"]
        # Explanation: This line reads the estimated plan trajectory.
        planarray = dataobject["plan"]
        # Explanation: This line reads cumulative path distance values.
        distancevalues = dataobject["distance"]
        # Explanation: This line reads frame-to-frame translation values.
        stepvalues = dataobject["steps"]
        # Explanation: This line reads the configured plot colour for the method.
        colorvalue = resultobject["color"] if resultobject["color"] else None
        # Explanation: This line plots the estimated trajectory as a light method-coloured line.
        mapaxis.plot(planarray[:, 0], planarray[:, 1], color=colorvalue, linewidth=1.0, alpha=0.45, label=resultobject["label"])
        # Explanation: This line draws estimated trajectory points coloured by cumulative motion.
        scatterobject = mapaxis.scatter(planarray[:, 0], planarray[:, 1], c=distancevalues, cmap="viridis", vmin=0.0, vmax=maxdistance, s=16, zorder=3)
        # Explanation: This line marks the start of the estimated trajectory.
        mapaxis.scatter(planarray[0, 0], planarray[0, 1], color="white", edgecolor="black", s=45, zorder=4, label="Start")
        # Explanation: This line marks the end of the estimated trajectory.
        mapaxis.scatter(planarray[-1, 0], planarray[-1, 1], color="black", edgecolor="white", s=45, zorder=4, label="End")
        # Explanation: This line labels the trajectory subplot horizontal axis.
        mapaxis.set_xlabel("Estimated X")
        # Explanation: This line labels the trajectory subplot vertical axis.
        mapaxis.set_ylabel("Estimated negative Z")
        # Explanation: This line sets the trajectory subplot title.
        mapaxis.set_title(f"{resultobject['label']} estimated path")
        # Explanation: This line keeps map scale equal in the trajectory subplot.
        mapaxis.axis("equal")
        # Explanation: This line adds a light grid for the trajectory subplot.
        mapaxis.grid(True, alpha=0.3)
        # Explanation: This line adds a legend for the trajectory subplot.
        mapaxis.legend(loc="best", fontsize=8)
        # Explanation: This line creates frame indexes for local motion.
        framevalues = np.arange(stepvalues.shape[0])
        # Explanation: This line plots local estimated translation over time.
        timeaxis.plot(framevalues, stepvalues, color=colorvalue, linewidth=1.3)
        # Explanation: This line fills the local translation curve for readability.
        timeaxis.fill_between(framevalues, stepvalues, color=colorvalue, alpha=0.18)
        # Explanation: This line labels the time subplot horizontal axis.
        timeaxis.set_xlabel("Frame")
        # Explanation: This line labels the time subplot vertical axis.
        timeaxis.set_ylabel("Frame-to-frame translation m")
        # Explanation: This line sets the local motion subplot title.
        timeaxis.set_title("Local motion stability")
        # Explanation: This line adds a light grid for the time subplot.
        timeaxis.grid(True, alpha=0.3)
    # Explanation: This line checks whether a colour-mapped scatter exists.
    if scatterobject is not None:
        # Explanation: This line creates a dedicated colourbar axis outside the subplots.
        coloraxis = figobject.add_axes([0.94, 0.56, 0.012, 0.30])
        # Explanation: This line adds a shared colour bar for cumulative path length.
        figobject.colorbar(scatterobject, cax=coloraxis, label="Cumulative estimated path length m")
    # Explanation: This line sets the overall figure title.
    figobject.suptitle("Estimated pose trajectory and local motion stability")
    # Explanation: This line adjusts subplot spacing while keeping room for the colourbar.
    figobject.subplots_adjust(left=0.05, right=0.92, bottom=0.08, top=0.88, wspace=0.28, hspace=0.35)
    # Explanation: This line saves the stability visual image.
    figobject.savefig(str(outputpath), dpi=180)
    # Explanation: This line closes the figure to free plotting memory.
    plt.close(figobject)


# Explanation: This line starts the RunOne function.
def RunOne(runobject, configdata, referenceposes):
    """
    Run advanced metrics for one pose experiment.

    Step wise:
    1. Load pose data.
    2. Compute local motion and spikes.
    3. Keep reference-based metrics disabled unless the config enables them.
    4. Compute ATE and RPE only as optional baseline-relative metrics.
    5. Save per-run outputs.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    outputroot = MakeFolder(configdata["output-dir"])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    runid = str(runobject["id"])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    labeltext = str(runobject.get("label", runid))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    outputdir = MakeFolder(outputroot / "poseadvanced" / runid)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posearray = LoadDfvoPoses(runobject["pose-dump"])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    centerarray = GetCenters(posearray)
    # Explanation: This line creates or updates a variable used by the metric calculation.
    localrows = ComputeLocalMotion(posearray)
    # Explanation: This line saves computed metric rows into a CSV file.
    SaveCsv(localrows, outputdir / "localmotion.csv")
    # Explanation: This line saves a line-plot visualization for a metric series.
    SaveLine([row["frame"] for row in localrows], [row["translationm"] for row in localrows], f"{labeltext} local translation", "Frame", "Translation m", outputdir / "localtranslation.png")
    # Explanation: This line saves a line-plot visualization for a metric series.
    SaveLine([row["frame"] for row in localrows], [row["rotationdeg"] for row in localrows], f"{labeltext} local rotation", "Frame", "Rotation deg", outputdir / "localrotation.png")
    # Explanation: This line saves an individual trajectory plot for one run.
    SaveTrajectory(centerarray, labeltext, outputdir / "trajectory.png")
    # Explanation: This line creates or updates a variable used by the metric calculation.
    transvalues = [row["translationm"] for row in localrows]
    # Explanation: This line creates or updates a variable used by the metric calculation.
    rotvalues = [row["rotationdeg"] for row in localrows]
    # Explanation: This line creates or updates a variable used by the metric calculation.
    posepart = configdata.get("poseadvanced", {})
    # Explanation: This line creates or updates a variable used by the metric calculation.
    spikefactor = float(posepart.get("spike-factor", 6.0))
    # Explanation: This line reads whether reference-based metrics are explicitly enabled.
    referencemetrics = bool(posepart.get("enable-reference-metrics", False))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    summaryobject = {
        # Explanation: This line provides one value inside a multi-line Python expression.
        "id": runid,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "label": labeltext,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "posecount": int(posearray.shape[0]),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "posedump": str(runobject["pose-dump"]),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "localtranslation": Summarize(transvalues),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "localrotation": Summarize(rotvalues),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "translationspikes": CountSpikes(transvalues, spikefactor),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "rotationspikes": CountSpikes(rotvalues, spikefactor),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "rawpathlengthm": PathLength(centerarray),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "referencemetricsenabled": referencemetrics,
    # Explanation: This line closes a multi-line Python expression.
    }
    # Explanation: This line creates or updates a variable used by the metric calculation.
    alignedcenters = None
    # Explanation: This line creates or updates a variable used by the metric calculation.
    alignedposes = None
    # Explanation: This line checks a condition before running the indented block below.
    if referenceposes is not None and referencemetrics:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        referencecenters = GetCenters(referenceposes)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        alignedcenters, ateerrors, scalevalue, rotationmatrix, translationvector = AlignCenters(centerarray, referencecenters)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        alignedposes = AlignPoses(posearray, scalevalue, rotationmatrix, translationvector)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        aterows = [{"frame": int(indexvalue), "ateerrorm": float(errorvalue)} for indexvalue, errorvalue in enumerate(ateerrors)]
        # Explanation: This line saves computed metric rows into a CSV file.
        SaveCsv(aterows, outputdir / "ate.csv")
        # Explanation: This line saves a line-plot visualization for a metric series.
        SaveLine([row["frame"] for row in aterows], [row["ateerrorm"] for row in aterows], f"{labeltext} ATE", "Frame", "ATE m", outputdir / "ate.png")
        # Explanation: This line creates or updates a variable used by the metric calculation.
        paircount = min(alignedposes.shape[0], referenceposes.shape[0])
        # Explanation: This line creates or updates a variable used by the metric calculation.
        intervals = posepart.get("rpe-intervals", [1, 5, 10, 20])
        # Explanation: This line creates or updates a variable used by the metric calculation.
        rperows = ComputeRpe(alignedposes[:paircount], referenceposes[:paircount], intervals)
        # Explanation: This line saves computed metric rows into a CSV file.
        SaveCsv(rperows, outputdir / "rpe.csv")
        # Explanation: This line creates or updates a variable used by the metric calculation.
        refcenters = referencecenters[:paircount]
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["ate"] = Summarize(ateerrors)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["alignment"] = {
            # Explanation: This line provides one value inside a multi-line Python expression.
            "paircount": int(paircount),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "scale": float(scalevalue),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translation": translationvector.tolist(),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotation": rotationmatrix.tolist(),
        # Explanation: This line closes a multi-line Python expression.
        }
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["alignedpathlengthm"] = PathLength(alignedcenters)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["referencepathlengthm"] = PathLength(refcenters)
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["pathlengtherrorm"] = abs(summaryobject["alignedpathlengthm"] - summaryobject["referencepathlengthm"])
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["finaldrifterm"] = float(np.linalg.norm(alignedcenters[-1] - refcenters[-1]))
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject["rpe"] = rperows
    # Explanation: This line checks whether reference-based metrics are disabled.
    if not referencemetrics:
        # Explanation: This line removes a stale ATE table from older reference-based runs.
        RemoveFile(outputdir / "ate.csv")
        # Explanation: This line removes a stale ATE plot from older reference-based runs.
        RemoveFile(outputdir / "ate.png")
        # Explanation: This line removes a stale RPE table from older reference-based runs.
        RemoveFile(outputdir / "rpe.csv")
    # Explanation: This line saves computed summary data into a JSON file.
    SaveJson(summaryobject, outputdir / "summary.json")
    # Explanation: This line sends the computed value back to the function caller.
    return {
        # Explanation: This line provides one value inside a multi-line Python expression.
        "summary": summaryobject,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "localrows": localrows,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "centers": centerarray,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "alignedcenters": alignedcenters,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "color": str(runobject.get("color", "")),
        # Explanation: This line provides one value inside a multi-line Python expression.
        "label": labeltext,
        # Explanation: This line provides one value inside a multi-line Python expression.
        "id": runid,
    # Explanation: This line closes a multi-line Python expression.
    }


# Explanation: This line starts the BuildComparison function.
def BuildComparison(results, configdata, referenceposes):
    """
    Build comparative outputs for multiple runs.

    Step wise:
    1. Save one summary table.
    2. Save a normalized DF-VO plan-view overlay with configured colours.
    3. Save no-ground-truth motion stability visuals.
    4. Remove stale reference-drift images from older runs.
    5. Overlay local motion curves.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    outputroot = MakeFolder(configdata["output-dir"])
    # Explanation: This line creates or updates a variable used by the metric calculation.
    outputdir = MakeFolder(outputroot / "poseadvanced" / "comparison")
    # Explanation: This line creates or updates a variable used by the metric calculation.
    tablerows = []
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for resultobject in results:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        summaryobject = resultobject["summary"]
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        tablerows.append({
            # Explanation: This line provides one value inside a multi-line Python expression.
            "id": summaryobject["id"],
            # Explanation: This line provides one value inside a multi-line Python expression.
            "label": summaryobject["label"],
            # Explanation: This line provides one value inside a multi-line Python expression.
            "posecount": summaryobject["posecount"],
            # Explanation: This line provides one value inside a multi-line Python expression.
            "localtranslationrmsem": summaryobject["localtranslation"].get("rmse", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "localrotationrmsedeg": summaryobject["localrotation"].get("rmse", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "translationspikecount": summaryobject["translationspikes"].get("count", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rotationspikecount": summaryobject["rotationspikes"].get("count", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "rawpathlengthm": summaryobject.get("rawpathlengthm", ""),
            # Explanation: This line provides one value inside a multi-line Python expression.
            "referencemetricsenabled": summaryobject.get("referencemetricsenabled", False),
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        })
    # Explanation: This line saves computed metric rows into a CSV file.
    SaveCsv(tablerows, outputdir / "summarytable.csv")
    # Explanation: This line saves computed summary data into a JSON file.
    SaveJson({"runs": [resultobject["summary"] for resultobject in results]}, outputdir / "summary.json")
    # Explanation: This line saves the final combined DF-VO plan-view trajectory comparison.
    SaveDfvoPlanOverlay(results, outputdir / "trajectoryoverlay.png")
    # Explanation: This line removes the stale reference-based drift image from older runs.
    RemoveFile(outputdir / "trajectorydriftmain.png")
    # Explanation: This line saves the main no-ground-truth stability comparison.
    SaveMotionStabilityVisual(results, outputdir / "trajectorystabilitymain.png")
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for valuename, ylabel, filename, titletext in [
        # Explanation: This line provides one value inside a multi-line Python expression.
        ("translationm", "Translation m", "localtranslationoverlay.png", "Local translation comparison"),
        # Explanation: This line provides one value inside a multi-line Python expression.
        ("rotationdeg", "Rotation deg", "localrotationoverlay.png", "Local rotation comparison"),
    # Explanation: This line is part of the pose metric calculation or plotting workflow.
    ]:
        # Explanation: This line creates a new Matplotlib figure for a plot.
        plt.figure(figsize=(10, 4))
        # Explanation: This line starts a loop that repeats the indented block for each item.
        for resultobject in results:
            # Explanation: This line creates or updates a variable used by the metric calculation.
            colorvalue = resultobject["color"] if resultobject["color"] else None
            # Explanation: This line creates or updates a variable used by the metric calculation.
            rows = resultobject["localrows"]
            # Explanation: This line draws a trajectory or metric curve on the current plot.
            plt.plot([row["frame"] for row in rows], [row[valuename] for row in rows], linewidth=1, label=resultobject["label"], color=colorvalue)
        # Explanation: This line labels the horizontal axis of the plot.
        plt.xlabel("Frame")
        # Explanation: This line labels the vertical axis of the plot.
        plt.ylabel(ylabel)
        # Explanation: This line sets the title of the plot.
        plt.title(titletext)
        # Explanation: This line adds a grid so the plot is easier to read.
        plt.grid(True, alpha=0.3)
        # Explanation: This line adds the legend that identifies each run.
        plt.legend()
        # Explanation: This line adjusts spacing so labels and titles fit cleanly.
        plt.tight_layout()
        # Explanation: This line saves the current plot image to disk.
        plt.savefig(str(outputdir / filename), dpi=180)
        # Explanation: This line closes the figure to free plotting memory.
        plt.close()


# Explanation: This line starts the GetConfigPath function.
def GetConfigPath():
    """
    Pick the config path from the command line.

    Step wise:
    1. Use the first command line argument if present.
    2. Otherwise use seq06poseadv.yml beside this script.
    """
    # Explanation: This line checks a condition before running the indented block below.
    if len(sys.argv) > 1:
        # Explanation: This line sends the computed value back to the function caller.
        return sys.argv[1]
    # Explanation: This line sends the computed value back to the function caller.
    return str(Path(__file__).resolve().parent / "configs" / "seq06poseadv.yml")


# Explanation: This line starts the Main function.
def Main():
    """
    Main execution function.

    Step wise:
    1. Load config.
    2. Load optional reference only when reference metrics are enabled.
    3. Run every configured pose experiment.
    4. Build comparison when multiple experiments exist.
    """
    # Explanation: This line creates or updates a variable used by the metric calculation.
    configdata = LoadConfig(GetConfigPath())
    # Explanation: This line reads the advanced pose settings from the config.
    posepart = configdata.get("poseadvanced", {})
    # Explanation: This line checks whether reference-based metrics are explicitly enabled.
    referencemetrics = bool(posepart.get("enable-reference-metrics", False))
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referencepath = configdata.get("paths", {}).get("reference-transforms-json", "")
    # Explanation: This line creates or updates a variable used by the metric calculation.
    referenceposes = LoadReference(referencepath) if referencemetrics else None
    # Explanation: This line creates or updates a variable used by the metric calculation.
    runlist = configdata.get("pose-runs", [])
    # Explanation: This line checks a condition before running the indented block below.
    if len(runlist) == 0:
        # Explanation: This line creates or updates a variable used by the metric calculation.
        posepath = configdata.get("paths", {}).get("dfvo-pose-dump", "")
        # Explanation: This line creates or updates a variable used by the metric calculation.
        runlist = [{"id": "single", "label": "Single pose run", "pose-dump": posepath, "color": "blue"}]
    # Explanation: This line creates or updates a variable used by the metric calculation.
    results = []
    # Explanation: This line starts a loop that repeats the indented block for each item.
    for runobject in runlist:
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        results.append(RunOne(runobject, configdata, referenceposes))
    # Explanation: This line checks a condition before running the indented block below.
    if len(results) > 1:
        # Explanation: This line is part of the pose metric calculation or plotting workflow.
        BuildComparison(results, configdata, referenceposes)
    # Explanation: This line prints the final status message for the user.
    print(f"Advanced pose metrics complete: {Path(configdata['output-dir']) / 'poseadvanced'}")


# Explanation: This line is part of the pose metric calculation or plotting workflow.
Main()
