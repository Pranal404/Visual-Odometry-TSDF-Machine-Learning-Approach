"""
Depth metrics.

This file computes frame-level and sequence-level depth statistics.
It can also compare a depth method against a reference depth folder.

Python syntax notes:
- Boolean masks select only pixels that satisfy a condition.
- `np.mean` computes the average of an array.
- `continue` skips to the next loop iteration.
"""

# This line imports Path for filesystem paths.
from pathlib import Path

# This line imports NumPy for numerical depth metrics.
import numpy as np

# This line imports shared helper functions.
from commonmetrics import ListImages, MatchByStem, MakeDir, ReadDepth, SaveCsv, SaveJson, SaveLinePlot, SummarizeRows


# This function computes valid depth metrics for one depth image.
def ComputeDepthStats(depthImage, minDepth, maxDepth):
    # This line creates a boolean mask for finite depth values.
    finiteMask = np.isfinite(depthImage)
    # This line creates a boolean mask for configured valid depth range.
    validMask = finiteMask & (depthImage >= minDepth) & (depthImage <= maxDepth)
    # This line counts all pixels.
    totalPixels = int(depthImage.size)
    # This line counts valid pixels.
    validPixels = int(np.count_nonzero(validMask))
    # This line computes valid ratio.
    validRatio = float(validPixels / max(totalPixels, 1))
    # This line handles images with no valid depth.
    if validPixels == 0:
        # This line returns empty statistics when no depth is usable.
        return validRatio, "", "", "", ""
    # This line extracts only valid depth values.
    validDepth = depthImage[validMask]
    # This line computes mean depth.
    meanDepth = float(np.mean(validDepth))
    # This line computes median depth.
    medianDepth = float(np.median(validDepth))
    # This line computes minimum valid depth.
    minValue = float(np.min(validDepth))
    # This line computes maximum valid depth.
    maxValue = float(np.max(validDepth))
    # This line returns all depth statistics.
    return validRatio, meanDepth, medianDepth, minValue, maxValue


# This function computes error between predicted depth and reference depth.
def ComputeDepthError(depthImage, referenceImage, minDepth, maxDepth):
    # This line creates a mask for valid predicted depth.
    depthMask = np.isfinite(depthImage) & (depthImage >= minDepth) & (depthImage <= maxDepth)
    # This line creates a mask for valid reference depth.
    referenceMask = np.isfinite(referenceImage) & (referenceImage >= minDepth) & (referenceImage <= maxDepth)
    # This line keeps only pixels valid in both images.
    validMask = depthMask & referenceMask
    # This line returns empty values when there are no comparable pixels.
    if np.count_nonzero(validMask) == 0:
        # This line returns blank values for missing comparison.
        return "", "", ""
    # This line extracts predicted depth values.
    depthValues = depthImage[validMask]
    # This line extracts reference depth values.
    referenceValues = referenceImage[validMask]
    # This line computes absolute error.
    absoluteError = np.abs(depthValues - referenceValues)
    # This line computes mean absolute error in metres.
    maeValue = float(np.mean(absoluteError))
    # This line computes root mean squared error in metres.
    rmseValue = float(np.sqrt(np.mean((depthValues - referenceValues) ** 2)))
    # This line computes absolute relative error.
    absrelValue = float(np.mean(absoluteError / np.maximum(referenceValues, 1e-6)))
    # This line returns depth error values.
    return maeValue, rmseValue, absrelValue


# This function runs depth metrics and writes outputs.
def RunDepthMetrics(configData):
    # This line creates the depth output folder.
    outputDir = MakeDir(Path(configData["output-dir"]) / "depth")
    # This line reads the configured depth folder.
    depthDir = configData["paths"]["depth-dir"]
    # This line reads the optional reference depth folder.
    referenceDir = configData["paths"].get("reference-depth-dir", "")
    # This line reads the depth scale such as 1000 for millimetres.
    depthScale = float(configData["depth"].get("scale", 1000.0))
    # This line reads the minimum valid depth.
    minDepth = float(configData["depth"].get("min-depth", 0.1))
    # This line reads the maximum valid depth.
    maxDepth = float(configData["depth"].get("max-depth", 10.0))
    # This line reads the frame sampling step.
    sampleStep = int(configData["depth"].get("sample-step", 1))
    # This line lists all depth files.
    depthList = ListImages(depthDir)
    # This line samples depth files to reduce runtime if requested.
    depthList = depthList[::sampleStep]
    # This line lists reference depth files when a folder is configured.
    referenceList = ListImages(referenceDir) if str(referenceDir).strip() != "" else []
    # This line matches depth and reference files by filename stem.
    referenceMap = {referencePath.stem: referencePath for referencePath in referenceList}
    # This line creates an empty row list for depth metrics.
    rowList = []
    # This loop evaluates each depth file.
    for frameIndex, depthPath in enumerate(depthList):
        # This line reads the depth image in metres.
        depthImage = ReadDepth(depthPath, depthScale)
        # This line computes basic valid-depth statistics.
        validRatio, meanDepth, medianDepth, minValue, maxValue = ComputeDepthStats(depthImage, minDepth, maxDepth)
        # This line creates blank error values by default.
        maeValue, rmseValue, absrelValue = "", "", ""
        # This line checks whether a matching reference depth exists.
        if depthPath.stem in referenceMap:
            # This line reads the matching reference depth image.
            referenceImage = ReadDepth(referenceMap[depthPath.stem], depthScale)
            # This line computes depth error against reference.
            maeValue, rmseValue, absrelValue = ComputeDepthError(depthImage, referenceImage, minDepth, maxDepth)
        # This line stores one row of depth metrics.
        rowList.append({
            "index": frameIndex,
            "file": depthPath.name,
            "validratio": validRatio,
            "meandepth": meanDepth,
            "mediandepth": medianDepth,
            "mindepth": minValue,
            "maxdepth": maxValue,
            "maem": maeValue,
            "rmsem": rmseValue,
            "absrel": absrelValue,
        })
    # This line saves all depth metrics to CSV.
    SaveCsv(rowList, outputDir / "depth_metrics.csv")
    # This line saves valid-depth ratio over frames.
    SaveLinePlot([row["index"] for row in rowList], [row["validratio"] for row in rowList], "Depth Valid Ratio", "Frame", "Valid Ratio", outputDir / "valid_depth_ratio.png")
    # This line saves mean depth over frames.
    SaveLinePlot([row["index"] for row in rowList], [0.0 if row["meandepth"] == "" else row["meandepth"] for row in rowList], "Mean Depth", "Frame", "Depth (m)", outputDir / "mean_depth.png")
    # This line creates the summary object.
    summaryObject = {
        "framecount": len(rowList),
        "validratio": SummarizeRows(rowList, "validratio"),
        "maem": SummarizeRows(rowList, "maem"),
        "rmsem": SummarizeRows(rowList, "rmsem"),
        "absrel": SummarizeRows(rowList, "absrel"),
    }
    # This line saves the summary as JSON.
    SaveJson(summaryObject, outputDir / "depth_summary.json")
    # This line returns the summary to the master runner.
    return summaryObject

