"""
Run Foundation Stereo on one already-rectified global-shutter sequence.

The script reads matching stereo images, checks that their configured order
produces positive left-minus-right disparity, predicts disparity, converts it
to metric depth with the calibrated focal length and baseline, and saves only
the files needed by DF-VO, TSDF fusion, and later evaluation.

The model reference image is important.  For the current recorded dataset the
folder named Right must be supplied as modelleft and the folder named Left must
be supplied as modelright.  The generated depth therefore aligns with images
from the recorded Right folder.  The automatic order check stops the run if
this relationship is accidentally reversed.
"""

import argparse  # argparse reads the required --config command-line option.
import csv  # csv writes one simple row of measurements for every frame.
import os  # os provides path, file, and directory operations.
import sys  # sys lets this script add Foundation Stereo to the import path.
import time  # time measures the inference duration of each stereo pair.
from glob import glob  # glob collects image files using a path pattern.

import cv2  # cv2 provides feature matching and image writing.
import imageio.v2 as imageio  # imageio reads and writes images without display windows.
import numpy as np  # numpy stores disparity, depth, masks, and calibration matrices.
import torch  # torch runs the Foundation Stereo neural network.
from omegaconf import OmegaConf  # OmegaConf reads the YAML experiment configuration.


# CODEDIR is the absolute folder containing this runner.
CODEDIR = os.path.dirname(os.path.realpath(__file__))

# FOUNDATIONDIR is the root folder of the local Foundation Stereo code.
FOUNDATIONDIR = os.path.dirname(CODEDIR)

# Add the model root so its existing core and Utils modules can be imported.
sys.path.insert(0, FOUNDATIONDIR)

# FoundationStereo is the pretrained stereo disparity model.
from core.foundation_stereo import FoundationStereo

# InputPadder pads dimensions to values accepted by the network.
from core.utils.utils import InputPadder

# vis_disparity converts numeric disparity into a readable colour image.
from Utils import vis_disparity


def PairMatch(leftdir, rightdir):
    """Return sorted image names that exist in both configured folders."""

    # Collect only normal files from the model-left folder.
    leftfiles = {
        os.path.basename(path)
        for path in glob(os.path.join(leftdir, "*"))
        if os.path.isfile(path)
    }

    # Collect only normal files from the model-right folder.
    rightfiles = {
        os.path.basename(path)
        for path in glob(os.path.join(rightdir, "*"))
        if os.path.isfile(path)
    }

    # Keep filenames present in both folders and sort them into frame order.
    common = sorted(leftfiles & rightfiles)

    # Stop with a direct error when the folders do not contain matching frames.
    if not common:
        raise RuntimeError("No matching model-left and model-right filenames were found.")

    # Return the synchronized stereo filenames.
    return common


def LoadConfig(configpath):
    """Load and return one Foundation Stereo YAML configuration."""

    # The configuration must exist before any large model is loaded.
    if not os.path.isfile(configpath):
        raise RuntimeError(f"Configuration file does not exist: {configpath}")

    # OmegaConf converts the YAML file into attribute-style configuration data.
    return OmegaConf.load(configpath)


def LoadModel(ckptpath, device, vitsize=None, maxdisp=None):
    """Create Foundation Stereo, load its checkpoint, and prepare inference."""

    # The model checkpoint must exist before model construction starts.
    if not os.path.isfile(ckptpath):
        raise RuntimeError(f"Foundation Stereo checkpoint does not exist: {ckptpath}")

    # The checkpoint folder contains the architecture settings used in training.
    modelconfigpath = os.path.join(os.path.dirname(ckptpath), "cfg.yaml")

    # Read the architecture settings supplied with the pretrained checkpoint.
    modelconfig = OmegaConf.load(modelconfigpath)

    # Apply the selected Vision Transformer size when one is provided.
    if vitsize is not None:
        modelconfig["vit_size"] = str(vitsize)

    # Supply the expected default only when the checkpoint config omits it.
    elif "vit_size" not in modelconfig:
        modelconfig["vit_size"] = "vitl"

    # Limit the model disparity search to the range required by this camera.
    if maxdisp is not None:
        modelconfig["max_disp"] = int(maxdisp)

    # Build the neural network from the final architecture settings.
    model = FoundationStereo(modelconfig)

    # Load checkpoint tensors into CPU memory first for portable deserialization.
    checkpoint = torch.load(ckptpath, map_location="cpu")

    # Copy the saved trained parameters into the model.
    model.load_state_dict(checkpoint["model"])

    # Move the complete model to the selected GPU or CPU device.
    model.to(device)

    # Evaluation mode disables training-only behaviour such as dropout updates.
    model.eval()

    # Return the ready-to-run model.
    return model


def RgbCheck(image):
    """Return a three-channel RGB image accepted by Foundation Stereo."""

    # A grayscale image has only height and width dimensions.
    if image.ndim == 2:
        # Repeat its single channel three times to create RGB data.
        image = np.repeat(image[:, :, None], 3, axis=2)

    # Drop an alpha channel when a four-channel image is supplied.
    if image.ndim == 3 and image.shape[2] > 3:
        # Foundation Stereo requires exactly three image channels.
        image = image[:, :, :3]

    # Reject malformed images before tensor conversion.
    if image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f"Expected a three-channel image, received shape {image.shape}.")

    # Return the normalized image layout.
    return image


def RectPara(calibnpz, imagewidth, imageheight):
    """Calculate rectified intrinsics and metric stereo baseline."""

    # The calibration archive must exist before it can be loaded.
    if not os.path.isfile(calibnpz):
        raise RuntimeError(f"Stereo calibration file does not exist: {calibnpz}")

    # Load the camera matrices, distortion, rotation, and translation.
    data = np.load(calibnpz)

    # K1 is the original intrinsic matrix of calibration camera one.
    k1 = data["K1"]

    # D1 contains lens distortion coefficients for calibration camera one.
    d1 = data["D1"]

    # K2 is the original intrinsic matrix of calibration camera two.
    k2 = data["K2"]

    # D2 contains lens distortion coefficients for calibration camera two.
    d2 = data["D2"]

    # R is the calibrated rotation between the two physical cameras.
    rotation = data["R"]

    # T is their calibrated translation in meters.
    translation = data["T"]

    # Read the width used when stereo calibration was calculated.
    calibwidth = int(data["image_width"])

    # Read the height used when stereo calibration was calculated.
    calibheight = int(data["image_height"])

    # Recalculate the projection matrices used by the saved rectified images.
    rectified = cv2.stereoRectify(
        k1,
        d1,
        k2,
        d2,
        (calibwidth, calibheight),
        rotation,
        translation,
        alpha=0,
    )

    # P1 is the rectified projection matrix for the first calibration camera.
    p1 = rectified[2]

    # Its upper-left 3x3 block is the common zero-disparity rectified intrinsic matrix.
    krect = p1[:3, :3].copy()

    # Calculate horizontal scale when inference resolution differs from calibration.
    xscale = imagewidth / float(calibwidth)

    # Calculate vertical scale when inference resolution differs from calibration.
    yscale = imageheight / float(calibheight)

    # Scale horizontal focal length into the inference pixel grid.
    krect[0, 0] *= xscale

    # Scale vertical focal length into the inference pixel grid.
    krect[1, 1] *= yscale

    # Scale the horizontal principal point into the inference pixel grid.
    krect[0, 2] *= xscale

    # Scale the vertical principal point into the inference pixel grid.
    krect[1, 2] *= yscale

    # The Euclidean length of T is the physical camera baseline in meters.
    baselinem = float(np.linalg.norm(translation))

    # Return the image intrinsics and physical baseline used by metric depth.
    return krect, baselinem


def MeasureOrder(leftpath, rightpath, verticaltolerance):
    """Measure signed sparse disparity for one configured stereo pair."""

    # Read the model-left image as grayscale for feature detection.
    leftgray = cv2.imread(leftpath, cv2.IMREAD_GRAYSCALE)

    # Read the model-right image as grayscale for feature detection.
    rightgray = cv2.imread(rightpath, cv2.IMREAD_GRAYSCALE)

    # Return no measurements when either image cannot be read.
    if leftgray is None or rightgray is None:
        return []

    # SIFT finds stable image points and gives each point a local descriptor.
    detector = cv2.SIFT_create(nfeatures=3000)

    # Detect model-left keypoints and descriptors.
    leftpoints, leftdescriptors = detector.detectAndCompute(leftgray, None)

    # Detect model-right keypoints and descriptors.
    rightpoints, rightdescriptors = detector.detectAndCompute(rightgray, None)

    # A pair cannot be checked when either image has no descriptors.
    if leftdescriptors is None or rightdescriptors is None:
        return []

    # A brute-force matcher compares each descriptor with its nearest candidates.
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    # Request the two nearest right-image matches for each left descriptor.
    candidates = matcher.knnMatch(leftdescriptors, rightdescriptors, k=2)

    # Store signed horizontal displacements that also satisfy rectified geometry.
    disparities = []

    # Examine each best and second-best candidate pair.
    for candidate in candidates:
        # Lowe's ratio test requires two available candidate matches.
        if len(candidate) < 2:
            continue

        # best is the nearest descriptor and second is the next nearest.
        best, second = candidate

        # Reject ambiguous matches whose best descriptor is not clearly better.
        if best.distance >= 0.75 * second.distance:
            continue

        # Read the matched model-left pixel coordinates.
        leftx, lefty = leftpoints[best.queryIdx].pt

        # Read the matched model-right pixel coordinates.
        rightx, righty = rightpoints[best.trainIdx].pt

        # Rectified corresponding points should lie on nearly the same row.
        if abs(lefty - righty) > float(verticaltolerance):
            continue

        # Foundation Stereo expects disparity to be model-left x minus model-right x.
        disparities.append(float(leftx - rightx))

    # Return all accepted signed sparse disparities for this pair.
    return disparities


def CheckOrder(names, leftdir, rightdir, samplecount, minmatches, minpositive, verticaltolerance):
    """Stop early unless the configured image order gives positive disparity."""

    # Limit the requested number of checks to the number of available pairs.
    count = max(1, min(int(samplecount), len(names)))

    # Select evenly spaced frames so the check covers the sequence.
    indexes = np.linspace(0, len(names) - 1, count, dtype=int)

    # Store matches gathered across all selected frames.
    disparities = []

    # Measure sparse disparity on every selected pair.
    for index in indexes:
        # Read the filename at the selected sequence position.
        name = names[int(index)]

        # Build the model-left image path.
        leftpath = os.path.join(leftdir, name)

        # Build the model-right image path.
        rightpath = os.path.join(rightdir, name)

        # Add valid signed disparities from this pair to the sequence check.
        disparities.extend(MeasureOrder(leftpath, rightpath, verticaltolerance))

    # The order decision is not reliable without enough feature correspondences.
    if len(disparities) < int(minmatches):
        raise RuntimeError(
            f"Stereo order check found only {len(disparities)} reliable matches; "
            f"at least {int(minmatches)} are required."
        )

    # Convert the Python list into a numeric array.
    values = np.asarray(disparities, dtype=np.float32)

    # Median signed disparity shows the main horizontal image displacement.
    median = float(np.median(values))

    # Positive ratio shows how consistently model-left x is greater than model-right x.
    positiveratio = float(np.mean(values > 0.0))

    # Print evidence used for the order decision.
    print("Order check matches          :", len(values))

    # Print the central signed disparity in pixels.
    print("Order check median disparity :", f"{median:.4f} px")

    # Print the percentage of accepted matches with positive disparity.
    print("Order check positive ratio   :", f"{100.0 * positiveratio:.2f}%")

    # A non-positive median means the stereo inputs are reversed for this model.
    if median <= 0.0 or positiveratio < float(minpositive):
        raise RuntimeError(
            "Configured model-left/model-right order is incorrect. "
            "Foundation Stereo requires positive model-left minus model-right disparity."
        )

    # Return the two measurements for the run summary.
    return median, positiveratio


def DispDepth(disparity, fx, baselinem):
    """Convert positive disparity pixels into metric depth."""

    # Create an empty depth map with the same image size.
    depth = np.zeros_like(disparity, dtype=np.float32)

    # Only finite positive disparity can produce valid forward depth.
    valid = np.isfinite(disparity) & (disparity > 0.0)

    # Apply Z equals focal length times baseline divided by disparity.
    depth[valid] = float(fx) * float(baselinem) / disparity[valid]

    # Return depth in meters.
    return depth


def FilterDepth(depth, mindepth, maxdepth):
    """Remove invalid depth and values outside the selected indoor range."""

    # Copy the input so filtering does not change another stored array.
    clean = np.asarray(depth, dtype=np.float32).copy()

    # Begin with finite positive metric depth.
    valid = np.isfinite(clean) & (clean > 0.0)

    # Apply the configured near limit when supplied.
    if mindepth is not None:
        valid &= clean >= float(mindepth)

    # Apply the configured far limit when supplied.
    if maxdepth is not None:
        valid &= clean <= float(maxdepth)

    # Zero is the common invalid-depth value used by DF-VO and Open3D.
    clean[~valid] = 0.0

    # Return the filtered metric depth and its valid-pixel mask.
    return clean, valid


def DispVis(vispath, disparity):
    """Save a colour disparity image for quick visual inspection."""

    # Replace invalid values with zero before colour conversion.
    clean = np.where(np.isfinite(disparity) & (disparity > 0.0), disparity, 0.0)

    # Convert numeric disparity into Foundation Stereo's colour visualization.
    visual = vis_disparity(clean)

    # Convert RGB visualization into OpenCV BGR order and write it.
    cv2.imwrite(vispath, visual[:, :, ::-1])


def SaveDfvoIntrinsics(path, krect):
    """Save rectified intrinsics in the four-value format read by DF-VO."""

    # Read horizontal focal length.
    fx = float(krect[0, 0])

    # Read vertical focal length.
    fy = float(krect[1, 1])

    # Read horizontal principal point.
    cx = float(krect[0, 2])

    # Read vertical principal point.
    cy = float(krect[1, 2])

    # Create the parent folder when the path contains one.
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Open the text file in replacement mode.
    with open(path, "w", encoding="utf-8") as file:
        # Write one line in the exact fx fy cx cy order expected by the dataset.
        file.write(f"{fx} {fy} {cx} {cy}\n")


def BuildFolders(cfg):
    """Create and return only the configured Foundation Stereo output folders."""

    # Read the experiment root folder.
    outdir = str(cfg.output.outdir)

    # Create the experiment root if it does not exist.
    os.makedirs(outdir, exist_ok=True)

    # Place metric float depth maps in depthnpy.
    depthnpydir = os.path.join(outdir, str(cfg.output.get("depthnpyfolder", "depthnpy")))

    # Place millimetre uint16 depth maps in depthpng.
    depthpngdir = os.path.join(outdir, str(cfg.output.get("depthpngfolder", "depthpng")))

    # Place raw positive disparity arrays in disparitynpy.
    disparitynpydir = os.path.join(outdir, str(cfg.output.get("disparitynpyfolder", "disparitynpy")))

    # Place readable colour disparity maps in disparityvis.
    disparityvisdir = os.path.join(outdir, str(cfg.output.get("disparityvisfolder", "disparityvis")))

    # Place final depth-validity masks in validmask.
    validmaskdir = os.path.join(outdir, str(cfg.output.get("validmaskfolder", "validmask")))

    # Always create float depth because DF-VO and TSDF use this folder.
    os.makedirs(depthnpydir, exist_ok=True)

    # Create optional PNG depth output when requested.
    if bool(cfg.output.get("savedepthpng", True)):
        os.makedirs(depthpngdir, exist_ok=True)

    # Create optional disparity array output when requested.
    if bool(cfg.output.get("savedisparity", True)):
        os.makedirs(disparitynpydir, exist_ok=True)

    # Create optional disparity visualization output when requested.
    if bool(cfg.output.get("savevis", True)):
        os.makedirs(disparityvisdir, exist_ok=True)

    # Create optional validity-mask output when requested.
    if bool(cfg.output.get("savemask", True)):
        os.makedirs(validmaskdir, exist_ok=True)

    # Return all resolved output paths in one dictionary.
    return {
        "outdir": outdir,
        "depthnpy": depthnpydir,
        "depthpng": depthpngdir,
        "disparitynpy": disparitynpydir,
        "disparityvis": disparityvisdir,
        "validmask": validmaskdir,
    }


def FrameMeasurements(name, disparity, depth, valid, seconds):
    """Create one flat dictionary of useful per-frame depth measurements."""

    # Keep finite positive predicted disparities for descriptive statistics.
    validdisparity = disparity[np.isfinite(disparity) & (disparity > 0.0)]

    # Keep final filtered metric depth for descriptive statistics.
    validdepth = depth[valid]

    # Return values that can be written directly into a CSV row.
    return {
        "frame": name,
        "validratio": float(np.mean(valid)),
        "mediandisparitypx": float(np.median(validdisparity)) if validdisparity.size else 0.0,
        "mediandepthm": float(np.median(validdepth)) if validdepth.size else 0.0,
        "depthp95m": float(np.percentile(validdepth, 95)) if validdepth.size else 0.0,
        "seconds": float(seconds),
    }


def SaveSummary(path, values):
    """Save the main run settings and final aggregate measurements."""

    # Open the summary text file in replacement mode.
    with open(path, "w", encoding="utf-8") as file:
        # Write each key and value on one readable line.
        for key, value in values.items():
            file.write(f"{key}: {value}\n")


def Main():
    """Run configuration checks, stereo inference, metric depth export, and logs."""

    # Create the command-line parser.
    parser = argparse.ArgumentParser(description="Run Foundation Stereo on a rectified sequence.")

    # Require one YAML file containing all paths and inference settings.
    parser.add_argument("--config", required=True, type=str)

    # Read the supplied command-line values.
    arguments = parser.parse_args()

    # Load the experiment configuration.
    cfg = LoadConfig(arguments.config)

    # modelleft is the reference image folder used by disparity and output depth.
    leftdir = str(cfg.input.modelleft)

    # modelright is the second image folder searched along each rectified row.
    rightdir = str(cfg.input.modelright)

    # calibnpz contains the stereo calibration and physical baseline.
    calibnpz = str(cfg.input.calibnpz)

    # Check both stereo source folders before doing any model work.
    if not os.path.isdir(leftdir) or not os.path.isdir(rightdir):
        raise RuntimeError(f"Stereo source folder is missing: {leftdir} or {rightdir}")

    # Match the two folders by filename.
    names = PairMatch(leftdir, rightdir)

    # Read the first reference image to establish the inference dimensions.
    sample = RgbCheck(imageio.imread(os.path.join(leftdir, names[0])))

    # H is image height and W is image width.
    height, width = sample.shape[:2]

    # Calculate the matching rectified intrinsics and physical baseline.
    krect, baselinem = RectPara(calibnpz, width, height)

    # fx is the pixel focal length used by metric stereo depth.
    fx = float(krect[0, 0])

    # Run the signed-disparity preflight check when enabled.
    if bool(cfg.input.get("checkorder", True)):
        # Check evenly spaced pairs before loading the 3.3 GB neural checkpoint.
        ordermedian, orderpositive = CheckOrder(
            names,
            leftdir,
            rightdir,
            int(cfg.input.get("orderchecksamples", 5)),
            int(cfg.input.get("orderminmatches", 30)),
            float(cfg.input.get("orderminpositive", 0.80)),
            float(cfg.input.get("verticaltolerance", 2.0)),
        )

    # Use neutral summary values only when the check was explicitly disabled.
    else:
        ordermedian, orderpositive = 0.0, 0.0

    # Create the clean output structure after the input contract passes.
    folders = BuildFolders(cfg)

    # Resolve the DF-VO intrinsics path inside the experiment root by default.
    intrinsicsfile = str(
        cfg.output.get("intrinsicsfile", os.path.join(folders["outdir"], "Intrinsics.txt"))
    )

    # Save intrinsics used for this exact output image resolution.
    SaveDfvoIntrinsics(intrinsicsfile, krect)

    # Require a GPU by default because this large model is not practical on CPU.
    requirecuda = bool(cfg.model.get("requirecuda", True))

    # Stop with a direct instruction when a required CUDA device is unavailable.
    if requirecuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this configuration, but no CUDA device is available.")

    # Select the first CUDA GPU when available, otherwise use CPU if explicitly allowed.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Make the selected CUDA device active for this process.
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # Read the pretrained checkpoint path.
    ckptpath = str(cfg.model.ckpt)

    # Read the number of recurrent disparity refinement steps.
    validiters = int(cfg.model.get("validiters", 32))

    # Read the selected Vision Transformer backbone size.
    vitsize = str(cfg.model.get("vitsize", "vitl"))

    # Read the maximum disparity search range in pixels.
    maxdisp = int(cfg.model.get("maxdisp", 96))

    # Build and load Foundation Stereo only after all cheap checks pass.
    model = LoadModel(ckptpath, device, vitsize, maxdisp)

    # Read the accepted near depth in meters.
    mindepth = cfg.output.get("mindepth", 0.4)

    # Read the accepted far depth in meters.
    maxdepth = cfg.output.get("maxdepth", 6.0)

    # Read optional output controls once before the frame loop.
    savedepthpng = bool(cfg.output.get("savedepthpng", True))

    # Read whether raw positive disparity arrays should be saved.
    savedisparity = bool(cfg.output.get("savedisparity", True))

    # Read whether colour disparity visualization should be saved.
    savevis = bool(cfg.output.get("savevis", True))

    # Read whether final valid-depth masks should be saved.
    savemask = bool(cfg.output.get("savemask", True))

    # Print the validated run contract before expensive processing starts.
    print("Pairs found                   :", len(names))

    # Print the reference image size.
    print("Reference image size          :", (width, height))

    # Print the exact folder to which generated depth is aligned.
    print("Depth reference folder        :", leftdir)

    # Print the rectified focal length used by depth conversion.
    print("Rectified focal length        :", f"{fx:.6f} px")

    # Print the calibrated metric baseline.
    print("Stereo baseline               :", f"{baselinem:.8f} m")

    # Print the configured disparity search range.
    print("Maximum disparity             :", f"{maxdisp} px")

    # Print the final accepted depth interval.
    print("Depth interval                :", (mindepth, maxdepth))

    # Print the selected compute device.
    print("Inference device              :", device)

    # Print the experiment output root.
    print("Output folder                 :", folders["outdir"])

    # Hold one measurement dictionary per processed frame.
    rows = []

    # Record total wall time for the full sequence.
    runstart = time.perf_counter()

    # Disable autograd because this process performs inference only.
    with torch.inference_mode():
        # Process all synchronized stereo pairs in frame order.
        for index, name in enumerate(names, start=1):
            # Start this frame's inference timer.
            framestart = time.perf_counter()

            # Read the model reference image.
            leftimage = RgbCheck(imageio.imread(os.path.join(leftdir, name)))

            # Read the paired search image.
            rightimage = RgbCheck(imageio.imread(os.path.join(rightdir, name)))

            # Both images must match the calibrated sample resolution.
            if leftimage.shape[:2] != (height, width) or rightimage.shape[:2] != (height, width):
                raise RuntimeError(f"Stereo image size mismatch at frame {name}.")

            # Convert the model-left NumPy image into NCHW float tensor layout.
            lefttensor = torch.as_tensor(leftimage).to(device).float()[None].permute(0, 3, 1, 2)

            # Convert the model-right NumPy image into the same tensor layout.
            righttensor = torch.as_tensor(rightimage).to(device).float()[None].permute(0, 3, 1, 2)

            # Pad image dimensions to multiples accepted by the neural network.
            padder = InputPadder(lefttensor.shape, divis_by=32, force_square=False)

            # Apply identical padding to both stereo tensors.
            lefttensor, righttensor = padder.pad(lefttensor, righttensor)

            # Mixed precision reduces GPU memory and inference time where supported.
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                # Predict disparity measured from model-left pixels to model-right pixels.
                disparitytensor = model.forward(
                    lefttensor.contiguous(),
                    righttensor.contiguous(),
                    iters=validiters,
                    test_mode=True,
                )

            # Remove padding and return the prediction to its original image size.
            disparitytensor = padder.unpad(disparitytensor.float())

            # Move disparity to CPU and reshape it into one height-by-width array.
            disparity = disparitytensor.detach().cpu().numpy().reshape(height, width)

            # Build x coordinates for checking whether a matched right pixel stays in bounds.
            xcoordinates = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width))

            # Right-image correspondence follows xright equals xleft minus disparity.
            rightcoordinates = xcoordinates - disparity

            # Keep only finite positive disparities whose corresponding pixel remains in the image.
            disparityvalid = (
                np.isfinite(disparity)
                & (disparity > 0.0)
                & (rightcoordinates >= 0.0)
                & (rightcoordinates < float(width))
            )

            # Replace rejected disparity with zero for stable storage and conversion.
            disparity = np.where(disparityvalid, disparity, 0.0).astype(np.float32)

            # Convert the geometrically valid disparity map into metric depth.
            depth = DispDepth(disparity, fx, baselinem)

            # Apply the configured indoor depth interval.
            depth, valid = FilterDepth(depth, mindepth, maxdepth)

            # Remove disparity wherever final depth was rejected.
            disparity = np.where(valid, disparity, 0.0).astype(np.float32)

            # Remove the image extension to create matching output filenames.
            stem = os.path.splitext(name)[0]

            # Save float32 metric depth used by DF-VO and TSDF.
            np.save(os.path.join(folders["depthnpy"], f"{stem}.npy"), depth)

            # Save a portable millimetre depth PNG when requested.
            if savedepthpng:
                # Convert meters to clipped uint16 millimetres.
                depthmillimeters = np.clip(depth * 1000.0, 0.0, 65535.0).astype(np.uint16)

                # Write the depth PNG with the same frame stem.
                imageio.imwrite(os.path.join(folders["depthpng"], f"{stem}.png"), depthmillimeters)

            # Save raw float32 disparity for later stereo quality metrics.
            if savedisparity:
                np.save(os.path.join(folders["disparitynpy"], f"{stem}.npy"), disparity)

            # Save a human-readable disparity image when requested.
            if savevis:
                DispVis(os.path.join(folders["disparityvis"], f"{stem}.png"), disparity)

            # Save final validity as black invalid and white valid pixels.
            if savemask:
                maskimage = valid.astype(np.uint8) * 255
                imageio.imwrite(os.path.join(folders["validmask"], f"{stem}.png"), maskimage)

            # Measure elapsed processing time for this pair.
            frameseconds = time.perf_counter() - framestart

            # Add this frame's measurements to the CSV rows.
            rows.append(FrameMeasurements(name, disparity, depth, valid, frameseconds))

            # Print progress together with useful depth coverage.
            print(
                f"[{index}/{len(names)}] {name} "
                f"valid={100.0 * rows[-1]['validratio']:.2f}% "
                f"median={rows[-1]['mediandepthm']:.3f} m "
                f"time={frameseconds:.3f} s"
            )

    # Calculate total sequence processing time.
    runseconds = time.perf_counter() - runstart

    # Build the path of the per-frame metric table.
    statspath = os.path.join(folders["outdir"], "framestats.csv")

    # Open the CSV in replacement mode so every clean run has one consistent table.
    with open(statspath, "w", newline="", encoding="utf-8") as file:
        # Define the fixed column order used by later evaluation.
        fieldnames = [
            "frame",
            "validratio",
            "mediandisparitypx",
            "mediandepthm",
            "depthp95m",
            "seconds",
        ]

        # Create a dictionary-based CSV writer.
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        # Write the column names first.
        writer.writeheader()

        # Write one measurement row for every frame.
        writer.writerows(rows)

    # Convert valid-ratio measurements into one array for aggregate reporting.
    validratios = np.asarray([row["validratio"] for row in rows], dtype=np.float64)

    # Convert frame times into one array for aggregate reporting.
    frametimes = np.asarray([row["seconds"] for row in rows], dtype=np.float64)

    # Store the main run facts in a short readable summary file.
    SaveSummary(
        os.path.join(folders["outdir"], "runsummary.txt"),
        {
            "frames": len(rows),
            "width": width,
            "height": height,
            "modelleft": leftdir,
            "modelright": rightdir,
            "depthreference": leftdir,
            "fxpixels": fx,
            "baselinemeters": baselinem,
            "ordermediandisparitypixels": ordermedian,
            "orderpositiveratio": orderpositive,
            "mindepthmeters": mindepth,
            "maxdepthmeters": maxdepth,
            "medianvalidratio": float(np.median(validratios)),
            "medianframeseconds": float(np.median(frametimes)),
            "totalseconds": runseconds,
            "checkpoint": ckptpath,
        },
    )

    # Print the final output locations and elapsed time.
    print("Saved metric depth            :", folders["depthnpy"])

    # Print the per-frame measurements table path.
    print("Saved frame measurements      :", statspath)

    # Print the total runtime in minutes.
    print("Total runtime                 :", f"{runseconds / 60.0:.2f} minutes")

    # Confirm successful completion.
    print("Foundation Stereo inference completed.")


# Run Main only when this file is executed directly.
if __name__ == "__main__":
    Main()
