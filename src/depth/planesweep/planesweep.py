import cv2  # cv2 is used for grayscale conversion, remapping, and box filtering.
import numpy as np  # numpy is used for matrices, arrays, masks, and pose math.


class PlaneSweep:
    # PlaneSweep is a multi-view depth estimator using known camera poses.
    def __init__(self, zmin, zmax, nplanes=64, patchsize=5, aggregate="median", usezncc=False):
        # __init__ runs when a PlaneSweep object is created.
        self.zmin = float(zmin)
        # zmin is the nearest depth plane in meters.

        self.zmax = float(zmax)
        # zmax is the farthest depth plane in meters.

        self.nplanes = int(nplanes)
        # nplanes is the number of depth hypotheses tested per pixel.

        self.patchsize = int(patchsize)
        # patchsize is the local matching window size.

        self.aggregate = str(aggregate)
        # aggregate controls how costs from multiple source views are combined.

        self.usezncc = bool(usezncc)
        # usezncc selects ZNCC cost instead of SAD cost.

        if self.zmin <= 0.0 or self.zmax <= self.zmin:
            # Depth planes must be positive and ordered.
            raise ValueError("Invalid PlaneSweep depth range.")

        if self.nplanes < 2:
            # Confidence needs at least best and second-best planes.
            raise ValueError("nplanes must be at least 2.")

        if self.patchsize < 1 or self.patchsize % 2 == 0:
            # Patch size must be odd so every patch has a center pixel.
            raise ValueError("patchsize must be an odd integer >= 1.")

        if self.aggregate not in ["median", "mean", "min"]:
            # Restrict aggregation names to supported methods.
            raise ValueError("aggregate must be median, mean, or min.")


    def CheckGray(self, image, name="image"):
        # CheckGray converts color input to grayscale and validates image shape.
        if image is None:
            # None means image loading failed.
            raise ValueError(f"{name} is None.")

        if image.ndim == 2:
            # A 2D image is already grayscale.
            return image

        if image.ndim == 3 and image.shape[2] == 3:
            # A 3-channel image is converted from BGR to grayscale.
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        raise ValueError(f"{name} must be HxW or HxWx3. Got {image.shape}.")
        # Any other shape is unsupported.


    def MakeRays(self, height, width, k):
        # MakeRays creates one camera ray direction for each reference pixel.
        kinv = np.linalg.inv(k).astype(np.float32)
        # np.linalg.inv computes K inverse.

        xs, ys = np.meshgrid(np.arange(width), np.arange(height))
        # meshgrid creates coordinate images:
        # xs[y,x] is x column, ys[y,x] is y row.

        ones = np.ones_like(xs)
        # ones creates the homogeneous third coordinate.

        pixels = np.stack([xs, ys, ones], axis=-1).astype(np.float32)
        # stack builds [x,y,1] for every pixel.

        rays = pixels @ kinv.T
        # @ is matrix multiplication.
        # K inverse maps pixel coordinates back to camera rays.

        return rays
        # rays has shape HxWx3.


    def MakeDepthPlanes(self):
        # MakeDepthPlanes samples inverse depth, which gives more detail near the camera.
        inv_near = 1.0 / self.zmin
        # Near objects have larger inverse depth.

        inv_far = 1.0 / self.zmax
        # Far objects have smaller inverse depth.

        inv_values = np.linspace(inv_near, inv_far, self.nplanes, dtype=np.float32)
        # linspace creates evenly spaced inverse-depth hypotheses.

        depth_values = 1.0 / np.maximum(inv_values, 1e-8)
        # Convert inverse depth back to metric depth.

        return depth_values.astype(np.float32)
        # Return depth plane list.


    def RelativeTransform(self, twc_ref, twc_src):
        # RelativeTransform returns transform from reference camera to source camera.
        t_cw_src = np.linalg.inv(twc_src)
        # Twc is camera-to-world, so inverse is world-to-camera.

        t_src_ref = t_cw_src @ twc_ref
        # A point moves ref camera -> world -> source camera.

        return t_src_ref.astype(np.float32)
        # Return a float32 4x4 matrix.


    def Project(self, points, k):
        # Project maps 3D camera points into pixel coordinates.
        x = points[..., 0]
        # X coordinate for each point.

        y = points[..., 1]
        # Y coordinate for each point.

        z = points[..., 2]
        # Z coordinate is camera depth.

        zsafe = np.maximum(z, 1e-6)
        # zsafe avoids division by zero.

        fx = k[0, 0]
        # Focal length in x.

        fy = k[1, 1]
        # Focal length in y.

        cx = k[0, 2]
        # Principal point x.

        cy = k[1, 2]
        # Principal point y.

        u = fx * (x / zsafe) + cx
        # Pinhole projection x pixel.

        v = fy * (y / zsafe) + cy
        # Pinhole projection y pixel.

        return u.astype(np.float32), v.astype(np.float32), z
        # Return pixel maps and original Z depth.


    def SADCost(self, ref, warped, valid):
        # SADCost computes Sum of Absolute Differences over a local patch.
        diff = cv2.absdiff(ref.astype(np.float32), warped.astype(np.float32))
        # absdiff gives absolute pixel difference.

        diff[~valid] = 255.0
        # Invalid warped pixels get high cost.

        cost = cv2.boxFilter(diff, ddepth=-1, ksize=(self.patchsize, self.patchsize), normalize=False)
        # boxFilter sums local patch differences when normalize=False.

        cost[~valid] = 1e9
        # Keep invalid projections extremely expensive.

        return cost.astype(np.float32)
        # Return float32 cost image.


    def ZNCCCost(self, ref, warped, valid):
        # ZNCCCost computes zero-mean normalized cross-correlation cost.
        ref = ref.astype(np.float32)
        # Convert reference image to float.

        warped = warped.astype(np.float32)
        # Convert warped source image to float.

        kernel = (self.patchsize, self.patchsize)
        # kernel defines the local patch size.

        mean_ref = cv2.boxFilter(ref, ddepth=-1, ksize=kernel, normalize=True)
        # Local mean of reference patch.

        mean_warp = cv2.boxFilter(warped, ddepth=-1, ksize=kernel, normalize=True)
        # Local mean of warped patch.

        ref_zero = ref - mean_ref
        # Remove local brightness offset from reference.

        warp_zero = warped - mean_warp
        # Remove local brightness offset from source.

        var_ref = cv2.boxFilter(ref_zero * ref_zero, ddepth=-1, ksize=kernel, normalize=True)
        # Local variance of reference patch.

        var_warp = cv2.boxFilter(warp_zero * warp_zero, ddepth=-1, ksize=kernel, normalize=True)
        # Local variance of warped patch.

        cov = cv2.boxFilter(ref_zero * warp_zero, ddepth=-1, ksize=kernel, normalize=True)
        # Local covariance between patches.

        denom = np.sqrt(np.maximum(var_ref * var_warp, 0.0)) + 1e-6
        # Denominator normalizes covariance into correlation.

        zncc = cov / denom
        # ZNCC similarity is high when local patterns match.

        cost = 1.0 - zncc
        # Convert similarity into cost, where lower is better.

        low_texture = (var_ref < 1e-6) | (var_warp < 1e-6)
        # Textureless areas are unreliable.

        cost[low_texture] = 1.0
        # Give textureless pixels neutral cost.

        cost[~valid] = 1e9
        # Invalid projections get very high cost.

        return np.nan_to_num(cost, nan=1e9, posinf=1e9, neginf=1e9).astype(np.float32)
        # Replace invalid numeric values and return float32.


    def EstimateDepth(self, refimg, srcimgs, k, twc_ref, twc_srcs):
        # EstimateDepth computes one depth map for the reference image.
        if len(srcimgs) == 0:
            # At least one source view is needed for plane sweep.
            raise ValueError("PlaneSweep needs at least one source image.")

        if len(srcimgs) != len(twc_srcs):
            # Every source image must have a matching source pose.
            raise ValueError("srcimgs and twc_srcs must have same length.")

        ref = self.CheckGray(refimg, "refimg").astype(np.float32)
        # Convert reference to grayscale float.

        sources = [self.CheckGray(img, f"srcimg{idx}").astype(np.float32) for idx, img in enumerate(srcimgs)]
        # Convert every source image to grayscale float.

        height, width = ref.shape[:2]
        # Extract image resolution.

        k = np.asarray(k, dtype=np.float32)
        # Ensure intrinsic matrix is float32.

        twc_ref = np.asarray(twc_ref, dtype=np.float32)
        # Ensure reference pose is float32.

        twc_srcs = [np.asarray(pose, dtype=np.float32) for pose in twc_srcs]
        # Ensure all source poses are float32.

        rays = self.MakeRays(height, width, k)
        # Precompute ray direction for every reference pixel.

        depth_planes = self.MakeDepthPlanes()
        # Build candidate depth values.

        all_costs = []
        # This list stores one cost volume per source view.

        for src, twc_src in zip(sources, twc_srcs):
            # Loop through source images and source poses together.
            t_src_ref = self.RelativeTransform(twc_ref, twc_src)
            # Transform from reference camera to source camera.

            rotation = t_src_ref[:3, :3]
            # Extract 3x3 relative rotation.

            translation = t_src_ref[:3, 3]
            # Extract 3D relative translation.

            source_cost = np.empty((len(depth_planes), height, width), dtype=np.float32)
            # Allocate one cost image per depth plane.

            for plane_index, depth in enumerate(depth_planes):
                # Loop over every depth hypothesis.
                points_ref = rays * float(depth)
                # Back-project every reference pixel to 3D at this depth.

                points_src = (points_ref @ rotation.T) + translation
                # Transform 3D points into the source camera frame.

                u, v, z = self.Project(points_src, k)
                # Project transformed points into source image pixels.

                valid = (z > 1e-6) & (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
                # A valid projection must be in front of camera and inside image bounds.

                warped = cv2.remap(
                    src,
                    u,
                    v,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                # remap samples source image at projected coordinates into reference view.

                if self.usezncc:
                    # Use ZNCC if enabled.
                    source_cost[plane_index] = self.ZNCCCost(ref, warped, valid)
                else:
                    # Otherwise use simpler SAD cost.
                    source_cost[plane_index] = self.SADCost(ref, warped, valid)

            all_costs.append(source_cost)
            # Store this source view cost volume.

        stacked = np.stack(all_costs, axis=0)
        # Shape is source_count x plane_count x H x W.

        if self.aggregate == "median":
            # Median is robust to one bad source view.
            cost_volume = np.median(stacked, axis=0)
        elif self.aggregate == "mean":
            # Mean uses all source views equally.
            cost_volume = np.mean(stacked, axis=0)
        else:
            # Min keeps the best matching source view.
            cost_volume = np.min(stacked, axis=0)

        best_index = np.argmin(cost_volume, axis=0)
        # argmin chooses the lowest-cost depth plane per pixel.

        depth = depth_planes[best_index].astype(np.float32)
        # Convert best plane indices into metric depth values.

        sorted_cost = np.partition(cost_volume, kth=1, axis=0)
        # partition gives smallest and second-smallest costs.

        best_cost = sorted_cost[0]
        # Best matching cost.

        second_cost = sorted_cost[1]
        # Second best matching cost.

        conf = (second_cost - best_cost) / (second_cost + 1e-6)
        # Confidence is high when best cost is clearly better than second best.

        conf = np.clip(conf, 0.0, 1.0).astype(np.float32)
        # Keep confidence in [0,1].

        invalid = best_cost > 1e8
        # Pixels invalid for all planes still have huge cost.

        depth[invalid] = 0.0
        # Set invalid depth to 0.

        conf[invalid] = 0.0
        # Set invalid confidence to 0.

        return depth, conf
        # Return metric depth and confidence maps.
