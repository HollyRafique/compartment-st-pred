"""Register native H&E and GeoMx slide regions on a common physical grid."""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import openslide
import tifffile
import yaml
import zarr
from skimage.color import rgb2hed
from xml.etree import ElementTree


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def rectangle(path, feature_id=None):
    annotation = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(annotation, dict) and annotation.get("type") == "FeatureCollection":
        annotation = annotation["features"]
    if isinstance(annotation, list):
        if feature_id is not None:
            annotation = [feature for feature in annotation if feature.get("id") == feature_id]
        if len(annotation) != 1:
            raise ValueError(f"Expected one matching polygon in {path} (feature ID: {feature_id})")
        annotation = annotation[0]
    points = np.asarray(annotation["geometry"]["coordinates"][0])
    return [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]


def physical_size(ome):
    pixels = next(iter(ElementTree.fromstring(ome).findall(".//{*}Pixels")))
    units = {"µm": 1, "μm": 1, "nm": 0.001, "mm": 1000}
    return tuple(float(pixels.attrib[f"PhysicalSize{axis}"]) *
                 units[pixels.get(f"PhysicalSize{axis}Unit", "µm")] for axis in "XY")


def read_grid(bounds, spacing, mpp, limit):
    x0, y0, x1, y1 = bounds
    width, height = np.ceil((np.asarray([x1 - x0, y1 - y0]) * mpp) / spacing).astype(int)
    if min(width, height) < 16 or width * height > limit:
        raise ValueError(f"Working grid {width} x {height} is outside pixel budget")
    native_from_grid = np.eye(3)
    native_from_grid[:2, :2] = np.diag(spacing / np.asarray(mpp))
    native_from_grid[:2, 2] = [x0, y0]
    return (int(width), int(height)), native_from_grid


def validate_bounds(bounds, dimensions):
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= dimensions[0] and 0 <= y0 < y1 <= dimensions[1]):
        raise ValueError(f"Selection {bounds} outside image {dimensions}")


def sample_grid(image, size, scale, offset):
    matrix = np.column_stack((np.diag(scale), offset))
    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def limit_read(width, height, limit):
    if width * height > limit or max(width, height) >= 32767:
        raise ValueError(f"Native read {width} x {height} exceeds budget; use a coarser grid")


def read_he(path, bounds, spacing, limit, read_limit):
    with openslide.OpenSlide(str(path)) as slide:
        validate_bounds(bounds, slide.dimensions)
        mpp = tuple(float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy")
        size, grid = read_grid(bounds, spacing, mpp, limit)
        level = slide.get_best_level_for_downsample(spacing / max(mpp))
        down = slide.level_downsamples[level]
        x0, y0, x1, y1 = bounds
        width, height = (math.ceil((x1 - x0) / down), math.ceil((y1 - y0) / down))
        limit_read(width, height, read_limit)
        image = np.asarray(slide.read_region((x0, y0), level, (width, height)).convert("RGB"))
    return sample_grid(image, size, np.diag(grid)[:2] / down, (0, 0)), grid


def read_if(path, bounds, channel, spacing, limit, read_limit):
    with tifffile.TiffFile(path) as slide:
        series = slide.series[0]
        if series.axes != "CYX":
            raise ValueError(f"Expected CYX in {path}, found {series.axes}")
        validate_bounds(bounds, series.shape[:0:-1])
        if not 0 <= channel < series.shape[0]:
            raise ValueError(f"Invalid IF channel {channel}")
        mpp = physical_size(slide.ome_metadata)
        size, grid = read_grid(bounds, spacing, mpp, limit)
        downs = [np.asarray(series.shape[:0:-1]) / level.shape[:0:-1] for level in series.levels]
        level = max((i for i, down in enumerate(downs) if np.all(down * mpp <= spacing)),
                    default=0)
        down = downs[level]
        start = np.floor(np.asarray(bounds[:2]) / down).astype(int)
        stop = np.ceil(np.asarray(bounds[2:]) / down).astype(int)
        limit_read(*(stop - start), read_limit)
        store = series.aszarr()
        try:
            root = zarr.open(store, mode="r")
            array = root[str(level)] if len(series.levels) > 1 else root
            image = array[channel, start[1]:stop[1], start[0]:stop[0]]
        finally:
            store.close()
    return sample_grid(image, size, np.diag(grid)[:2] / down,
                       np.asarray(bounds[:2]) / down - start), grid


def structural_images(he, fl, spacing):
    hematoxylin = rgb2hed(he)[..., 0].astype(np.float32)
    he_mask = (he.min(axis=2) < 225) & ((he.max(axis=2) - he.min(axis=2)) > 12)
    fl = fl.astype(np.float32)
    high = np.percentile(fl, 99.5)
    if high <= 0:
        high = fl.max()
    if high <= 0:
        raise ValueError("IF region has no signal")
    fl8 = np.uint8(np.clip(fl / high, 0, 1) * 255)
    threshold, _ = cv2.threshold(fl8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if_mask = fl8 > max(2, threshold * 0.20)
    output = []
    for image, mask in ((hematoxylin, he_mask), (fl, if_mask)):
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if mask.sum() < 100:
            raise ValueError("Too little tissue signal")
        low, high = np.percentile(image[mask > 0], (5, 99))
        normalized = np.clip((image - low) / max(high - low, 1e-8), 0, 1)
        output.append((cv2.GaussianBlur((normalized * mask).astype(np.float32), (0, 0),
                                       max(0.6, 12 / spacing)), mask))
    return output


def homogeneous(matrix):
    return np.vstack((matrix, [0, 0, 1]))


def warp(image, matrix, shape, interpolation=cv2.INTER_LINEAR):
    return cv2.warpAffine(image, matrix[:2], shape[::-1], flags=interpolation)


def score(moved, moved_mask, fixed, fixed_mask):
    shared = (moved_mask > 0) & (fixed_mask > 0)
    count = shared.sum()
    if count < 100:
        return -1.0, 0.0, 0.0
    overlap = 2 * count / (moved_mask.sum() + fixed_mask.sum())
    coverage = count / fixed_mask.sum()
    a, b = moved[shared], fixed[shared]
    a, b = a - a.mean(), b - b.mean()
    corr = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))
    return float(overlap), corr, float(coverage)


def evaluate(moving, fixed, matrix):
    image, mask = moving
    target, target_mask = fixed
    return score(warp(image, matrix, target.shape),
                 warp(mask, matrix, target.shape, cv2.INTER_NEAREST), target, target_mask)


def quality(metrics):
    overlap, corr, _ = metrics
    return 0.55 * overlap + 0.45 * corr


def read_landmarks(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = ("he_x", "he_y", "if_x", "if_y")
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"Expected {','.join(columns)} in {path}")
        points = np.asarray([[float(row[key] or "nan") for key in columns] for row in reader])
    if not points.size or not np.isfinite(points).all():
        raise ValueError(f"Expected finite landmark pairs in {path}")
    return points


def landmark_similarity(points, he_grid, if_grid, he_bounds, if_bounds, mode):
    """Fit a proper rotation and translation, optionally with uniform scale."""
    working = []
    for coords, grid, bounds in ((points[:, :2], he_grid, he_bounds),
                                 (points[:, 2:], if_grid, if_bounds)):
        if np.any(coords < bounds[:2]) or np.any(coords >= bounds[2:]):
            raise ValueError("Fit landmarks must be within the native H&E and IF selections")
        working.append((coords - grid[:2, 2]) / np.diag(grid)[:2])
    source, target = working
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    if len(points) < 3 or min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("Use at least three non-collinear fitting landmarks in each image")
    u, _, vt = np.linalg.svd(b.T @ a)
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    factor = 1.0 if mode == "fixed" else np.sum((a @ rotation.T) * b) / np.sum(a * a)
    if factor <= 0:
        raise ValueError("Landmark fit produced a non-positive scale")
    linear = factor * rotation
    return homogeneous(np.column_stack((linear, target.mean(axis=0) - linear @ source.mean(axis=0))))


def landmark_errors(points, native, if_grid, inverse=None):
    """Evaluate independent point pairs supplied as level-0 pixel coordinates."""
    predicted = points[:, :2] @ native[:2, :2].T + native[:2, 2]
    if inverse is not None:
        working = (predicted - if_grid[:2, 2]) / np.diag(if_grid)[:2]
        height, width = inverse.shape[:2]
        if np.any(working < 0) or np.any(working > [width - 1, height - 1]):
            return None
        shift = cv2.remap(inverse, working.astype(np.float32)[None, :, :],
                          None, cv2.INTER_LINEAR)[0]
        predicted += shift * np.diag(if_grid)[:2]
    return predicted - points[:, 2:]


def centroid(mask):
    moments = cv2.moments(mask, binaryImage=True)
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def matches(moving, fixed):
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015)
    kp1, des1 = sift.detectAndCompute(np.uint8(moving[0] * 255), moving[1])
    kp2, des2 = sift.detectAndCompute(np.uint8(fixed[0] * 255), fixed[1])
    if des1 is None or des2 is None or min(len(des1), len(des2)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher()

    def ratio(a, b):
        return {p.queryIdx: p.trainIdx for p, q in matcher.knnMatch(a, b, k=2)
                if p.distance < 0.78 * q.distance}

    forward, backward = ratio(des1, des2), ratio(des2, des1)
    pairs = [(kp1[i].pt, kp2[j].pt) for i, j in forward.items() if backward.get(j) == i]
    if not pairs:
        return np.empty((0, 2)), np.empty((0, 2))
    return tuple(np.ascontiguousarray(points)
                 for points in np.asarray(pairs, dtype=np.float32).transpose(1, 0, 2))


def global_fit(moving, fixed, cfg, scales=(1.0,)):
    source, target = centroid(moving[1]), centroid(fixed[1])
    candidates = []
    for scale in scales:
        for angle in range(0, 360, cfg["angle_step_degrees"]):
            matrix = cv2.getRotationMatrix2D(source, angle, scale)
            matrix[:, 2] += np.subtract(target, source)
            name = "rotation" if scale == 1 else f"scaled_rotation_{scale:g}"
            candidates.append((name, homogeneous(matrix)))
    source_pts, target_pts = matches(moving, fixed)
    if len(source_pts) >= 6:
        extent = np.ptp(cv2.findNonZero(fixed[1]).reshape(-1, 2), axis=0)
        for name, estimator in (("similarity", cv2.estimateAffinePartial2D),
                                ("affine", cv2.estimateAffine2D)):
            fit, inliers = estimator(source_pts, target_pts, ransacReprojThreshold=4)
            if fit is None or inliers.sum() < 6:
                continue
            support = target_pts[inliers.ravel().astype(bool)]
            scales = np.linalg.svd(fit[:, :2], compute_uv=False)
            if (np.all(np.ptp(support, axis=0) >= 0.20 * extent)
                    and np.linalg.det(fit[:, :2]) > 0
                    and np.all((scales >= 0.8) & (scales <= 1.25))):
                candidates.append((name, homogeneous(fit)))

    def rank(items):
        scored = [(evaluate(moving, fixed, matrix), name, matrix) for name, matrix in items]
        return sorted(scored, reverse=True,
                      key=lambda item: (item[0][2] >= cfg["min_if_coverage"], quality(item[0])))

    initial = rank(candidates)
    refined = []
    for _, name, matrix in initial[:3]:
        moved = warp(moving[0], matrix, fixed[0].shape)
        try:
            _, pull = cv2.findTransformECC(fixed[0], moved, np.eye(2, 3, dtype=np.float32),
                                           cv2.MOTION_EUCLIDEAN,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5))
            refined.append((name + "_ecc", np.linalg.inv(homogeneous(pull)) @ matrix))
        except cv2.error:
            continue
    ranked = rank(candidates + refined)
    best = ranked[0]
    corners = np.array([[0, 0, 1], [0, moving[0].shape[0], 1],
                        [moving[0].shape[1], 0, 1]])
    ambiguous = any(other[0][2] >= cfg["min_if_coverage"]
                    and quality(best[0]) - quality(other[0]) < cfg["ambiguity_margin"]
                    and np.max(np.linalg.norm(corners @ (best[2] - other[2]).T, axis=1)) > 12
                    for other in ranked[1:])
    return (*best, ambiguous)


def local_refine(moving, fixed, matrix, cfg, device):
    """Estimate a smooth IF-grid pullback and check its inverse and Jacobian."""
    import torch
    import torch.nn.functional as functional

    target, target_mask = fixed
    moved = warp(moving[0], matrix, target.shape)
    moved_mask = warp(moving[1], matrix, target.shape, cv2.INTER_NEAREST)
    height, width = target.shape
    ys, xs = np.mgrid[:height, :width].astype(np.float32)
    base = np.stack((xs, ys), axis=-1)
    norm = torch.tensor([2 / (width - 1), 2 / (height - 1)], device=device)
    grid = torch.as_tensor(base, device=device)
    source = torch.as_tensor(moved, device=device)[None, None]
    reference = torch.as_tensor(target, device=device)
    valid = torch.as_tensor((moved_mask > 0) & (target_mask > 0), device=device)
    spacing = cfg["control_spacing_pixels"]
    control = torch.zeros((1, 2, max(4, math.ceil(height / spacing)),
                           max(4, math.ceil(width / spacing))), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([control], lr=0.3)

    def field():
        return functional.interpolate(control, size=(height, width), mode="bicubic",
                                      align_corners=True)[0].permute(1, 2, 0)

    for _ in range(cfg["iterations"]):
        optimizer.zero_grad()
        displacement = field()
        viewed = functional.grid_sample(source, ((grid + displacement) * norm - 1)[None],
                                        align_corners=True)[0, 0]
        residual = (viewed - reference)[valid]
        smooth = (control.diff(dim=2).square().mean() + control.diff(dim=3).square().mean())
        loss = torch.sqrt(residual.square() + 0.01 ** 2).mean() + cfg["smoothness"] * smooth
        loss.backward()
        optimizer.step()

    pull = field().detach().cpu().numpy()
    dx_dy, dx_dx = np.gradient(pull[..., 0])
    dy_dy, dy_dx = np.gradient(pull[..., 1])
    jacobian = (1 + dx_dx) * (1 + dy_dy) - dx_dy * dy_dx
    if (not np.isfinite(pull).all() or jacobian.min() < cfg["min_jacobian"]
            or jacobian.max() > cfg["max_jacobian"]
            or np.linalg.norm(pull, axis=2).max() > cfg["max_displacement_pixels"]):
        return None, "deformation bounds exceeded"

    def resample(image, coordinates, interpolation=cv2.INTER_LINEAR):
        return cv2.remap(image, coordinates, None, interpolation, borderMode=cv2.BORDER_REPLICATE)

    inverse = np.zeros_like(pull)
    for _ in range(30):
        inverse = -resample(pull, base + inverse)
    roundtrip = inverse + resample(pull, base + inverse)
    reverse_roundtrip = pull + resample(inverse, base + pull)
    if max(np.linalg.norm(error, axis=2).max() for error in (roundtrip, reverse_roundtrip)) > 0.5:
        return None, "forward/inverse disagreement"
    coordinates = base + pull
    refined = resample(moved, coordinates)
    refined_mask = cv2.remap(moved_mask, coordinates, None, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT)
    metrics = score(refined, refined_mask, target, target_mask)
    baseline = score(moved, moved_mask, target, target_mask)
    if (metrics[2] < baseline[2] - 0.02
            or quality(metrics) < quality(baseline) + cfg["min_score_gain"]):
        return None, "insufficient improvement"
    return (pull, inverse), "candidate retained for review"


def save_overlay(path, moving, fixed, affine, pull=None):
    moved = warp(moving[0], affine, fixed[0].shape)
    mask = warp(moving[1], affine, fixed[0].shape, cv2.INTER_NEAREST)
    if pull is not None:
        ys, xs = np.mgrid[:mask.shape[0], :mask.shape[1]].astype(np.float32)
        coords = np.stack((xs, ys), axis=-1) + pull
        moved = cv2.remap(moved, coords, None, cv2.INTER_LINEAR)
        mask = cv2.remap(mask, coords, None, cv2.INTER_NEAREST)
    overlay = np.uint8(np.clip(np.stack((moved, fixed[0], moved), axis=2), 0, 1) * 255)
    if not cv2.imwrite(str(path), overlay):
        raise OSError(f"Cannot write {path}")
    if not cv2.imwrite(str(path.with_name(path.stem + "_overlap.png")),
                       255 * ((mask > 0) & (fixed[1] > 0)).astype(np.uint8)):
        raise OSError(f"Cannot write overlap for {path}")


def inspect_pair(pair, root):
    he_path, if_path = (root / pair[key] for key in ("he", "if"))
    bounds = rectangle(root / pair["he_selection"], pair.get("he_feature_id"))
    with openslide.OpenSlide(str(he_path)) as slide:
        validate_bounds(bounds, slide.dimensions)
        print(f"  H&E {slide.dimensions} selection {bounds}")
    with tifffile.TiffFile(if_path) as slide:
        series = slide.series[0]
        print(f"  IF {series.axes} {series.shape}, {len(series.levels)} levels,"
              f" {physical_size(slide.ome_metadata)} µm/px")
        if pair.get("if_bounds") is not None:
            validate_bounds(pair["if_bounds"], series.shape[:0:-1])
        if pair.get("if_candidate_bounds") is not None:
            validate_bounds(pair["if_candidate_bounds"], series.shape[:0:-1])
        if pair.get("if_channel") is not None and (
                series.axes != "CYX" or not 0 <= pair["if_channel"] < series.shape[0]):
            raise ValueError(f"Invalid channel for IF axes {series.axes}")
    return he_path, if_path, bounds


def run_pair(pair, root, output, cfg, device):
    he_path, if_path, he_bounds = inspect_pair(pair, root)
    scale = cfg["global_spacing_um"]
    limit = cfg["max_grid_pixels"]
    read_limit = cfg["max_read_pixels"]
    if_bounds = pair["if_bounds"]
    with openslide.OpenSlide(str(he_path)) as slide:
        he_mpp = tuple(float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy")
    with tifffile.TiffFile(if_path) as slide:
        if_mpp = physical_size(slide.ome_metadata)
    areas = [np.prod((np.asarray(bounds[2:]) - bounds[:2]) * mpp)
             for bounds, mpp in ((he_bounds, he_mpp), (if_bounds, if_mpp))]
    minimum_spacing = math.sqrt(max(areas) / (limit * 0.98))
    scale = max(scale, minimum_spacing)

    def read_pair(spacing):
        he, he_grid = read_he(he_path, he_bounds, spacing, limit, read_limit)
        fl, if_grid = read_if(if_path, if_bounds, pair["if_channel"], spacing, limit, read_limit)
        return structural_images(he, fl, spacing), he_grid, if_grid

    (moving, fixed), he_grid, if_grid = read_pair(scale)
    scales = pair.get("global_scale_candidates", [1.0])
    if not scales or any(not math.isfinite(value) or value <= 0 for value in scales):
        raise ValueError("global_scale_candidates must contain positive finite values")
    manual = pair.get("fit_landmarks")
    if manual:
        fit_points = read_landmarks(root / manual)
        mode = pair["landmark_scale"]
        affine = landmark_similarity(fit_points, he_grid, if_grid, he_bounds, if_bounds, mode)
        metrics, method, ambiguous = evaluate(moving, fixed, affine), f"landmark_{mode}", None
    else:
        metrics, method, affine, ambiguous = global_fit(moving, fixed, cfg, scales)
    native = if_grid @ affine @ np.linalg.inv(he_grid)
    inverse_native = np.linalg.inv(native)
    if not np.allclose(inverse_native @ native, np.eye(3), atol=1e-8):
        raise ValueError("Native affine coordinate round trip failed")
    save_overlay(output / "global.png", moving, fixed, affine)
    result = {
        "status": "review", "method": method, "ambiguous": ambiguous,
        "dice": metrics[0], "correlation": metrics[1], "if_coverage": metrics[2],
        "he_native_to_if_native": native.tolist(),
        "if_native_to_he_native": inverse_native.tolist(),
        "coordinate_order": "x, y in native level-0 pixels",
        "he_bounds": he_bounds, "if_bounds": if_bounds,
        "biobank_id": pair.get("biobank_id"), "if_channel": pair["if_channel"],
        "he_path": str(he_path), "if_path": str(if_path),
        "global_spacing_um": scale,
        "global_scale_relative_to_calibration": float(np.sqrt(np.linalg.det(affine[:2, :2]))),
    }
    landmarks = read_landmarks(root / pair["landmarks"]) if pair.get("landmarks") else None
    if manual and landmarks is not None:
        for coords in (slice(0, 2), slice(2, 4)):
            if set(map(tuple, fit_points[:, coords])) & set(map(tuple, landmarks[:, coords])):
                raise ValueError("Fit and evaluation CSVs must use different landmarks")

    def report_landmarks(label, grid, spacing, inverse=None):
        if landmarks is None:
            return
        errors = landmark_errors(landmarks, native, grid, inverse)
        if errors is None:
            result[label] = {"reason": "Landmarks extend outside the deformation grid"}
            return
        distances = np.linalg.norm(errors * (spacing / np.diag(grid)[:2]), axis=1)
        result[label] = {"n": len(distances), "median_um": float(np.median(distances)),
                         "p90_um": float(np.percentile(distances, 90))}

    report_landmarks("affine_tre", if_grid, scale)
    if manual:
        result["reason"] = "Landmark fit requires independent anatomical review"
    elif (ambiguous or metrics[2] < cfg["min_if_coverage"]
            or quality(metrics) < cfg["min_global_score"]):
        result["reason"] = "Global alignment requires review"
    elif cfg["local"]["enabled"]:
        local_scale = max(cfg["local"]["spacing_um"], minimum_spacing)
        (fine_moving, fine_fixed), he_fine, if_fine = read_pair(local_scale)
        fine_affine = np.linalg.inv(if_fine) @ native @ he_fine
        fields, reason = local_refine(fine_moving, fine_fixed, fine_affine, cfg["local"], device)
        result["local_result"] = reason
        if fields is not None:
            pull, inverse = fields
            np.savez_compressed(output / "local_fields.npz", pull_xy=pull, inverse_xy=inverse,
                                if_native_from_grid=if_fine, he_native_from_grid=he_fine,
                                he_grid_to_affine_if_grid=fine_affine)
            save_overlay(output / "local.png", fine_moving, fine_fixed, fine_affine, pull)
            result["local_coordinates"] = (
                "IF working pixels (x,y); for IF-to-H&E add pull_xy to the IF point "
                "before applying the inverse affine. For H&E-to-IF apply affine first "
                "then add inverse_xy. Interpolate fields within their grid only."
            )
            report_landmarks("local_tre", if_fine, local_scale, inverse)
    result.setdefault("reason", "Independent landmark or AOI review required")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pair", help="Run only this manifest ID")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--fit-landmarks", type=Path, help="CSV used for a direct landmark fit")
    parser.add_argument("--landmark-scale", choices=("fixed", "free"), default="fixed")
    parser.add_argument("--evaluation-landmarks", type=Path, help="Separate CSV for error measurement")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    root = args.data_root or Path(cfg["data_root"])
    manifest = args.manifest or args.config.parent / cfg["manifest"]
    pairs = load_yaml(manifest)["pairs"]
    ids = [p["id"] for p in pairs]
    if len(set(ids)) != len(ids) or any(not value or not all(c.isalnum() or c in "_-" for c in value)
                                        for value in ids):
        parser.error("Pair IDs must be unique and contain only letters, digits, underscores or hyphens")
    pairs = [p for p in pairs if args.pair is None or p["id"] == args.pair]
    if not pairs:
        parser.error("No matching pairs")
    if args.fit_landmarks or args.evaluation_landmarks:
        if len(pairs) != 1:
            parser.error("Select one pair when supplying a landmark CSV on the command line")
        if args.fit_landmarks:
            pairs[0]["fit_landmarks"] = str(args.fit_landmarks.resolve())
            pairs[0]["landmark_scale"] = args.landmark_scale
        if args.evaluation_landmarks:
            pairs[0]["landmarks"] = str(args.evaluation_landmarks.resolve())
    incomplete = {
        pair["id"]: ", ".join(key for key in ("if_bounds", "if_channel") if pair.get(key) is None)
        for pair in pairs
    }
    incomplete = {pair_id: fields for pair_id, fields in incomplete.items() if fields}
    if args.validate_only:
        for pair in pairs:
            print(pair["id"])
            inspect_pair(pair, root)
            missing = incomplete.get(pair["id"])
            print(f"  Missing required fields: {missing}" if missing else "  Input fields present")
        return int(bool(incomplete))
    if incomplete:
        details = "; ".join(f"{pair_id}: {fields}" for pair_id, fields in incomplete.items())
        parser.error(f"Missing required fields in {manifest}: {details}")
    device = args.device or cfg["device"]
    use_cuda = (cfg["local"]["enabled"] and device == "cuda"
                and any(not pair.get("fit_landmarks") for pair in pairs))
    if use_cuda:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA device requested but PyTorch cannot access a GPU")
    cv2.setNumThreads(cfg.get("opencv_threads", 1))
    run = args.output or Path(cfg["output_root"])
    run.mkdir(parents=True, exist_ok=True)
    run = run / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    run.mkdir()
    (run / "settings.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "inputs.yaml").write_text(yaml.safe_dump({"root": str(root.resolve()), "device": device,
                                                    "pairs": pairs}), encoding="utf-8")
    results = []
    for pair in pairs:
        print(f"Running {pair['id']}", flush=True)
        start = time.monotonic()
        output = run / pair["id"]
        output.mkdir()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            result = run_pair(pair, root, output, cfg, device)
        except (ValueError, OSError, RuntimeError, cv2.error) as error:
            result = {"status": "failed", "reason": str(error)}
        if use_cuda:
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result.update(id=pair["id"], elapsed_seconds=round(time.monotonic() - start, 3))
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result["status"], result["reason"], flush=True)
        results.append(result)
    fields = ("id", "status", "reason", "elapsed_seconds", "dice", "correlation",
              "if_coverage", "peak_cuda_allocated_bytes")
    with (run / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"Results: {run}")
    return int(any(result["status"] == "failed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
