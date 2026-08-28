"""Fiber-end image analysis for fiber inspection cameras.

Given a frame from a UVC camera, this module locates the fiber end, 
drives focus and exposure to a usable image, classifies whether the shot is
front-illuminated (reflected light off the ferrule end-face) or
back-illuminated (light launched through the fiber, producing a bright
core spot) purely from the image information.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal, Protocol

import cv2
import numpy as np

CORE_RADIUS_FRACTION = 0.15
ANNULUS_INNER_FRACTION = 0.3
ANNULUS_OUTER_FRACTION = 0.9
BACK_ILLUM_RATIO_THRESHOLD = 1.4


class Camera(Protocol):
    """The subset of the DI2000 this module depends on."""

    def read_frame(self) -> np.ndarray: ...
    def get_property(self, property_id: int) -> float: ...
    def set_property(self, property_id: int, value: float) -> bool: ...


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR frame to grayscale; pass already-grayscale frames through."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


@dataclass(frozen=True)
class FiberRegion:
    """A located circular fiber end in pixel coordinates."""

    cx: float
    cy: float
    r: float


def locate_fiber_end(gray: np.ndarray) -> FiberRegion | None:
    """Find the dominant circular fiber end in a grayscale frame.
    """
    h, w = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    min_r = int(min(h, w) * 0.05)
    max_r = int(min(h, w) * 0.48)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.5,
        minDist=max(h, w),
        param1=100,
        param2=40,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None and len(circles[0]) > 0:
        cx, cy, r = circles[0][0]
        return FiberRegion(cx=float(cx), cy=float(cy), r=float(r))

    # Fallback: Otsu threshold + largest contour. Assumes the fiber end is
    # brighter than its surroundings, which holds for both illumination
    # modes in a typical inspection setup (dark enclosure/background).
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < np.pi * min_r**2:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(largest)
    return FiberRegion(cx=float(cx), cy=float(cy), r=float(r))


def _crop_region(gray: np.ndarray, region: FiberRegion | None, fallback_frac: float = 0.5) -> np.ndarray:
    """Crop a square patch around the region, or the frame center as a
    coarse fallback before any region has been located."""
    h, w = gray.shape[:2]
    if region is None:
        cx, cy = w / 2, h / 2
        r = min(h, w) * fallback_frac / 2
    else:
        cx, cy, r = region.cx, region.cy, region.r
    pad = 1.1
    x0, x1 = max(int(cx - r * pad), 0), min(int(cx + r * pad), w)
    y0, y1 = max(int(cy - r * pad), 0), min(int(cy + r * pad), h)
    if x1 <= x0 or y1 <= y0:
        return gray
    return gray[y0:y1, x0:x1]


def _disk_mask(shape: tuple[int, int], cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2


def _annulus_mask(shape: tuple[int, int], cx: float, cy: float, r_inner: float, r_outer: float) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return (dist2 >= r_inner**2) & (dist2 <= r_outer**2)


def focus_score(gray: np.ndarray, region: FiberRegion | None = None) -> float:
    """Sharpness metric (variance of Laplacian) over the fiber-end crop.
    """
    crop = _crop_region(gray, region)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


@dataclass
class AutofocusResult:
    score: float
    focus_value: float | None
    converged: bool
    used_hardware_autofocus: bool
    iterations: int
    method: Literal["vendor_trigger", "hardware_autofocus", "manual_sweep"] = "manual_sweep"


def _sample_focus(camera: Camera) -> tuple[float, FiberRegion | None]:
    gray = to_gray(camera.read_frame())
    region = locate_fiber_end(gray)
    return focus_score(gray, region), region


def autofocus(
    camera: Camera,
    plateau_frames: int = 4,
    plateau_tol: float = 0.02,
    coarse_steps: int = 10,
    max_iters: int = 40,
    timeout: float = 15.0,
    vendor_poll_interval: float = 0.2,
) -> AutofocusResult:
    """Bring the fiber end into focus.
    """
    deadline = time.monotonic() + timeout

    trigger = getattr(camera, "trigger_autofocus", None)
    get_status = getattr(camera, "get_autofocus_status", None)
    if callable(trigger) and callable(get_status):
        try:
            trigger()
            iterations = 0
            while time.monotonic() < deadline and iterations < max_iters:
                status = int(get_status())
                iterations += 1
                if status in (2, 3):  # AutofocusStatus.DONE_FAILED, DONE_OK
                    score, _ = _sample_focus(camera)
                    return AutofocusResult(
                        score=score,
                        focus_value=None,
                        converged=status == 3,
                        used_hardware_autofocus=True,
                        iterations=iterations,
                        method="vendor_trigger",
                    )
                time.sleep(vendor_poll_interval)
            score, _ = _sample_focus(camera)
            return AutofocusResult(
                score=score,
                focus_value=None,
                converged=False,
                used_hardware_autofocus=True,
                iterations=iterations,
                method="vendor_trigger",
            )
        except Exception:
            pass  # camera advertises the vendor controls but they errored (e.g. non-Linux) -- fall back.

    if camera.set_property(cv2.CAP_PROP_AUTOFOCUS, 1.0):
        scores: list[float] = []
        for _ in range(plateau_frames):
            if time.monotonic() > deadline:
                break
            score, _ = _sample_focus(camera)
            scores.append(score)
            if len(scores) >= 2 and scores[-1] > 0 and abs(scores[-1] - scores[-2]) / scores[-1] < plateau_tol:
                return AutofocusResult(
                    score=scores[-1],
                    focus_value=camera.get_property(cv2.CAP_PROP_FOCUS),
                    converged=True,
                    used_hardware_autofocus=True,
                    iterations=len(scores),
                    method="hardware_autofocus",
                )
        camera.set_property(cv2.CAP_PROP_AUTOFOCUS, 0.0)

    # Manual fallback
    lo, hi = 0.0, 255.0
    step = (hi - lo) / coarse_steps
    best_value, best_score = lo, -1.0
    iterations = 0
    for i in range(coarse_steps + 1):
        if time.monotonic() > deadline or iterations >= max_iters:
            break
        value = lo + i * step
        camera.set_property(cv2.CAP_PROP_FOCUS, value)
        score, _ = _sample_focus(camera)
        iterations += 1
        if score > best_score:
            best_score, best_value = score, value

    span = step
    while iterations < max_iters and time.monotonic() < deadline and span >= 1.0:
        improved = False
        for candidate in (best_value - span / 2, best_value + span / 2):
            candidate = min(max(candidate, lo), hi)
            camera.set_property(cv2.CAP_PROP_FOCUS, candidate)
            score, _ = _sample_focus(camera)
            iterations += 1
            if score > best_score:
                best_score, best_value, improved = score, candidate, True
            if iterations >= max_iters:
                break
        span = span / 2 if improved else span / 1.5

    camera.set_property(cv2.CAP_PROP_FOCUS, best_value)
    return AutofocusResult(
        score=best_score,
        focus_value=best_value,
        converged=best_score > 0,
        used_hardware_autofocus=False,
        iterations=iterations,
    )


@dataclass(frozen=True)
class Illumination:
    mode: Literal["front", "back"]
    confidence: float
    core_mean: float
    annulus_mean: float
    annulus_std: float


def classify_illumination(gray: np.ndarray, region: FiberRegion) -> Illumination:
    """Classify a located fiber end as front- or back-illuminated, purely
    from image statistics.
    """
    shape = gray.shape[:2]
    core = _disk_mask(shape, region.cx, region.cy, region.r * CORE_RADIUS_FRACTION)
    annulus = _annulus_mask(
        shape,
        region.cx,
        region.cy,
        region.r * ANNULUS_INNER_FRACTION,
        region.r * ANNULUS_OUTER_FRACTION,
    )
    gray_f = gray.astype(np.float64)
    core_pixels, annulus_pixels = gray_f[core], gray_f[annulus]
    core_mean = float(core_pixels.mean()) if core_pixels.size else 0.0
    annulus_mean = float(annulus_pixels.mean()) if annulus_pixels.size else 0.0
    annulus_std = float(annulus_pixels.std()) if annulus_pixels.size else 0.0

    ratio = core_mean / max(annulus_mean, 1.0)
    is_back = ratio >= BACK_ILLUM_RATIO_THRESHOLD
    # How far the ratio sits from the decision threshold, squashed to (0.5, 1.0].
    confidence = 0.5 + 0.5 * min(abs(ratio - BACK_ILLUM_RATIO_THRESHOLD) / BACK_ILLUM_RATIO_THRESHOLD, 1.0)
    return Illumination(
        mode="back" if is_back else "front",
        confidence=confidence,
        core_mean=core_mean,
        annulus_mean=annulus_mean,
        annulus_std=annulus_std,
    )


def exposure_roi_mask(shape: tuple[int, int], region: FiberRegion, illumination: Illumination) -> np.ndarray:
    """The mode-appropriate ROI for exposure metering.
    """
    if illumination.mode == "back":
        return _disk_mask(shape, region.cx, region.cy, region.r * CORE_RADIUS_FRACTION * 1.5)
    return _disk_mask(shape, region.cx, region.cy, region.r)



@dataclass(frozen=True)
class ExposureQuality:
    mean: float
    std: float
    low_clip_fraction: float
    high_clip_fraction: float


def exposure_quality(gray: np.ndarray, roi_mask: np.ndarray | None = None) -> ExposureQuality:
    pixels = gray[roi_mask] if roi_mask is not None else gray.ravel()
    if pixels.size == 0:
        return ExposureQuality(mean=0.0, std=0.0, low_clip_fraction=1.0, high_clip_fraction=0.0)
    pixels = pixels.astype(np.float64)
    return ExposureQuality(
        mean=float(pixels.mean()),
        std=float(pixels.std()),
        low_clip_fraction=float(np.mean(pixels <= 2)),
        high_clip_fraction=float(np.mean(pixels >= 253)),
    )


@dataclass
class AutoexposeResult:
    quality: ExposureQuality
    exposure_value: float | None
    converged: bool
    iterations: int


def autoexpose(
    camera: Camera,
    region: FiberRegion,
    illumination: Illumination,
    target_mean: float = 140.0,
    mean_tol: float = 15.0,
    max_clip_fraction: float = 0.02,
    max_step: float = 1.0,
    max_iters: int = 20,
    timeout: float = 10.0,
) -> AutoexposeResult:
    """Drive exposure so the mode-appropriate ROI is well exposed.
    """
    camera.set_property(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)  # UVC convention: 1 = manual
    exposure_value = camera.get_property(cv2.CAP_PROP_EXPOSURE)
    deadline = time.monotonic() + timeout
    quality: ExposureQuality | None = None
    iterations = 0

    while iterations < max_iters and time.monotonic() < deadline:
        iterations += 1
        gray = to_gray(camera.read_frame())
        mask = exposure_roi_mask(gray.shape[:2], region, illumination)
        quality = exposure_quality(gray, mask)
        clipped_high = quality.high_clip_fraction > max_clip_fraction
        clipped_low = quality.low_clip_fraction > max_clip_fraction
        if abs(quality.mean - target_mean) <= mean_tol and not clipped_high and not clipped_low:
            return AutoexposeResult(quality, exposure_value, True, iterations)

        if clipped_high:
            step = -max_step  # saturated: the mean is meaningless, just back off
        elif clipped_low:
            step = max_step
        else:
            ratio = target_mean / max(quality.mean, 1.0)
            step = float(np.clip(np.log2(ratio), -max_step, max_step))

        camera.set_property(cv2.CAP_PROP_EXPOSURE, exposure_value + step)
        applied = camera.get_property(cv2.CAP_PROP_EXPOSURE)
        if applied == exposure_value:
            break  # driver ignored/clamped the request; no further progress possible
        exposure_value = applied

    if quality is None:
        gray = to_gray(camera.read_frame())
        quality = exposure_quality(gray, exposure_roi_mask(gray.shape[:2], region, illumination))
    return AutoexposeResult(quality, exposure_value, False, iterations)


@dataclass(frozen=True)
class Defect:
    cx: float
    cy: float
    area: float
    bbox: tuple[int, int, int, int]  # x, y, w, h in full-frame coordinates


def detect_defects(gray: np.ndarray, region: FiberRegion, min_area: int = 6, residual_sigma: float = 2.5) -> list[Defect]:
    """Find dirt/debris/scratches on the fiber end via a flat-field difference.
    """
    x0, y0 = max(int(region.cx - region.r), 0), max(int(region.cy - region.r), 0)
    x1, y1 = min(int(region.cx + region.r), gray.shape[1]), min(int(region.cy + region.r), gray.shape[0])
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []

    kernel = max(int(region.r / 4) | 1, 5)  # odd kernel, scaled to fiber size
    background = cv2.GaussianBlur(crop, (kernel, kernel), 0)
    residual = cv2.absdiff(crop, background)

    threshold = max(float(residual.mean()) + residual_sigma * float(residual.std()), 8.0)
    _, mask = cv2.threshold(residual, threshold, 255, cv2.THRESH_BINARY)
    mask = mask.astype(np.uint8)

    # Restrict to the fiber disk itself (region center, in crop coordinates).
    disk = _disk_mask(crop.shape[:2], region.cx - x0, region.cy - y0, region.r)
    mask = cv2.bitwise_and(mask, (disk.astype(np.uint8) * 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    defects = []
    for label in range(1, n_labels):  # label 0 is the background
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, w, h = (
            stats[label, cv2.CC_STAT_LEFT],
            stats[label, cv2.CC_STAT_TOP],
            stats[label, cv2.CC_STAT_WIDTH],
            stats[label, cv2.CC_STAT_HEIGHT],
        )
        cx, cy = centroids[label]
        defects.append(Defect(cx=float(cx + x0), cy=float(cy + y0), area=float(area), bbox=(x + x0, y + y0, w, h)))
    return defects


def defect_area_fraction(defects: list[Defect], region: FiberRegion) -> float:
    """Total defect area as a fraction of the fiber-end disk area."""
    disk_area = np.pi * region.r**2
    if disk_area <= 0:
        return 0.0
    return float(sum(d.area for d in defects) / disk_area)


@dataclass
class InspectionResult:
    frame: np.ndarray
    region: FiberRegion | None
    illumination: Illumination | None
    autofocus: AutofocusResult
    autoexpose: AutoexposeResult | None
    defects: list[Defect]
    defect_area_fraction: float
    passed: bool


def inspect(camera: Camera, max_defect_area_fraction: float = 0.01) -> InspectionResult:
    """Run the full unattended fiber-end inspection pipeline.
    """
    af_result = autofocus(camera)

    gray = to_gray(camera.read_frame())
    region = locate_fiber_end(gray)
    if region is None:
        return InspectionResult(
            frame=gray,
            region=None,
            illumination=None,
            autofocus=af_result,
            autoexpose=None,
            defects=[],
            defect_area_fraction=0.0,
            passed=False,
        )

    illumination = classify_illumination(gray, region)
    ae_result = autoexpose(camera, region, illumination)

    frame = camera.read_frame()
    gray = to_gray(frame)
    region = locate_fiber_end(gray) or region
    illumination = classify_illumination(gray, region)
    defects = detect_defects(gray, region)
    area_fraction = defect_area_fraction(defects, region)

    passed = af_result.converged and ae_result.converged and area_fraction <= max_defect_area_fraction
    return InspectionResult(
        frame=frame,
        region=region,
        illumination=illumination,
        autofocus=af_result,
        autoexpose=ae_result,
        defects=defects,
        defect_area_fraction=area_fraction,
        passed=passed,
    )


_PASS_COLOR = (0, 200, 0)  # BGR
_FAIL_COLOR = (0, 0, 220)
_DEFECT_COLOR = (0, 220, 220)


def draw_result(frame: np.ndarray, result: InspectionResult) -> np.ndarray:
    annotated = frame.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    color = _PASS_COLOR if result.passed else _FAIL_COLOR
    if result.region is not None:
        cx, cy, r = int(result.region.cx), int(result.region.cy), int(result.region.r)
        cv2.circle(annotated, (cx, cy), r, color, 2)

    for defect in result.defects:
        x, y, w, h = defect.bbox
        cv2.rectangle(annotated, (x, y), (x + w, y + h), _DEFECT_COLOR, 2)

    mode = result.illumination.mode if result.illumination is not None else "unknown"
    summary = f"{mode} illum | {'PASS' if result.passed else 'FAIL'} | {len(result.defects)} defect(s)"
    cv2.putText(annotated, summary, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return annotated
