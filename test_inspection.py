"""Tests for the fiber-end inspection algorithms in inspection.py.
"""

import cv2
import numpy as np
import pytest

from inspection import (
    AutofocusResult,
    Camera,
    Defect,
    FiberRegion,
    InspectionResult,
    autoexpose,
    autofocus,
    classify_illumination,
    detect_defects,
    draw_result,
    exposure_quality,
    focus_score,
    inspect,
    locate_fiber_end,
    to_gray,
)

CX, CY, R = 160, 120, 80


def back_illum_frame(cx=CX, cy=CY, r=R, h=240, w=320):
    """A dim ferrule with a small bright core -- back illumination."""
    gray = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gray, (cx, cy), r, 40, -1)
    cv2.circle(gray, (cx, cy), int(r * 0.15), 230, -1)
    return gray


def front_illum_frame(cx=CX, cy=CY, r=R, h=240, w=320, seed=0):
    """A brightly, evenly reflective ferrule face -- front illumination."""
    gray = np.full((h, w), 10, dtype=np.uint8)
    cv2.circle(gray, (cx, cy), r, 150, -1)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 8, size=gray.shape)
    return np.clip(gray.astype(np.float64) + noise, 0, 255).astype(np.uint8)


class FakeCamera:

    def __init__(
        self,
        base_frame,
        best_focus=0.0,
        hw_autofocus=False,
        focus_span=120.0,
        vendor_autofocus=False,
        vendor_af_outcome=3,
        vendor_af_polls_to_done=2,
    ):
        self._base_frame = base_frame
        self._best_focus = best_focus
        self._focus_span = focus_span
        self._hw_autofocus = hw_autofocus
        self._autofocus_enabled = False
        self.focus_value = 0.0
        self.exposure_value = -6.0
        self._auto_exposure = 3.0
        # Vendor one-shot autofocus trigger (di2000.Di2000-style). Disabled by
        # default so existing hardware/manual-sweep tests are unaffected --
        # trigger_autofocus()/get_autofocus_status() below raise when
        # disabled, which inspection.autofocus() catches and falls back from,
        # exactly like a camera that advertises these methods but errors.
        self._vendor_autofocus = vendor_autofocus
        self._vendor_af_outcome = vendor_af_outcome  # AutofocusStatus.DONE_FAILED/DONE_OK
        self._vendor_af_polls_to_done = vendor_af_polls_to_done
        self._vendor_af_triggered = False
        self._vendor_af_poll_count = 0

    def read_frame(self):
        if self._autofocus_enabled and self._hw_autofocus:
            # Simulate the onboard autofocus converging over a few polls.
            self.focus_value += (self._best_focus - self.focus_value) * 0.6

        blur_amount = min(abs(self.focus_value - self._best_focus) / self._focus_span, 1.0)
        kernel = int(np.clip(blur_amount * 20, 0, 15)) | 1
        frame = self._base_frame
        if kernel > 1:
            frame = cv2.GaussianBlur(frame, (kernel, kernel), 0)

        gain = 2.0 ** (self.exposure_value + 6)  # arbitrary log2 mapping around -6
        return np.clip(frame.astype(np.float64) * gain, 0, 255).astype(np.uint8)

    def get_property(self, property_id):
        return {
            cv2.CAP_PROP_FOCUS: self.focus_value,
            cv2.CAP_PROP_AUTOFOCUS: 1.0 if self._autofocus_enabled else 0.0,
            cv2.CAP_PROP_EXPOSURE: self.exposure_value,
            cv2.CAP_PROP_AUTO_EXPOSURE: self._auto_exposure,
        }.get(property_id, 0.0)

    def set_property(self, property_id, value):
        if property_id == cv2.CAP_PROP_AUTOFOCUS:
            if not self._hw_autofocus:
                return False  # simulate a driver that doesn't expose this control
            self._autofocus_enabled = bool(value)
            return True
        if property_id == cv2.CAP_PROP_FOCUS:
            self.focus_value = float(value)
            return True
        if property_id == cv2.CAP_PROP_EXPOSURE:
            self.exposure_value = float(np.clip(value, -13.0, -1.0))
            return True
        if property_id == cv2.CAP_PROP_AUTO_EXPOSURE:
            self._auto_exposure = float(value)
            return True
        return False

    def trigger_autofocus(self):
        if not self._vendor_autofocus:
            raise RuntimeError("vendor autofocus not simulated on this FakeCamera")
        self._vendor_af_triggered = True
        self._vendor_af_poll_count = 0
        if self._vendor_af_outcome == 3:  # DONE_OK: the onboard AF actually nails focus
            self.focus_value = self._best_focus

    def get_autofocus_status(self):
        if not self._vendor_autofocus:
            raise RuntimeError("vendor autofocus not simulated on this FakeCamera")
        self._vendor_af_poll_count += 1
        if not self._vendor_af_triggered:
            return 0  # AutofocusStatus.NEVER_RUN
        if self._vendor_af_poll_count < self._vendor_af_polls_to_done:
            return 1  # AutofocusStatus.RUNNING
        return self._vendor_af_outcome


class BlankCamera:
    """A camera that never sees a fiber end, for the "nothing plugged in" path."""

    def read_frame(self):
        return np.zeros((240, 320), dtype=np.uint8)

    def get_property(self, property_id):
        return 0.0

    def set_property(self, property_id, value):
        return False


def test_to_gray_passes_through_and_converts():
    gray = np.zeros((10, 10), dtype=np.uint8)
    assert to_gray(gray) is gray
    bgr = np.zeros((10, 10, 3), dtype=np.uint8)
    assert to_gray(bgr).shape == (10, 10)


def test_locate_fiber_end_finds_back_illum_circle():
    region = locate_fiber_end(back_illum_frame())
    assert region is not None
    assert abs(region.cx - CX) < 15
    assert abs(region.cy - CY) < 15
    assert region.r > 30


def test_locate_fiber_end_returns_none_for_blank_frame():
    assert locate_fiber_end(np.zeros((240, 320), dtype=np.uint8)) is None


def test_focus_score_is_higher_for_sharper_image():
    region = FiberRegion(cx=CX, cy=CY, r=R)
    sharp = back_illum_frame()
    blurred = cv2.GaussianBlur(sharp, (25, 25), 8)
    assert focus_score(sharp, region) > focus_score(blurred, region)


def test_classify_illumination_back():
    region = FiberRegion(cx=CX, cy=CY, r=R)
    result = classify_illumination(back_illum_frame(), region)
    assert result.mode == "back"
    assert result.confidence > 0.5


def test_classify_illumination_front():
    region = FiberRegion(cx=CX, cy=CY, r=R)
    result = classify_illumination(front_illum_frame(), region)
    assert result.mode == "front"


def test_exposure_quality_reports_clipping():
    overexposed = np.full((50, 50), 255, dtype=np.uint8)
    quality = exposure_quality(overexposed)
    assert quality.mean == 255.0
    assert quality.high_clip_fraction == 1.0
    assert quality.low_clip_fraction == 0.0


def test_detect_defects_finds_synthetic_speck_but_not_clean_face():
    region = FiberRegion(cx=CX, cy=CY, r=R)
    clean = front_illum_frame()
    dirty = clean.copy()
    cv2.circle(dirty, (CX + R // 3, CY), 4, 255, -1)

    clean_defects = detect_defects(clean, region)
    dirty_defects = detect_defects(dirty, region)
    assert len(dirty_defects) > len(clean_defects)


def _make_result(passed, color_frame=True):
    region = FiberRegion(cx=CX, cy=CY, r=R)
    frame = front_illum_frame()
    if color_frame:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    illumination = classify_illumination(to_gray(frame), region)
    defects = [Defect(cx=CX + 10, cy=CY, area=20.0, bbox=(CX + 5, CY - 5, 10, 10))]
    autofocus_result = AutofocusResult(score=100.0, focus_value=50.0, converged=True, used_hardware_autofocus=False, iterations=5)
    return InspectionResult(
        frame=frame,
        region=region,
        illumination=illumination,
        autofocus=autofocus_result,
        autoexpose=None,
        defects=defects,
        defect_area_fraction=0.01,
        passed=passed,
    )


@pytest.mark.parametrize("passed", [True, False])
def test_draw_result_returns_same_shape_annotated_frame(passed):
    result = _make_result(passed)
    annotated = draw_result(result.frame, result)
    assert annotated.shape == result.frame.shape
    assert annotated.dtype == result.frame.dtype
    # Drawing should have actually changed pixels (circle/box/text).
    assert not np.array_equal(annotated, result.frame)


def test_draw_result_handles_grayscale_frame_and_no_region():
    gray = np.zeros((240, 320), dtype=np.uint8)
    result = InspectionResult(
        frame=gray,
        region=None,
        illumination=None,
        autofocus=AutofocusResult(score=0.0, focus_value=None, converged=False, used_hardware_autofocus=False, iterations=0),
        autoexpose=None,
        defects=[],
        defect_area_fraction=0.0,
        passed=False,
    )
    annotated = draw_result(result.frame, result)
    assert annotated.shape == (240, 320, 3)


def test_autofocus_manual_fallback_converges_near_best_focus():
    camera = FakeCamera(front_illum_frame(), best_focus=130.0, hw_autofocus=False)
    result = autofocus(camera, max_iters=60, timeout=10.0)
    assert result.used_hardware_autofocus is False
    assert result.converged is True
    assert abs(result.focus_value - 130.0) < 20.0


def test_autofocus_uses_hardware_autofocus_when_supported():
    camera = FakeCamera(front_illum_frame(), best_focus=100.0, hw_autofocus=True)
    result = autofocus(camera, plateau_frames=5, plateau_tol=0.05, timeout=5.0)
    assert result.used_hardware_autofocus is True
    assert result.converged is True


def test_autofocus_uses_vendor_trigger_when_available():
    camera = FakeCamera(
        front_illum_frame(), best_focus=90.0, vendor_autofocus=True, vendor_af_outcome=3, vendor_af_polls_to_done=3
    )
    result = autofocus(camera, timeout=5.0, vendor_poll_interval=0.0)
    assert result.method == "vendor_trigger"
    assert result.used_hardware_autofocus is True
    assert result.converged is True


def test_autofocus_reports_vendor_failure_without_falling_back():
    camera = FakeCamera(
        front_illum_frame(), best_focus=90.0, vendor_autofocus=True, vendor_af_outcome=2, vendor_af_polls_to_done=2
    )
    result = autofocus(camera, timeout=5.0, vendor_poll_interval=0.0)
    assert result.method == "vendor_trigger"
    assert result.converged is False


def test_autoexpose_converges_to_target_mean():
    base = front_illum_frame()
    region = FiberRegion(cx=CX, cy=CY, r=R)
    illumination = classify_illumination(base, region)
    camera = FakeCamera(base, best_focus=0.0, hw_autofocus=False)
    camera.focus_value = 0.0
    camera.exposure_value = -10.0  # start deliberately underexposed

    result = autoexpose(camera, region, illumination, target_mean=140.0, mean_tol=15.0, max_iters=40, timeout=10.0)
    assert result.converged is True
    assert abs(result.quality.mean - 140.0) < 20.0


def test_inspect_end_to_end_for_back_illum_camera():
    base = back_illum_frame()
    camera = FakeCamera(base, best_focus=50.0, hw_autofocus=False)
    camera.focus_value = 50.0  # already focused, keeps the test fast
    camera.exposure_value = -6.0

    result = inspect(camera, max_defect_area_fraction=0.05)
    assert result.region is not None
    assert result.illumination is not None
    assert result.illumination.mode == "back"
    assert isinstance(result.defects, list)


def test_inspect_reports_no_region_when_nothing_is_locatable():
    result = inspect(BlankCamera())
    assert result.region is None
    assert result.passed is False


def test_camera_protocol_is_structurally_satisfied_by_fake_camera():
    camera: Camera = FakeCamera(front_illum_frame())
    assert isinstance(camera.read_frame(), np.ndarray)
