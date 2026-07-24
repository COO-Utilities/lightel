"""Low-level Python driver for the Lightel DI-2000 digital inspector.

The DI-2000 presents its video stream through a USB camera driver.  This
module intentionally uses standard camera controls only; Lightel does not
publish a protocol for the probe's buttons or other vendor-specific features.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading
from typing import Any

import cv2

from hardware_device_base import HardwareDeviceBase


_STDERR_LOCK = threading.Lock()


@contextmanager
def _quiet_native_stderr(enabled: bool):
    """Temporarily silence messages written directly by a camera backend."""
    if not enabled:
        yield
        return

    # AVFoundation writes nonexistent-camera warnings to the native stderr file
    # descriptor, bypassing Python's redirect_stderr.
    with _STDERR_LOCK:
        try:
            stderr_fd = sys.stderr.fileno()
        except (AttributeError, OSError, ValueError):
            yield
            return
        saved_fd = os.dup(stderr_fd)
        try:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                os.dup2(devnull.fileno(), stderr_fd)
                yield
        finally:
            os.dup2(saved_fd, stderr_fd)
            os.close(saved_fd)


def find_devices(
    max_devices: int = 10,
    backend: int | None = None,
    quiet: bool = True,
) -> list[int]:
    """Return camera indexes that can be opened.

    OpenCV does not expose USB vendor/product IDs consistently across operating
    systems, so callers should confirm which returned index is the DI-2000.
    ``quiet`` suppresses backend warnings produced while testing missing indexes.
    """
    devices: list[int] = []
    with _quiet_native_stderr(quiet):
        for index in range(max_devices):
            capture = (
                cv2.VideoCapture(index)
                if backend is None
                else cv2.VideoCapture(index, backend)
            )
            try:
                if capture.isOpened():
                    devices.append(index)
            finally:
                capture.release()
    return devices


class Di2000(HardwareDeviceBase):
    """Control a Lightel DI-2000 through its USB video interface."""

    def __init__(
        self,
        log: bool = True,
        logfile: str = __name__.rsplit(".", 1)[-1],
    ) -> None:
        super().__init__(log, logfile)
        self.capture: Any | None = None
        self.device_index: int | None = None
        self.backend: int | None = None
        self._last_reply: Any | None = None

    def connect(
        self,
        device_index: int = 0,
        backend: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        """Open the DI-2000 video stream.

        ``backend=cv2.CAP_DSHOW`` is often useful with Lightel's Windows
        camera driver. Width and height are optional requested frame sizes.
        """
        if self.is_connected():
            self.disconnect()

        self.report_info(f"Connecting to DI-2000 camera index {device_index}...")
        capture = (
            cv2.VideoCapture(device_index)
            if backend is None
            else cv2.VideoCapture(device_index, backend)
        )
        if not capture.isOpened():
            capture.release()
            self.report_error(
                f"Could not open camera index {device_index}. "
                f"Available indexes: {find_devices(backend=backend)}"
            )
            raise ConnectionError(f"Could not open camera index {device_index}")

        self.capture = capture
        self.device_index = device_index
        self.backend = backend
        if width is not None:
            self.set_property(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.set_property(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._set_connected(True)
        self.report_info("DI-2000 connected")

    def disconnect(self) -> None:
        """Release the video device."""
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.device_index = None
        self._set_connected(False)
        self.report_info("DI-2000 disconnected")

    def read_frame(self) -> Any:
        """Read and return one BGR image as a NumPy array."""
        frame = self._read_reply()
        if frame is None:
            raise RuntimeError("Failed to read a frame from the DI-2000")
        return frame

    def capture_image(self, filename: str | Path) -> Path:
        """Read one frame and save it to disk."""
        path = Path(filename).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), self.read_frame()):
            raise OSError(f"Could not write image to {path}")
        return path

    def set_property(self, property_id: int, value: float) -> bool:
        """Set a standard OpenCV/UVC camera property."""
        return self._send_command(property_id, value)

    def get_property(self, property_id: int) -> float:
        """Read a standard OpenCV/UVC camera property."""
        self._require_connection()
        with self.lock:
            return float(self.capture.get(property_id))

    def set_autofocus(self, enabled: bool = True) -> bool:
        """Enable or disable the standard UVC autofocus control, if exposed."""
        return self.set_property(cv2.CAP_PROP_AUTOFOCUS, 1.0 if enabled else 0.0)

    def _send_command(self, property_id: int, value: float) -> bool:
        """Send a standard camera-property command."""
        self._require_connection()
        with self.lock:
            result = bool(self.capture.set(property_id, value))
        self._last_reply = result
        return result

    def _read_reply(self) -> Any | None:
        """Read the next video frame."""
        self._require_connection()
        with self.lock:
            ok, frame = self.capture.read()
        self._last_reply = frame if ok else None
        return self._last_reply

    def _require_connection(self) -> None:
        if not self.is_connected() or self.capture is None:
            raise RuntimeError("DI-2000 is not connected")

    def __enter__(self) -> "Di2000":
        return self

    def __exit__(self, *_: object) -> None:
        self.disconnect()
