"""GUI for the fiber-end inspection pipeline.

Note: `cv2.VideoCapture.read()` blocks, so it can't run on the Qt
UI thread without freezing the window.
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from di2000 import Di2000, find_devices
from inspection import autofocus, draw_result, inspect


def frame_to_qimage(frame: np.ndarray) -> QImage:
    """Convert a BGR (or grayscale) numpy frame into a QImage.
    """
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
    return image.copy()


class CameraGrabber(QThread):
    """Reads frames from the camera for live preview."""

    frameReady = Signal(object)  # np.ndarray
    error = Signal(str)

    def __init__(self, camera, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._running = False

    def run(self):
        self._running = True
        while self._running:
            try:
                frame = self._camera.read_frame()
            except Exception as exc:  # noqa: BLE001 - report any read failure to the UI
                self.error.emit(str(exc))
                return
            self.frameReady.emit(frame)

    def stop(self):
        self._running = False
        self.wait()


class InspectWorker(QThread):
    """Runs one full inspection pass off the UI thread."""

    resultReady = Signal(object)  # inspection.InspectionResult
    failed = Signal(str)

    def __init__(self, camera, parent=None):
        super().__init__(parent)
        self._camera = camera

    def run(self):
        try:
            result = inspect(self._camera)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.resultReady.emit(result)


class FocusWorker(QThread):
    """Runs autofocus alone (no exposure/defect steps) off the UI thread."""

    resultReady = Signal(object)  # inspection.AutofocusResult
    failed = Signal(str)

    def __init__(self, camera, parent=None):
        super().__init__(parent)
        self._camera = camera

    def run(self):
        try:
            result = autofocus(self._camera)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.resultReady.emit(result)


class InspectionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lightel Fiber Inspection")
        self.camera = None
        self.grabber: CameraGrabber | None = None
        self.inspect_worker: InspectWorker | None = None
        self.focus_worker: FocusWorker | None = None
        self._last_frame: np.ndarray | None = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        self.video_label = QLabel("Not connected")
        self.video_label.setMinimumSize(480, 360)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white;")
        layout.addWidget(self.video_label, stretch=3)

        panel = QVBoxLayout()
        layout.addLayout(panel, stretch=1)

        conn_row = QHBoxLayout()
        self.device_combo = QComboBox()
        self.refresh_button = QPushButton("Refresh")
        conn_row.addWidget(self.device_combo)
        conn_row.addWidget(self.refresh_button)
        panel.addLayout(conn_row)

        self.connect_button = QPushButton("Connect")
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.setEnabled(False)
        panel.addWidget(self.connect_button)
        panel.addWidget(self.disconnect_button)

        self.focus_button = QPushButton("Focus")
        self.focus_button.setEnabled(False)
        panel.addWidget(self.focus_button)

        self.inspect_button = QPushButton("Inspect")
        self.inspect_button.setEnabled(False)
        panel.addWidget(self.inspect_button)

        self.capture_button = QPushButton("Capture")
        self.capture_button.setEnabled(False)
        panel.addWidget(self.capture_button)

        result_group = QGroupBox("Result")
        form = QFormLayout(result_group)
        self.illum_label = QLabel("-")
        self.focus_label = QLabel("-")
        self.exposure_label = QLabel("-")
        self.defects_label = QLabel("-")
        self.passed_label = QLabel("-")
        form.addRow("Illumination:", self.illum_label)
        form.addRow("Focus:", self.focus_label)
        form.addRow("Exposure:", self.exposure_label)
        form.addRow("Defects:", self.defects_label)
        form.addRow("Result:", self.passed_label)
        panel.addWidget(result_group)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        panel.addWidget(self.status_label)
        panel.addStretch(1)

        self.refresh_button.clicked.connect(self.refresh_devices)
        self.connect_button.clicked.connect(self.connect_camera)
        self.disconnect_button.clicked.connect(self.disconnect_camera)
        self.focus_button.clicked.connect(self.run_focus)
        self.inspect_button.clicked.connect(self.run_inspection)
        self.capture_button.clicked.connect(self.capture_frame)

        self.refresh_devices()

    def refresh_devices(self):
        self.device_combo.clear()
        try:
            devices = find_devices()
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Device scan failed: {exc}")
            devices = []
        if not devices:
            self.device_combo.addItem("No cameras found", -1)
        else:
            for index in devices:
                self.device_combo.addItem(f"Camera {index}", index)

    def connect_camera(self):
        index = self.device_combo.currentData()
        if index is None or index < 0:
            self._set_status("No camera selected.")
            return
        camera = Di2000(log=False)
        try:
            camera.connect(index)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Connect failed: {exc}")
            return

        self.camera = camera
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(True)
        self.focus_button.setEnabled(True)
        self.inspect_button.setEnabled(True)
        self.device_combo.setEnabled(False)
        self._start_preview()
        self._set_status(f"Connected to camera {index}.")

    def disconnect_camera(self):
        self._stop_preview()
        if self.camera is not None:
            self.camera.disconnect()
        self.camera = None
        self.connect_button.setEnabled(True)
        self.disconnect_button.setEnabled(False)
        self.focus_button.setEnabled(False)
        self.inspect_button.setEnabled(False)
        self.device_combo.setEnabled(True)
        self.video_label.setText("Not connected")
        self._set_status("Disconnected.")

    def _start_preview(self):
        if self.camera is None:
            return
        self.grabber = CameraGrabber(self.camera)
        self.grabber.frameReady.connect(self._show_frame)
        self.grabber.error.connect(self._on_grabber_error)
        self.grabber.start()

    def _stop_preview(self):
        if self.grabber is not None:
            self.grabber.stop()
            self.grabber = None

    def _on_grabber_error(self, message: str):
        self._set_status(f"Camera error: {message}")
        self.disconnect_camera()

    def _show_frame(self, frame: np.ndarray):
        self._set_pixmap(frame)

    def _set_pixmap(self, frame: np.ndarray):
        self._last_frame = frame
        self.capture_button.setEnabled(True)
        pixmap = QPixmap.fromImage(frame_to_qimage(frame))
        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def capture_frame(self):
        """Save whatever is currently displayed -- live preview or the
        last inspection's annotated result -- to a file the user picks."""
        if self._last_frame is None:
            self._set_status("No frame to capture yet.")
            return
        default_name = f"fiber_capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save capture", default_name, "PNG Image (*.png);;JPEG Image (*.jpg)"
        )
        if not path:
            return
        if not cv2.imwrite(path, self._last_frame):
            self._set_status(f"Failed to save image to {path}")
            return
        self._set_status(f"Saved capture to {path}")

    def _start_camera_task(self, status: str):
        """Common setup for any task that has exclusive use of the camera."""
        self._stop_preview()
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(False)
        self.focus_button.setEnabled(False)
        self.inspect_button.setEnabled(False)
        self._set_status(status)

    def _resume_ui(self):
        """Common teardown to re-enable buttons and resume live preview."""
        connected = self.camera is not None
        self.connect_button.setEnabled(not connected)
        self.disconnect_button.setEnabled(connected)
        self.focus_button.setEnabled(connected)
        self.inspect_button.setEnabled(connected)
        if connected:
            self._start_preview()

    def run_focus(self):
        if self.camera is None:
            return
        self._start_camera_task("Focusing...")
        self.focus_worker = FocusWorker(self.camera)
        self.focus_worker.resultReady.connect(self._on_focus_result)
        self.focus_worker.failed.connect(self._on_focus_failed)
        self.focus_worker.start()

    def _on_focus_result(self, result):
        self.focus_label.setText(f"score={result.score:.1f}, converged={result.converged} ({result.method})")
        self._set_status("Focus complete.")
        self.focus_worker = None
        self._resume_ui()

    def _on_focus_failed(self, message: str):
        self._set_status(f"Focus failed: {message}")
        self.focus_worker = None
        self._resume_ui()

    def run_inspection(self):
        if self.camera is None:
            return
        self._start_camera_task("Inspecting (autofocus/autoexpose can take several seconds)...")
        self.inspect_worker = InspectWorker(self.camera)
        self.inspect_worker.resultReady.connect(self._on_inspect_result)
        self.inspect_worker.failed.connect(self._on_inspect_failed)
        self.inspect_worker.start()

    def _on_inspect_result(self, result):
        self._set_pixmap(draw_result(result.frame, result))

        if result.illumination is not None:
            self.illum_label.setText(f"{result.illumination.mode} ({result.illumination.confidence:.2f})")
        else:
            self.illum_label.setText("fiber end not located")

        self.focus_label.setText(
            f"score={result.autofocus.score:.1f}, converged={result.autofocus.converged} ({result.autofocus.method})"
        )

        if result.autoexpose is not None:
            self.exposure_label.setText(
                f"mean={result.autoexpose.quality.mean:.1f}, converged={result.autoexpose.converged}"
            )
        else:
            self.exposure_label.setText("-")

        self.defects_label.setText(f"{len(result.defects)} ({result.defect_area_fraction:.2%} area)")
        self.passed_label.setText("PASS" if result.passed else "FAIL")
        self.passed_label.setStyleSheet(
            "color: green; font-weight: bold;" if result.passed else "color: red; font-weight: bold;"
        )
        self._set_status("Inspection complete.")
        self.inspect_worker = None
        self._resume_ui()

    def _on_inspect_failed(self, message: str):
        self._set_status(f"Inspection failed: {message}")
        self.inspect_worker = None
        self._resume_ui()

    def _set_status(self, message: str):
        self.status_label.setText(message)

    def closeEvent(self, event):  # noqa: N802 - Qt override
        self._stop_preview()
        if self.focus_worker is not None:
            self.focus_worker.wait()
        if self.inspect_worker is not None:
            self.inspect_worker.wait()
        if self.camera is not None:
            self.camera.disconnect()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = InspectionWindow()
    window.resize(960, 600)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
