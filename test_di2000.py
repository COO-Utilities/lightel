"""Tests for the Lightel DI-2000 driver."""

import sys
from unittest.mock import MagicMock, patch

import cv2
import pytest

import di2000
from di2000 import AutofocusStatus, Di2000, find_devices


@patch("di2000.cv2.VideoCapture")
def test_find_devices(mock_video_capture):
    first = MagicMock()
    first.isOpened.return_value = True
    second = MagicMock()
    second.isOpened.return_value = False
    mock_video_capture.side_effect = [first, second]

    assert find_devices(max_devices=2) == [0]
    first.release.assert_called_once()
    second.release.assert_called_once()


@patch("di2000.cv2.VideoCapture")
def test_connect_read_and_disconnect(mock_video_capture):
    capture = mock_video_capture.return_value
    capture.isOpened.return_value = True
    frame = object()
    capture.read.return_value = (True, frame)
    inspector = Di2000(log=False)

    inspector.connect(2)
    assert inspector.is_connected()
    assert inspector.read_frame() is frame

    inspector.disconnect()
    capture.release.assert_called_once()
    assert not inspector.is_connected()


@patch("di2000.cv2.VideoCapture")
def test_camera_properties(mock_video_capture):
    capture = mock_video_capture.return_value
    capture.isOpened.return_value = True
    capture.set.return_value = True
    capture.get.return_value = 1.0
    inspector = Di2000(log=False)
    inspector.connect()

    assert inspector.set_autofocus(True)
    capture.set.assert_called_with(cv2.CAP_PROP_AUTOFOCUS, 1.0)
    assert inspector.get_property(cv2.CAP_PROP_AUTOFOCUS) == 1.0


def test_operations_require_connection():
    inspector = Di2000(log=False)
    with pytest.raises(RuntimeError, match="not connected"):
        inspector.read_frame()


@patch("di2000.cv2.VideoCapture")
@patch("di2000._uvc_xu_query")
def test_get_capture_button_pressed(mock_query, mock_video_capture):
    mock_video_capture.return_value.isOpened.return_value = True
    inspector = Di2000(log=False)
    inspector.connect(2)

    mock_query.return_value = b"\x00"
    assert inspector.get_capture_button_pressed() is False

    mock_query.return_value = b"\x01"
    assert inspector.get_capture_button_pressed() is True
    args, _ = mock_query.call_args
    assert args[:4] == ("/dev/video2", di2000.PROBE_EXTENSION_UNIT_ID, di2000.XU_PROBE_CAP_ID, 0x81)


@patch("di2000.cv2.VideoCapture")
@patch("di2000._uvc_xu_query")
def test_trigger_autofocus(mock_query, mock_video_capture):
    mock_video_capture.return_value.isOpened.return_value = True
    inspector = Di2000(log=False)
    inspector.connect(0)

    inspector.trigger_autofocus()
    args, _ = mock_query.call_args
    assert args[:4] == ("/dev/video0", di2000.PROBE_EXTENSION_UNIT_ID, di2000.XU_PROBE_TRG_ID, 0x01)


@patch("di2000.cv2.VideoCapture")
@patch("di2000._uvc_xu_query")
def test_get_autofocus_status(mock_query, mock_video_capture):
    mock_video_capture.return_value.isOpened.return_value = True
    inspector = Di2000(log=False)
    inspector.connect(1)

    mock_query.return_value = b"\x03"
    assert inspector.get_autofocus_status() is AutofocusStatus.DONE_OK
    args, _ = mock_query.call_args
    assert args[:4] == ("/dev/video1", di2000.PROBE_EXTENSION_UNIT_ID, di2000.XU_PROBE_ASF_ID, 0x81)


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="exercises the non-Linux guard specifically")
def test_uvc_xu_query_raises_clearly_on_non_linux_platforms():
    # Real (unmocked) low-level helper: this dev/test environment isn't
    # Linux, so it must raise a clear error rather than attempting an
    # ioctl that doesn't exist here.
    with pytest.raises(RuntimeError, match="Linux"):
        di2000._uvc_xu_query("/dev/video0", di2000.PROBE_EXTENSION_UNIT_ID, di2000.XU_PROBE_CAP_ID, 0x81, 1)
