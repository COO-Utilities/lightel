"""Tests for the Lightel DI-2000 driver."""

from unittest.mock import MagicMock, patch

import cv2
import pytest

from di2000 import Di2000, find_devices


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
