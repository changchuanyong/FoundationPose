"""Latest-only preview worker tests without ROS, CUDA, or a GUI."""

import time
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
from fdpose_perception.preview import CameraPreviewWorker, PreviewOverlayState


class FakeCamera:
    def __init__(self):
        self.revision = 0

    def read_latest_color(self, last_revision, timeout=0.1):
        deadline = time.monotonic() + timeout
        while self.revision <= last_revision and time.monotonic() < deadline:
            time.sleep(0.001)
        if self.revision <= last_revision:
            return None
        return np.zeros((4, 6, 3), dtype=np.uint8), self.revision, float(self.revision)


class FakePreview:
    def __init__(self):
        self.frames = []
        self.closed = False

    def present_camera(self, rgb, status, *, source, target, overlay):
        self.frames.append((rgb.copy(), status, source, target, overlay))
        return True


class PreviewWorkerTests(unittest.TestCase):
    def test_worker_uses_latest_color_without_read_frame(self):
        camera = FakeCamera()
        preview = FakePreview()
        overlay = PreviewOverlayState()
        worker = CameraPreviewWorker(camera, preview, overlay, fps=60)
        worker.start()
        try:
            for revision in range(1, 5):
                camera.revision = revision
                time.sleep(0.01)
            time.sleep(0.05)
        finally:
            worker.close()
        self.assertGreaterEqual(len(preview.frames), 1)
        revisions = [frame[2][0] for frame in preview.frames]
        self.assertEqual(revisions, sorted(set(revisions)))
        self.assertEqual(revisions[-1], camera.revision)

    def test_overlay_state_is_cleared_without_stale_image(self):
        overlay = PreviewOverlayState()
        overlay.update(image=np.ones((2, 2, 3), dtype=np.uint8), status="Tracking")
        self.assertTrue(overlay.snapshot().visible)
        overlay.clear("Pose lost")
        state = overlay.snapshot()
        self.assertFalse(state.visible)
        self.assertIsNone(state.image)
        self.assertEqual(state.status, "Pose lost")


if __name__ == "__main__":
    unittest.main(verbosity=2)
