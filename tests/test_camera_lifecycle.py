import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from video_blur import camera
from video_blur.studio.live import LiveSession
from video_blur.studio.server import Studio, StudioHandler


FRAME = np.zeros((24, 32, 3), dtype=np.uint8)


class Capture:
    def __init__(self, reads):
        self.reads = iter(reads)
        self.released = 0
        self.release_thread = None

    def read(self):
        result = next(self.reads)
        if callable(result):
            result = result()
        if isinstance(result, Exception):
            raise result
        return result

    def release(self):
        self.released += 1
        self.release_thread = threading.current_thread()


class CameraLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.mkdir = patch.object(Path, 'mkdir')
        self.mkdir.start()
        self.addCleanup(self.mkdir.stop)
        self.session = LiveSession(Path('synthetic'), {'record': True})
        self.writer = Mock()
        self.detector = Mock()
        self.detector.detect.return_value = (True, None)

    def run_session(self, capture, **overrides):
        patches = [
            patch('video_blur.camera.open_capture', return_value=capture),
            patch('video_blur.camera.build_detector', return_value=self.detector),
            patch('video_blur.camera.open_writer', return_value=self.writer),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        for target, value in overrides.items():
            item = patch('video_blur.camera.' + target, side_effect=value)
            item.start()
            self.addCleanup(item.stop)
        self.session.thread.start()
        return self.session

    def join(self):
        self.session.thread.join(2)
        self.assertFalse(self.session.thread.is_alive())

    def test_initial_read_failure_and_exception_release_capture(self):
        for result in [(False, None), RuntimeError('read exploded')]:
            with self.subTest(result=result):
                session = LiveSession(Path('synthetic'), {})
                cap = Capture([result])
                with patch('video_blur.camera.open_capture', return_value=cap):
                    session.run()
                self.assertEqual(session.snapshot()['state'], 'error')
                self.assertEqual(session.snapshot()['phase'], 'initialization')
                self.assertEqual(cap.released, 1)

    def test_resize_failure_releases_capture(self):
        cap = Capture([(True, FRAME)])
        self.run_session(cap, resize_for_detection=ValueError('bad frame'))
        self.join()
        self.assertEqual(self.session.state, 'error')
        self.assertEqual(cap.released, 1)
        self.writer.release.assert_not_called()

    def test_failed_read_after_frame_is_runtime_error_and_cleans_up(self):
        cap = Capture([(True, FRAME.copy()), (True, FRAME.copy()), (False, None)])
        self.run_session(cap)
        self.join()
        snap = self.session.snapshot()
        self.assertEqual((snap['state'], snap['phase']), ('error', 'capture'))
        self.assertIn('durante a captura', snap['message'])
        self.assertIsNone(snap['recording']['download'])
        self.assertEqual(cap.released, 1)
        self.writer.write.assert_called_once()
        self.writer.release.assert_called_once()
        self.assertEqual(self.session.next_frame(0), (None, None))

    def test_stop_during_read_waits_for_owner_and_discards_frame(self):
        entered, proceed = threading.Event(), threading.Event()
        def blocked_read():
            entered.set()
            if not proceed.wait(2):
                raise RuntimeError('test timeout')
            return True, FRAME.copy()
        cap = Capture([(True, FRAME.copy()), blocked_read])
        self.run_session(cap)
        try:
            self.assertTrue(entered.wait(2))
            self.session.stop_capture()
            self.session.stop_capture()
            self.assertEqual(self.session.snapshot()['state'], 'stopping')
            self.assertEqual(self.session.next_frame(0), (None, None))
            self.assertEqual(cap.released, 0)
            with self.assertRaises(ValueError):
                studio = Studio(Path('synthetic'))
                studio.live = self.session
                studio.start_live({})
        finally:
            proceed.set()
        self.join()
        self.assertEqual(self.session.state, 'stopped')
        self.assertEqual(cap.release_thread, self.session.thread)
        self.writer.write.assert_not_called()
        self.writer.release.assert_called_once()
        self.session.stop_capture()
        self.assertEqual(self.session.state, 'stopped')

    def test_shutdown_waits_for_capture_thread_to_release_resources(self):
        entered, proceed = threading.Event(), threading.Event()
        def blocked_read():
            entered.set()
            if not proceed.wait(5):
                raise RuntimeError('test timeout')
            return True, FRAME.copy()
        cap = Capture([(True, FRAME.copy()), blocked_read])
        self.run_session(cap)
        studio = Studio(Path('synthetic'))
        studio.live = self.session
        closer = threading.Thread(target=studio.close)
        try:
            self.assertTrue(entered.wait(2))
            closer.start()
            self.assertTrue(self.session.stop.wait(2))
            self.assertTrue(closer.is_alive())
            self.assertEqual(cap.released, 0)
        finally:
            proceed.set()
        closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertEqual(cap.release_thread, self.session.thread)
        self.writer.release.assert_called_once()

    def test_failed_inflight_read_takes_precedence_over_stop(self):
        entered, proceed = threading.Event(), threading.Event()
        def failed_read():
            entered.set()
            if not proceed.wait(2):
                raise RuntimeError('test timeout')
            return False, None
        cap = Capture([(True, FRAME), failed_read])
        self.run_session(cap)
        try:
            self.assertTrue(entered.wait(2))
            self.session.stop_capture()
        finally:
            proceed.set()
        self.join()
        self.assertEqual(self.session.state, 'error')
        self.assertEqual(cap.released, 1)
        self.writer.release.assert_called_once()

    def test_stop_during_processing_skips_publish_and_write(self):
        cap = Capture([(True, FRAME.copy()), (True, FRAME.copy())])
        def detect(_frame):
            self.session.stop_capture()
            return True, None
        self.detector.detect.side_effect = detect
        self.run_session(cap)
        self.join()
        self.assertEqual(self.session.state, 'stopped')
        self.assertEqual(self.session.sequence, 0)
        self.writer.write.assert_not_called()
        self.writer.release.assert_called_once()
        self.assertEqual(cap.released, 1)

    def test_stop_before_start_does_not_open_camera(self):
        self.session.stop_capture()
        with patch('video_blur.camera.open_capture') as open_capture:
            self.session.run()
        open_capture.assert_not_called()
        self.assertEqual(self.session.state, 'stopped')

    def test_failed_backends_and_writer_are_released(self):
        first, second = Mock(), Mock()
        first.isOpened.return_value = False
        second.isOpened.return_value = False
        with patch('video_blur.camera.cv2.VideoCapture', side_effect=[first, second]):
            with self.assertRaises(RuntimeError):
                camera.open_capture(0, 1280, 720)
        first.release.assert_called_once()
        second.release.assert_called_once()
        writer = Mock()
        writer.isOpened.return_value = False
        with patch('video_blur.camera.cv2.VideoWriter', return_value=writer):
            with self.assertRaises(RuntimeError):
                camera.open_writer('x.mp4', 30, 32, 24)
        writer.release.assert_called_once()

    def test_new_session_can_start_after_failure(self):
        studio = Studio(Path('synthetic'))
        first = Capture([(False, None)])
        second = Capture([(True, FRAME), (False, None)])
        with patch('video_blur.camera.open_capture', side_effect=[first, second]), \
             patch('video_blur.camera.build_detector', return_value=self.detector):
            studio.start_live({})
            old = studio.live
            old.thread.join(2)
            self.assertEqual(old.state, 'error')
            studio.start_live({})
            current = studio.live
            current.thread.join(2)
        self.assertIsNot(old, current)
        self.assertFalse(current.thread.is_alive())
        self.assertEqual(current.state, 'error')
        self.assertEqual(current.phase, 'capture')
        self.assertEqual((first.released, second.released), (1, 1))

    def test_cli_q_stops_normally_and_cleans_up(self):
        cap = Capture([(True, FRAME.copy()), (True, FRAME.copy())])
        with patch('video_blur.camera.open_capture', return_value=cap), \
             patch('video_blur.camera.build_detector', return_value=self.detector), \
             patch('video_blur.camera.open_writer', return_value=self.writer), \
             patch('video_blur.camera.cv2.imshow'), \
             patch('video_blur.camera.cv2.waitKey', return_value=ord('q')), \
             patch('video_blur.camera.cv2.destroyAllWindows') as destroy:
            camera.run_realtime(self.session.args)
        self.assertEqual(cap.released, 1)
        self.writer.write.assert_called_once()
        self.writer.release.assert_called_once()
        destroy.assert_called_once()

    def test_http_stream_returns_when_session_stops(self):
        handler = Mock()
        handler.command = 'GET'
        live = Mock()
        live.thread.is_alive.return_value = True
        live.next_frame.side_effect = [(1, b'jpeg'), (None, None)]
        StudioHandler.live_stream(handler, live)
        self.assertEqual(live.next_frame.call_count, 2)
        self.assertEqual(handler.wfile.write.call_count, 3)

    def test_writer_initialization_failure_releases_capture(self):
        cap = Capture([(True, FRAME)])
        with patch('video_blur.camera.open_capture', return_value=cap), \
             patch('video_blur.camera.build_detector', return_value=self.detector), \
             patch('video_blur.camera.open_writer', side_effect=RuntimeError('writer failed')):
            self.session.run()
        self.assertEqual(self.session.state, 'error')
        self.assertEqual(self.session.phase, 'initialization')
        self.assertEqual(cap.released, 1)

    def test_writer_release_failure_still_releases_capture(self):
        cap = Capture([(True, FRAME), (False, None)])
        self.writer.release.side_effect = RuntimeError('release failed')
        self.run_session(cap)
        self.join()
        self.assertEqual(cap.released, 1)
        self.assertEqual(self.session.state, 'error')


if __name__ == '__main__':
    unittest.main()
