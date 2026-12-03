import shutil
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from video_blur.studio.live import LiveSession, validate_recording
from video_blur.studio.server import Studio, StudioHandler


FRAME = np.full((48, 64, 3), 90, dtype=np.uint8)


class SyntheticCapture:
    def __init__(self, final_read):
        self.reads = 0
        self.final_read = final_read
        self.released = False

    def read(self):
        self.reads += 1
        if self.reads <= 4:
            return True, FRAME.copy()
        return self.final_read()

    def release(self):
        self.released = True


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(__file__).resolve().parent / ('recording-test-' + uuid4().hex)
        self.directory.mkdir()
        self.addCleanup(shutil.rmtree, self.directory)
        self.detector = Mock()
        self.detector.detect.return_value = (True, None)

    def run_live(self, studio, capture):
        with patch('video_blur.camera.open_capture', return_value=capture), \
             patch('video_blur.camera.build_detector', return_value=self.detector):
            studio.start_live({'record': True})
            session = studio.live
            session.thread.join(10)
            self.assertFalse(session.thread.is_alive())
        self.assertTrue(capture.released)
        return session

    def test_real_interrupted_recording_and_subsequent_normal_session(self):
        studio = Studio(self.directory)
        first = self.run_live(studio, SyntheticCapture(lambda: (False, None)))
        first_snap = first.snapshot()
        self.assertEqual(first_snap['state'], 'error')
        self.assertEqual(first_snap['recording']['state'], 'partial')
        self.assertEqual(first.written_frames, 3)
        self.assertTrue(validate_recording(first.recording, 3))
        first_bytes = first.recording.read_bytes()
        old_link = first_snap['recording']['download']

        def stop_and_return():
            studio.live.stop_capture()
            return True, FRAME.copy()

        second = self.run_live(studio, SyntheticCapture(stop_and_return))
        self.assertEqual(second.snapshot()['state'], 'stopped')
        self.assertEqual(second.snapshot()['recording']['state'], 'complete')
        self.assertTrue(validate_recording(second.recording, 3))
        self.assertNotEqual(first.recording, second.recording)
        self.assertEqual(first.recording.read_bytes(), first_bytes)
        records = studio.live_snapshot()['recordings']
        self.assertEqual([r['state'] for r in records], ['partial', 'complete'])
        self.assertEqual(records[0]['download'], old_link)

        handler = Mock()
        handler.server.studio = studio
        StudioHandler.get(handler, old_link, {})
        handler.file.assert_called_once_with(first.recording, 'camera_anonimizada.mp4')

    def test_nonempty_invalid_file_and_wrong_frame_count_are_rejected(self):
        invalid = self.directory / 'invalid.mp4'
        invalid.write_bytes(b'not an mp4, despite being nonempty')
        self.assertFalse(validate_recording(invalid, 1))
        valid = self.directory / 'valid.mp4'
        writer = cv2.VideoWriter(str(valid), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
        self.assertTrue(writer.isOpened(), 'MP4 writer unavailable in test environment')
        writer.write(FRAME)
        writer.release()
        self.assertTrue(validate_recording(valid, 1))
        self.assertFalse(validate_recording(valid, 2))
        self.assertFalse(validate_recording(valid, 0))

    def test_invalid_recording_is_not_offered(self):
        session = LiveSession(self.directory / uuid4().hex, {'record': True})
        def fake_run(args, view):
            view.writer_started()
            view.frame_written()
            session.recording.write_bytes(b'bad video')
            view.writer_finalized(None)
        with patch('video_blur.studio.live._run_realtime', side_effect=fake_run):
            session.run()
        self.assertEqual(session.snapshot()['state'], 'stopped')
        self.assertEqual(session.snapshot()['recording']['state'], 'invalid')
        self.assertIsNone(session.snapshot()['recording']['download'])

    def test_finalization_failure_does_not_erase_capture_failure(self):
        session = LiveSession(self.directory / uuid4().hex, {'record': True})
        writer = Mock()
        writer.release.side_effect = RuntimeError('writer release failed')
        cap = SyntheticCapture(lambda: (False, None))
        with patch('video_blur.camera.open_capture', return_value=cap), \
             patch('video_blur.camera.build_detector', return_value=self.detector), \
             patch('video_blur.camera.open_writer', return_value=writer), \
             patch('video_blur.studio.live.validate_recording') as validate:
            session.run()
        snap = session.snapshot()
        self.assertEqual(snap['state'], 'error')
        self.assertIn('durante a captura', snap['message'])
        self.assertEqual(snap['recording']['state'], 'error')
        self.assertIsNone(snap['recording']['download'])
        self.assertIn('writer release failed', snap['recording']['message'])
        validate.assert_not_called()
        self.assertTrue(cap.released)

    def test_finalization_failure_after_stop_is_recording_error(self):
        session = LiveSession(self.directory / uuid4().hex, {'record': True})
        writer = Mock()
        writer.release.side_effect = RuntimeError('release failed')
        def stop_and_return():
            session.stop_capture()
            return True, FRAME.copy()
        cap = SyntheticCapture(stop_and_return)
        with patch('video_blur.camera.open_capture', return_value=cap), \
             patch('video_blur.camera.build_detector', return_value=self.detector), \
             patch('video_blur.camera.open_writer', return_value=writer):
            session.run()
        self.assertEqual(session.snapshot()['state'], 'stopped')
        self.assertEqual(session.snapshot()['recording']['state'], 'error')
        self.assertIsNone(session.snapshot()['recording']['download'])
        self.assertTrue(cap.released)


if __name__ == '__main__':
    unittest.main()
