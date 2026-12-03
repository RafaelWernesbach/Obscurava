import shutil
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from video_blur.studio.live import LiveSession, validate_recording
from video_blur.studio.server import Studio, StudioHandler, StudioServer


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

    def test_failed_start_keeps_previous_recording_and_no_empty_directory(self):
        studio = Studio(self.directory)
        previous = self.run_live(studio, SyntheticCapture(lambda: (False, None)))
        old_link = previous.snapshot()['recording']['download']
        with self.assertRaises(ValueError):
            studio.start_live({'camera': -1})
        self.assertIs(studio.live, previous)
        self.assertEqual(studio.live_snapshot()['recordings'][0]['download'], old_link)
        self.assertEqual(len(list(self.directory.iterdir())), 1)
        with patch('threading.Thread.start', side_effect=RuntimeError('start failed')):
            with self.assertRaisesRegex(RuntimeError, 'start failed'):
                studio.start_live({})
        self.assertIs(studio.live, previous)
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    def test_http_download_survives_new_session_and_old_frame_is_released(self):
        with StudioServer(self.directory) as server:
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            try:
                studio = server.studio
                first = self.run_live(studio, SyntheticCapture(lambda: (False, None)))
                self.assertIsNone(first.frame)
                url = server.url + first.snapshot()['recording']['download']
                expected = first.recording.read_bytes()
                with urlopen(url, timeout=5) as response:
                    self.assertEqual(response.read(), expected)
                    self.assertEqual(response.headers.get_content_type(), 'video/mp4')
                self.run_live(studio, SyntheticCapture(lambda: (False, None)))
                with urlopen(url, timeout=5) as response:
                    self.assertEqual(response.read(), expected)
                self.assertEqual(len(studio.live_recordings), 1)
                self.assertIsInstance(studio.live_recordings[first.id][0], Path)
            finally:
                server.shutdown()
                server.studio.close()
                server_thread.join(5)

    def test_repeated_unrecorded_sessions_do_not_retain_empty_directories(self):
        studio = Studio(self.directory)
        with patch('video_blur.camera.open_capture', side_effect=lambda *_: SyntheticCapture(lambda: (False, None))), \
             patch('video_blur.camera.build_detector', return_value=self.detector):
            for _ in range(5):
                studio.start_live({})
                studio.live.thread.join(5)
                self.assertFalse(studio.live.thread.is_alive())
        self.assertEqual(len(list(self.directory.iterdir())), 1)
        self.assertFalse(studio.live_recordings)
        self.assertIsNone(studio.live.frame)

    def test_validation_state_blocks_restart_until_validation_finishes(self):
        studio = Studio(self.directory)
        entered, proceed = threading.Event(), threading.Event()
        def fake_run(args, view):
            view.writer_started()
            view.frame_written()
            view.writer_finalized(None)
            raise RuntimeError('capture failed')
        def validate(*_):
            entered.set()
            if not proceed.wait(5):
                raise RuntimeError('test timeout')
            return True
        with patch('video_blur.studio.live._run_realtime', side_effect=fake_run), \
             patch('video_blur.studio.live.validate_recording', side_effect=validate):
            studio.start_live({'record': True})
            try:
                self.assertTrue(entered.wait(5))
                snap = studio.live_snapshot()
                self.assertEqual(snap['state'], 'error')
                self.assertEqual(snap['recording']['state'], 'validating')
                self.assertIsNone(snap['recording']['download'])
                with self.assertRaises(ValueError):
                    studio.start_live({})
            finally:
                proceed.set()
            studio.live.thread.join(5)
        self.assertEqual(studio.live.snapshot()['recording']['state'], 'partial')


if __name__ == '__main__':
    unittest.main()
