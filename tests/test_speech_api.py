import importlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient


class SpeechApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moonshine = MagicMock()
        cls.moonshine.get_model_for_language.return_value = ("model", "architecture")
        cls.moonshine.TextToSpeech.return_value.language.return_value = cls.moonshine.TextToSpeech.return_value
        with patch.dict(sys.modules, {"moonshine_voice": cls.moonshine}):
            cls.voice = importlib.import_module("voice")

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("voice", None)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cwd = os.getcwd()
        os.chdir(self.directory.name)
        self.addCleanup(os.chdir, self.cwd)
        self.moonshine.load_wav_file.reset_mock()
        self.moonshine.reset_mock(return_value=True, side_effect=True)
        self.moonshine.get_model_for_language.return_value = ("model", "architecture")
        self.client = TestClient(self.voice.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.transcriber = self.voice.app.state.transcriber
        self.tts = self.voice.app.state.tts

    def test_speech_transcribes_and_removes_upload(self):
        def load_upload(path):
            self.assertEqual(Path(path).read_bytes(), b"uploaded wav")
            return [0.1, -0.1], 16000

        self.moonshine.load_wav_file.side_effect = load_upload
        self.transcriber.transcribe_without_streaming.return_value = SimpleNamespace(
            lines=[SimpleNamespace(text="hello"), SimpleNamespace(text="world")]
        )

        response = self.client.post(
            "/speech", files={"file": ("sample.wav", b"uploaded wav", "audio/wav")}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"generated_text": "hello world "})
        self.transcriber.transcribe_without_streaming.assert_called_once_with(
            [0.1, -0.1], sample_rate=16000, flags=0
        )
        self.assertFalse(Path("tmp/sample.wav").exists())

    def test_speech_rejects_invalid_upload(self):
        response = self.client.post(
            "/speech", files={"file": ("sample.txt", b"not audio", "text/plain")}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"error": "Invalid file type. Please upload a WAV file."})
        self.assertFalse(Path("tmp").exists())
        self.moonshine.load_wav_file.assert_not_called()
        self.transcriber.transcribe_without_streaming.assert_not_called()

    def test_text_returns_wav_and_removes_temporary_file(self):
        self.tts.synthesize.return_value = ([0.0, 0.5, -0.5], 16000)
        self.tts.voice.reset_mock()
        self.tts.close.reset_mock()
        self.tts.load.reset_mock()
        with patch.object(self.voice.time, "time", return_value=12345):
            response = self.client.post("/text", params={"text": "hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertIn('filename="generated_speech_12345.wav"', response.headers["content-disposition"])
        self.tts.synthesize.assert_called_once_with("hello")
        with wave.open(io.BytesIO(response.content), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            self.assertEqual(wav.getnframes(), 3)
            self.assertEqual(wav.readframes(3), b"\x00\x00\xff\x3f\x01\xc0")
        self.assertEqual(list(Path("tmp").iterdir()), [])
        self.tts.voice.assert_not_called()
        self.tts.close.assert_not_called()
        self.tts.load.assert_not_called()
        self.assertEqual(self.voice.app.state.tts_voice, self.voice.DEFAULT_TTS_VOICE)

    def test_voices_returns_supported_and_downloadable_voice_ids(self):
        voices = {
            "present": ["zipvoice_new_zealand_female"],
            "downloadable": ["kokoro_af_heart"],
        }
        with patch.object(self.voice, "list_tts_voices", return_value=voices) as list_voices:
            response = self.client.get("/voices")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), voices)
        list_voices.assert_called_once_with("en")

    def test_text_rejects_unsupported_voice(self):
        voices = {"present": [], "downloadable": ["kokoro_af_heart"]}
        with patch.object(self.voice, "list_tts_voices", return_value=voices):
            response = self.client.post(
                "/text", params={"text": "hello", "voice": "not-a-supported-voice"}
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("Unsupported voice", response.json()["detail"])
        self.tts.synthesize.assert_not_called()
        self.tts.close.assert_not_called()

    def test_text_switches_to_a_supported_voice(self):
        voices = {"present": [], "downloadable": ["kokoro_af_heart"]}
        self.tts.synthesize.return_value = ([0.0], 16000)
        self.tts.voice.reset_mock()
        self.tts.load.reset_mock()
        with patch.object(self.voice, "list_tts_voices", return_value=voices):
            response = self.client.post(
                "/text", params={"text": "hello", "voice": "kokoro_af_heart"}
            )

        self.assertEqual(response.status_code, 200)
        self.tts.close.assert_called_once_with()
        self.tts.voice.assert_called_once_with("kokoro_af_heart")
        self.tts.load.assert_called_once_with()
        self.tts.synthesize.assert_called_once_with("hello")
        self.assertEqual(self.voice.app.state.tts_voice, "kokoro_af_heart")

    def test_text_removes_temporary_file_when_writing_fails(self):
        self.tts.synthesize.return_value = ([0.0], 16000)
        with patch.object(self.voice, "save_tuple_to_wav", side_effect=ValueError("write failed")):
            with self.assertRaisesRegex(ValueError, "write failed"):
                self.client.post("/text", params={"text": "hello"})
        self.assertEqual(list(Path("tmp").iterdir()), [])

    def test_slow_inference_does_not_block_other_endpoints(self):
        started = threading.Event()
        release = threading.Event()

        def slow_synthesize(text):
            started.set()
            release.wait(5)
            return [0.0], 16000

        self.tts.synthesize.side_effect = slow_synthesize
        slow = threading.Thread(
            target=lambda: self.client.post("/text", params={"text": "hello"})
        )
        slow.start()
        self.addCleanup(slow.join)
        self.addCleanup(release.set)
        self.assertTrue(started.wait(5))

        began = time.monotonic()
        response = self.client.get("/ping")
        self.assertEqual(response.json(), "online")
        self.assertLess(time.monotonic() - began, 2)
        self.assertFalse(release.is_set())

    def test_import_does_not_load_models(self):
        sys.modules.pop("voice", None)
        moonshine = MagicMock()
        with patch.dict(sys.modules, {"moonshine_voice": moonshine}):
            importlib.import_module("voice")
        moonshine.get_model_for_language.assert_not_called()
        moonshine.Transcriber.assert_not_called()
        moonshine.TextToSpeech.assert_not_called()
        sys.modules["voice"] = self.voice

    def test_lifecycle_initializes_once_and_reports_ready(self):
        self.moonshine.get_model_for_language.assert_called_once_with("en")
        self.moonshine.Transcriber.assert_called_once()
        self.tts.load.assert_called_once()
        self.assertEqual(self.client.get("/ping").json(), "online")
        self.assertEqual(self.client.get("/ready").json(), "ready")

    def test_not_ready_before_startup_while_alive(self):
        client = TestClient(self.voice.app)  # lifespan not started
        self.voice.app.state.transcriber = None
        self.voice.app.state.tts = None
        self.assertEqual(client.get("/ping").status_code, 200)
        self.assertEqual(client.get("/ready").status_code, 503)
        self.assertEqual(client.post("/text", params={"text": "hi"}).status_code, 503)
        response = client.post("/speech", files={"file": ("a.wav", b"x", "audio/wav")})
        self.assertEqual(response.status_code, 503)

    def test_startup_failure_is_reported_and_teardown_unloads(self):
        self.moonshine.get_model_for_language.side_effect = RuntimeError("no model")
        with self.assertRaisesRegex(RuntimeError, "no model"):
            with TestClient(self.voice.app):
                pass
        self.assertIn("no model", self.voice.app.state.startup_error)
        self.assertIsNone(self.voice.app.state.transcriber)

    def test_shutdown_clears_models(self):
        with TestClient(self.voice.app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
        self.assertIsNone(self.voice.app.state.transcriber)
        self.assertIsNone(self.voice.app.state.tts)


if __name__ == "__main__":
    unittest.main()
