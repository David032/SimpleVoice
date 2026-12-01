import importlib
import io
import os
import sys
import tempfile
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
        self.client = TestClient(self.voice.app)
        self.moonshine.load_wav_file.reset_mock()
        self.voice.transcriber.reset_mock()
        self.voice.tts.reset_mock()

    def test_speech_transcribes_and_removes_upload(self):
        def load_upload(path):
            self.assertEqual(Path(path).read_bytes(), b"uploaded wav")
            return [0.1, -0.1], 16000

        self.moonshine.load_wav_file.side_effect = load_upload
        self.voice.transcriber.transcribe_without_streaming.return_value = SimpleNamespace(
            lines=[SimpleNamespace(text="hello"), SimpleNamespace(text="world")]
        )

        response = self.client.post(
            "/speech", files={"file": ("sample.wav", b"uploaded wav", "audio/wav")}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"generated_text": "hello world "})
        self.voice.transcriber.transcribe_without_streaming.assert_called_once_with(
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
        self.voice.transcriber.transcribe_without_streaming.assert_not_called()

    def test_text_returns_wav_and_removes_temporary_file(self):
        self.voice.tts.synthesize.return_value = ([0.0, 0.5, -0.5], 16000)
        with patch.object(self.voice.time, "time", return_value=12345):
            response = self.client.post("/text", params={"text": "hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertIn('filename="generated_speech_12345.wav"', response.headers["content-disposition"])
        self.voice.tts.synthesize.assert_called_once_with("hello")
        with wave.open(io.BytesIO(response.content), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            self.assertEqual(wav.getnframes(), 3)
            self.assertEqual(wav.readframes(3), b"\x00\x00\xff\x3f\x01\xc0")
        self.assertEqual(list(Path("tmp").iterdir()), [])

    def test_text_removes_temporary_file_when_writing_fails(self):
        self.voice.tts.synthesize.return_value = ([0.0], 16000)
        with patch.object(self.voice, "save_tuple_to_wav", side_effect=ValueError("write failed")):
            with self.assertRaisesRegex(ValueError, "write failed"):
                self.client.post("/text", params={"text": "hello"})
        self.assertEqual(list(Path("tmp").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
