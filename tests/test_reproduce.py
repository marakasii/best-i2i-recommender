"""Проверка загрузки весов без сети и больших файлов."""
import io
import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from solution.reproduce import digest, install


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(chdir(tmp.name))
        for folder in ("configs", "solution/weights", "source"):
            Path(folder).mkdir(parents=True)
        self.config = Path("configs/extra75.json")
        self.config.write_text("{}")
        self.target = Path("artifacts/weights/model.cbm")
        self.checksum = digest(self.config)
        (Path("source") / self.checksum).write_bytes(self.config.read_bytes())
        self.manifest = Path("solution/weights/extra75.json")
        self.manifest.write_text(json.dumps({
            "files": {str(self.target): self.checksum}, "config_sha256": self.checksum}))

    def test_local_and_resume(self):
        self.assertEqual(install("extra75", "source"), self.config)
        install("extra75", "missing")
        self.target.write_bytes(b"other")
        with self.assertRaises(ValueError):
            install("extra75", "source")
        self.assertEqual(self.target.read_bytes(), b"other")

    @patch("solution.reproduce.urlopen")
    def test_download(self, download):
        download.side_effect = [io.BytesIO(b"bad"), io.BytesIO(b"{}")]
        with self.assertRaises(ValueError):
            install("extra75", "https://example.org")
        self.assertFalse(self.target.exists())
        install("extra75", "https://example.org")
        self.assertEqual(digest(self.target), self.checksum)

    def test_wrong_config(self):
        self.config.write_text('{"changed":true}')
        with self.assertRaises(ValueError):
            install("extra75", "source")
        self.assertFalse(self.target.exists())

    def test_default_submission(self):
        from solution.reproduce import main, PUBLIC_WEIGHTS
        Path("public_dataset").mkdir()
        for name in ("catalog", "history", "requests", "requests_extra"):
            Path(f"public_dataset/{name}.parquet").touch()
        for name in ("SHA256SUMS", "answer.csv", "answer_extra.csv"):
            Path(name).touch()
        with patch("solution.reproduce.install", return_value="configs/yeti65.json") as install, \
             patch("solution.reproduce.subprocess.run") as run:
            main([])
            install.assert_called_once_with("yeti65", PUBLIC_WEIGHTS)
            commands = [c.args[0] for c in run.call_args_list]
            self.assertEqual(len(commands), 4)
            self.assertIn("--no-cache", commands[2])
            self.assertEqual(commands[-1][-2:], ["solution.check_submission", "results/yeti65"])
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                main(["--output", "."])
            self.assertEqual(run.call_count, 4)
