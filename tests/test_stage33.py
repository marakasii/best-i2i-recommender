"""FAISS и PyTorch на macOS могут загружать разные сборки OpenMP."""
import subprocess
import sys
import unittest


class ContextTests(unittest.TestCase):
    def test_context_models(self):
        # Так же, как при обучении в Colab, PyTorch запускается в своём процессе.
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "context_checks.py"],
            check=True,
        )
