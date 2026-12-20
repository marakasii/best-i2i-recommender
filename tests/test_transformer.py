"""FAISS предыдущих этапов и PyTorch на macOS требуют разных OpenMP runtime."""
import subprocess
import sys
import unittest


class IsolatedTransformerTests(unittest.TestCase):
    def test_transformer(self):
        subprocess.run([sys.executable,"-m","unittest","transformer.test_transformer"],check=True)
