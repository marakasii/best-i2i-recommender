from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from solution.check_submission import check_hashes
from solution.reproduce import digest


class SubmissionTests(unittest.TestCase):
    def test_hashes_require_both_original_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums = root / "SHA256SUMS"
            lines = []
            for name in ("answer.csv", "answer_extra.csv"):
                path = root / name
                path.write_bytes(name.encode())
                lines.append(f"{digest(path)}  {name}\n")
            sums.write_text("".join(lines))
            check_hashes(root, sums)
            for invalid in [lines[:1], lines + lines[:1], lines[::-1] + ["x  unknown\n"]]:
                sums.write_text("".join(invalid))
                with self.assertRaises(ValueError):
                    check_hashes(root, sums)
            sums.write_text("".join(lines))
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "answer_extra"):
                check_hashes(root, sums)
