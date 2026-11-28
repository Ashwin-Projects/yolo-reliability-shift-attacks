import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import phase2_rapid_readiness as readiness


class ReadinessTests(unittest.TestCase):
    def test_failure_records_stage_and_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "readiness"
            with patch.object(readiness, "SAVED", Path(tmp)), self.assertRaises(FileNotFoundError):
                readiness.run(None, out)
            failure, = json.loads((out / "failed_frames.json").read_bytes())
            log, = json.loads((out / "frame_log.json").read_bytes())
            self.assertEqual((failure["stage"], failure["sample_id"]), ("inputs", 1))
            self.assertEqual(failure["error_type"], "FileNotFoundError")
            self.assertTrue(failure["message"])
            self.assertEqual(log["status"], "failed")
