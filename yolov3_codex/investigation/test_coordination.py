"""No SSH/GPU tests: exercise lock scripts on temporary local paths only."""
import copy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from board_access import BoardLock, codex_directory
from final_kpi import validate_kpi


def local_lock(path, purpose="test", wait_seconds=0):
    with patch("board_access.LOCK_DIR", str(path)):
        board = BoardLock("unused-test-host", purpose, wait_seconds=wait_seconds)
    board._call = lambda command, **kwargs: subprocess.run(["bash", "-c", command], **kwargs)
    return board


class Coordination(unittest.TestCase):
    def test_directory_lock_excludes_others_and_cleans_failed_job(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            first = local_lock(path)
            with first:
                owner = (path / "owner").read_text()
                second = local_lock(path, "other")
                with self.assertRaises(TimeoutError):
                    second.acquire()
                self.assertEqual((path / "owner").read_text(), owner)
                with self.assertRaises(subprocess.CalledProcessError):
                    first.run(["sh", "-c", "exit 7"], seconds=2)
                self.assertFalse((path / "job.pid").exists())
            self.assertFalse(path.exists())

    def test_refuse_release_after_ownership_change_or_active_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            first = local_lock(path).acquire()
            (path / "job.pid").write_text("123\n")
            with self.assertRaises(RuntimeError):
                first.release()
            self.assertTrue(path.exists())
            (path / "job.pid").unlink()
            (path / "owner").write_text("claude another job\n")
            with self.assertRaises(RuntimeError):
                first.release()
            self.assertTrue(path.exists())

    def test_raw_job_requires_lock_and_protected_path_is_rejected(self):
        with self.assertRaises(RuntimeError):
            BoardLock("unused", "test").run(["true"])
        for path in ["/SD_Card_Backup/YoloV3", "/tmp/codex", "/SD_Card_Backup/Codex/../YoloV3"]:
            with self.assertRaises(ValueError):
                codex_directory(path)

    def test_gpu_training_fails_before_torch_without_user_approval(self):
        from train_trial import train
        with self.assertRaisesRegex(RuntimeError, "Ask the user"):
            train({}, {}, "unused.pt", "unused-out", 1, 17)

    def test_other_detector_family_is_rejected_before_training(self):
        from train_trial import train
        with self.assertRaisesRegex(ValueError, "YOLOv3 only"):
            train({"family": "v8"}, {}, "unused.pt", "unused-out", 1, 17, device="cpu")

    def test_common_kpi_rejects_contention_or_skipped_images(self):
        good = {"tag": "codex", "images": 5000, "contention": {"clean": True, "other_inference_processes": []},
                "settings": {"conf_thres": .001, "iou_thres": .45, "max_det": 300, "subset": 0,
                             "corrupt": "clean", "class_offset": 0, "arch": "v3"}}
        self.assertEqual(validate_kpi(good), [])
        bad = copy.deepcopy(good)
        bad["contention"]["other_inference_processes"] = ["another model"]
        self.assertTrue(validate_kpi(bad))
        bad = dict(good, images=4999)
        self.assertTrue(validate_kpi(bad))
        bad = copy.deepcopy(good)
        bad["settings"]["arch"] = "v8"
        self.assertTrue(validate_kpi(bad))


if __name__ == "__main__":
    unittest.main()
