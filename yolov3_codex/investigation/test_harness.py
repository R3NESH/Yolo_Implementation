"""Meaningful contracts: content leakage, metrics, pruning+KD training/export, no fake bitwidths."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from common import HERE, MODEL_ROOT, array_items, bootstrap, coco_score, data_identity, read, save, sha256


class Contracts(unittest.TestCase):
    def test_final_judge_requires_all_seeds_and_paired_uncertainty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            limits = read(HERE / "configs/limits.json")
            limits["latency_ceiling_ms"] = 50
            save(root / "limits.json", limits)
            board = {"heldout": True, "backend": "dpu", "mode": "serial", "model_sha256": "compiled",
                "metadata_sha256": "meta", "data_identity_sha256": "data", "preprocess": "letterbox", "conf": .001,
                "iou": .45, "latency_p95_ms": 20, "sustained_dataset_fps": 30,
                "predictions_sha256": "int8-preds", "metrics": {"map50": .6, "map5095": .4}}
            floating = dict(board, backend="torch", predictions_sha256="float-preds", metrics={"map50":.601,"map5095":.401})
            throughput = dict(board, mode="throughput", power={"joules_per_image": 1, "mean_selected_rails_w":10})
            record = {"compiler":{"pass": True, "sha256":"compiled"}, "board":board, "float":floating,
                "throughput":throughput, "entry":"fixture", "seed":17,
                "quantization_bootstrap":{"samples":1000,"float_predictions_sha256":"float-preds",
                    "int8_predictions_sha256":"int8-preds", "quantization_drop_95pct_interval":{"map50":[0,.002],"map5095":[0,.002]}}}
            save(root / "baseline.json", record)
            files=[]
            def rank():
                subprocess.run([sys.executable, str(HERE / "adjudicate.py"), "rank", "--deployments"] + files +
                    ["--limits",str(root/"limits.json"),"--baseline",str(root/"baseline.json"),"--out",str(root/"rank.json")],
                    check=True, stdout=subprocess.DEVNULL)
                return read(root/"rank.json")
            for seed in [17,29]:
                record["seed"]=seed
                path=root/str(seed)
                save(path,record); files.append(str(path))
            self.assertEqual(rank()["pareto_frontier"], [])
            record["seed"]=43
            save(root/"43",record); files.append(str(root/"43"))
            self.assertEqual(len(rank()["pareto_frontier"]), 1)
            record["quantization_bootstrap"]["quantization_drop_95pct_interval"]["map5095"]=[0,.02]
            save(root/"43",record)
            self.assertEqual(rank()["pareto_frontier"], [])

    def test_content_leakage_and_mount_independent_identity(self):
        from data_manifest import disjoint
        role = {"annotations_sha256": "a", "annotations": "/host/ann", "records": [{"id": 1, "sha256": "same", "group": "camera-a"}]}
        moved = dict(role, annotations="/board/ann")
        self.assertEqual(data_identity(role), data_identity(moved))
        with self.assertRaises(ValueError):
            disjoint({"train": role, "test": moved})
        moved = copy.deepcopy(role)
        moved["records"][0].update(sha256="different", group="camera-a")
        with self.assertRaises(ValueError):
            disjoint({"train": role, "test": moved})

    def test_exact_allocation_refuses_non_int8(self):
        from allocate import solve
        with self.assertRaises(ValueError):
            solve([{"name": "head", "options": [{"bit_width": 4, "cost_units": 1, "estimated_loss": 0}]}], 10)
        result = solve([{"name": "head", "options": [{"cost_units": 0, "estimated_loss": .2},
                      {"cost_units": 3, "estimated_loss": .01}]}], 3)
        self.assertEqual(result["surrogate_loss"], .01)

    def test_pareto_and_zero_added_latency(self):
        from adjudicate import dominates, gain_per_ms
        a = {"map5095": .5, "latency_p95_ms": 10, "joules_per_image": 1, "watts": 10, "fps": 30}
        b = dict(a, map5095=.4, latency_p95_ms=20)
        self.assertTrue(dominates(a, b))
        self.assertFalse(dominates(b, a))
        self.assertIsNone(gain_per_ms(.5, 10, .4, 10)["ap_pp_per_added_ms"])

    def test_full_decode_preserves_predictions_v3_and_v8(self):
        import numpy as np
        from common import configure_decode
        for family, channels, size in [("v3",255,416), ("v8",144,640)]:
            meta = {"family": family, "input_size": size, "category_ids": list(range(80)),
                    "strides": [8,16,32], "anchors_pixels": [[[10,13],[16,30],[33,23]],
                       [[30,61],[62,45],[59,119]],[[116,90],[156,198],[373,326]]]}
            yd = configure_decode(meta)
            feature = np.random.default_rng(17).normal(-2, 2, (13,13,channels)).astype(np.float32)
            before = yd.decode_grid(feature, conf_thresh=.1)
            yd = configure_decode(dict(meta, decode_policy="full_then_threshold"))
            after = yd.decode_grid(feature, conf_thresh=.1)
            for a, b in zip(before, after):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)

    def test_external_coco_perfect_and_empty_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            save(path, {"info": {}, "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
                "categories": [{"id": 1, "name": "target"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10,10,20,20], "area": 400, "iscrowd": 0}]})
            pred = [{"image_id": 1, "category_id": 1, "bbox": [10,10,20,20], "score": .99}]
            self.assertAlmostEqual(coco_score(path, pred, [1])["map5095"], 1)
            self.assertEqual(coco_score(path, [], [1])["map50"], 0)

    def test_cpu_one_step_pruning_kd_and_exported_raw_shapes(self):
        import torch
        from train_trial import train, restore_spatial_kernels
        from judge import TorchBackend
        from PIL import Image
        bootstrap()
        source = MODEL_ROOT / "weights/codex_yolov3_baseline_fp16.pt"
        if not source.exists():
            self.skipTest("copied 80-class checkpoint unavailable")
        from common import load_model
        m = load_model(source).eval()
        block = m.model[6][-1]
        x = torch.randn(1, block.cv2.conv.in_channels, 7, 7)
        with torch.no_grad():
            before = block(x)
            restore_spatial_kernels(m, [1,0,0])
            after = block(x)
        torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)
        del m, block
        categories = read(HERE / "results/development_audit.json")["checkpoints"][2]["names"]
        # Use canonical COCO IDs from the project decoder, not checkpoint's descriptive names.
        from common import configure_decode
        import sys
        sys.path.insert(0, str(MODEL_ROOT.parent / "host_vck190"))
        from yolo_decode import COCO_CAT_IDS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (80, 64), (100, 120, 200)).save(root / "a.png")
            annotation = {"info": {}, "images": [{"id": 1, "file_name": "a.png", "width": 80, "height": 64}],
                "categories": [{"id": cat, "name": str(cat)} for cat in COCO_CAT_IDS],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [16,12,30,28], "area": 840, "iscrowd": 0}]}
            save(root / "annotations.json", annotation)
            role = {"annotations": str(root / "annotations.json"), "images": str(root), "categories": annotation["categories"],
                    "records": [{"id": 1, "sha256": sha256(root / "a.png"), "group": "smoke-only"}]}
            config = read(HERE / "configs/base.json")
            config.update(input_size=64, batch_size=1, keep_fractions=[.5, .75, .5], restore_p3_p4_p5=[1,0,0])
            result = train(config, {"roles": {"train": role}}, source, root / "out", 60, 17, "cpu", 1)
            self.assertEqual(result["steps"], 1)
            self.assertTrue(result["pruning"])
            self.assertTrue(result["spatial_restoration"])
            self.assertLess(result["parameters"], 34528157)
            engine = TorchBackend(root / "out/model.pt", "cpu")
            import numpy as np
            outputs = engine([np.zeros((3,64,64), np.float32)])[0]
            self.assertEqual(sorted(o.shape for o in outputs), [(2,2,255), (4,4,255), (8,8,255)])


if __name__ == "__main__":
    bootstrap()
    unittest.main()
