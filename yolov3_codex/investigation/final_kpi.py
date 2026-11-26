"""Canonical Codex-vs-Claude comparison using the shared, unmodified board KPI harness.

Default is full COCO val2017, clean inputs, tag codex, conf .001, IoU .45, max_det 300.
No model inference or board connection occurs in --dry-run mode.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
import tarfile
import uuid
from board_access import BoardLock, codex_directory
from common import HERE, REPO, read, save, sha256

HARNESS_FILES = ["board_kpi_vck190.py", "board_eval_vck190.py", "failure_modes.py",
                 "yolo_decode.py", "yolov8_decode.py"]


def snapshot_harness(destination, source=None):
    """Don't capture a half-written cohort while the other agent edits the shared scripts."""
    source = Path(source) if source else REPO / "host_vck190"
    for _ in range(3):
        payload = {name: (source / name).read_bytes() for name in HARNESS_FILES}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
        if all(sha256(source / name) == hashes[name] for name in HARNESS_FILES):
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=False)
            for name, data in payload.items():
                (destination / name).write_bytes(data)
            return hashes
    raise RuntimeError("shared harness changed during snapshot; retry after its edits settle")


def validate_kpi(kpi):
    reasons = []
    if kpi.get("images") != 5000:
        reasons.append("expected all 5000 processed images")
    if kpi.get("tag") != "codex":
        reasons.append("tag is not codex")
    if not kpi.get("contention", {}).get("clean") or kpi.get("contention", {}).get("other_inference_processes"):
        reasons.append("contention detected or isolation evidence missing")
    settings = kpi.get("settings", {})
    for key, expected in {"conf_thres": .001, "iou_thres": .45, "max_det": 300,
                          "subset": 0, "corrupt": "clean", "class_offset": 0, "arch": "v3"}.items():
        if settings.get(key) != expected:
            reasons.append("wrong shared comparison setting: " + key)
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arch", choices=["v3"], default="v3", help="current scope: YOLOv3 only")
    parser.add_argument("--board-config", default=str(HERE / "configs/board.json"))
    parser.add_argument("--harness-dir", type=Path, default=REPO / "host_vck190", help="on original workstation, point to its shared host_vck190 folder")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file() or args.model.suffix != ".xmodel":
        parser.error("--model must be an existing compiled .xmodel")
    if args.seconds <= 0:
        parser.error("positive --seconds is required")
    config = read(args.board_config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or HERE / ("codex_final_kpi_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    run_id = sha256(args.model)[:12] + "_" + uuid.uuid4().hex[:8]
    remote = codex_directory(config["remote_root"] + "/codex_" + run_id)
    argv = ["python3", "board_kpi_vck190.py", "--model", "codex_model.xmodel", "--tag", "codex",
            "--out-dir", "kpi_codex", "--images", config["board_dev_images"],
            "--annotations", config["board_dev_annotations"], "--conf-thres", "0.001",
            "--iou-thres", "0.45", "--max-det", "300", "--arch", args.arch]
    plan = {"family": "v3", "dry_run": args.dry_run, "ssh_host": config["ssh_host"], "remote_working_directory": remote,
            "lock_directory": "/tmp/vck190.lock", "argv": argv, "model_sha256": sha256(args.model),
            "source_model": str(args.model.resolve()), "harness_files": HARNESS_FILES, "harness_source": str(args.harness_dir.resolve()),
            "comparison": "all 5000 public COCO val2017 images; not an untouched field-test claim"}
    save(out / "codex_plan.json", plan)
    if args.dry_run:
        print("DRY RUN; no SSH or model execution:", out / "codex_plan.json")
        return
    host = config["ssh_host"]
    with BoardLock(host, "shared KPI " + run_id) as board:
        # Snapshot after obtaining the turn, so waiting does not leave an old harness snapshot.
        hashes = snapshot_harness(out / "codex_harness_snapshot", args.harness_dir)
        plan["harness_sha256"] = hashes
        save(out / "codex_plan.json", plan)
        board.run(["mkdir", "-p", remote], seconds=30)
        sources = [(out / "codex_harness_snapshot" / name, name) for name in HARNESS_FILES]
        sources += [(args.model, "codex_model.xmodel"), (out / "codex_plan.json", "codex_plan.json")]
        for source, name in sources:
            subprocess.run(["scp", "-O", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                            str(source), host + ":" + remote + "/" + name], check=True, timeout=180)
        with (out / "codex_board_stdout.log").open("w") as log:
            board.run(argv, cwd=remote, seconds=args.seconds, stdout=log, stderr=subprocess.STDOUT)
        # Compress only our newly generated results; no reads/writes to Claude's KPI folders.
        board.run(["tar", "-czf", "codex_results.tar.gz", "kpi_codex", "codex_plan.json"], cwd=remote, seconds=600)
        subprocess.run(["scp", "-O", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        host + ":" + remote + "/codex_results.tar.gz", str(out / "codex_results.tar.gz")],
                       check=True, timeout=300)
    with tarfile.open(out / "codex_results.tar.gz", "r:gz") as archive:
        handle = archive.extractfile("kpi_codex/kpi.json")
        if handle is None:
            raise ValueError("shared harness produced no kpi.json")
        import json
        kpi = json.load(handle)
    save(out / "codex_kpi.json", kpi)
    errors = validate_kpi(kpi)
    save(out / "codex_validation.json", {"valid_for_comparison": not errors, "errors": errors,
         "model_sha256": plan["model_sha256"], "harness_sha256": hashes,
         "results_archive_sha256": sha256(out / "codex_results.tar.gz")})
    if errors:
        raise RuntimeError("shared KPI run invalid: " + "; ".join(errors))
    print("Valid shared-harness comparison:", out / "codex_kpi.json")


if __name__ == "__main__":
    main()
