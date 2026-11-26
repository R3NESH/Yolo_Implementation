"""CPU compiler + VCK190 development judge adapter for tournament.py (no test data).

Remote files stay under /SD_Card_Backup/Codex. Every probe/transfer/run uses the shared
/tmp/vck190.lock mkdir protocol. Final competitive scoring uses final_kpi.py instead.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
from common import HERE, MODEL_ROOT, REPO, read, save, sha256
from board_access import BoardLock, codex_directory


def run(argv, **kwargs):
    subprocess.run([str(p) for p in argv], check=True, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--board-config", required=True)
    a = ap.parse_args()
    trial = Path(a.trial_dir).resolve()
    config = read(a.board_config)
    if not config.get("power_rails"):
        raise ValueError("explicit non-overlapping power rail configuration required")
    manifest = Path(a.manifest).resolve()
    def container(path):
        return "/workspace/yolov3_codex/" + str(Path(path).resolve().relative_to(MODEL_ROOT))
    env = dict(os.environ, DATA_ROOT=os.path.expanduser(os.path.expandvars(config["host_dataset_root"])),
               ANNOTATIONS_ROOT=os.path.expanduser(os.path.expandvars(os.environ.get("ANNOTATIONS_ROOT") or config.get("annotations_root", ""))))
    prefix = [str(MODEL_ROOT / "vitis_run.sh"), "python"]
    common = ["--weights", container(trial / "model.pt"), "--metadata", container(trial / "metadata.json"),
              "--manifest", container(manifest), "--out", container(trial / "quantized")]
    for mode in ["calib", "test"]:
        run(prefix + ["investigation/quantize.py", "--mode", mode] + common, env=env, timeout=3600)
    xmodels = list((trial / "quantized").glob("*.xmodel"))
    if len(xmodels) != 1:
        raise ValueError("expected one quantized xmodel")
    run(prefix + ["investigation/compile_gate.py", "--xmodel", container(xmodels[0]), "--arch",
        "/opt/vitis_ai/compiler/arch/DPUCVDX8G/VCK190/arch.json", "--compile-dir", container(trial / "compiled"),
        "--out", container(trial / "compiler.json")], env=env, timeout=1800)
    run([sys.executable, HERE / "judge.py", "--backend", "torch", "--model", trial / "model.pt",
        "--metadata", trial / "metadata.json", "--manifest", manifest, "--warmup", "5", "--out", trial / "float.json"], timeout=3600)
    host = config["ssh_host"]
    remote = codex_directory(config["remote_root"] + "/codex_" + sha256(trial / "compiled/candidate.xmodel")[:16])
    board_manifest = copy.deepcopy(read(manifest))
    board_manifest["roles"] = {"dev": board_manifest["roles"]["dev"]}
    board_manifest["roles"]["dev"].update(annotations=config["board_dev_annotations"], images=config["board_dev_images"])
    save(trial / "board_manifest.json", board_manifest)
    save(trial / "power_rails.json", config["power_rails"])
    with BoardLock(host, "deployment setup " + Path(remote).name) as board:
        board.run(["xdputil", "query"], seconds=15)
        board.run(["mkdir", "-p", remote + "/yolov3_codex/investigation", remote + "/host_vck190"], seconds=30)
        for src, target in [(HERE / f, remote + "/yolov3_codex/investigation/" + f) for f in ["common.py", "compile_gate.py", "judge.py", "full_decode.py", "board_access.py"]] + [
            (REPO / "host_vck190/yolo_decode.py", remote + "/host_vck190/yolo_decode.py"),
            (REPO / "host_vck190/yolov8_decode.py", remote + "/host_vck190/yolov8_decode.py"),
            (trial / "compiled/candidate.xmodel", remote + "/codex_model.xmodel"),
            (trial / "metadata.json", remote + "/codex_metadata.json"),
            (trial / "board_manifest.json", remote + "/codex_manifest.json"),
            (trial / "power_rails.json", remote + "/codex_power_rails.json")]:
            run(["scp", "-O", "-q", src, host + ":" + target], timeout=120)
    for mode in ["serial", "throughput"]:
        args = ["python3", remote + "/yolov3_codex/investigation/judge.py", "--backend", "dpu",
            "--model", remote + "/codex_model.xmodel", "--metadata", remote + "/codex_metadata.json",
            "--manifest", remote + "/codex_manifest.json", "--mode", mode, "--warmup", "20", "--repeats", "3",
            "--out", remote + "/codex_" + mode + ".json"]
        if mode == "throughput":
            args += ["--power-rails", remote + "/codex_power_rails.json"]
        with BoardLock(host, "development " + mode + " " + Path(remote).name) as board:
            board.run(args, cwd=remote, seconds=3600)
            run(["scp", "-O", "-q", host + ":" + remote + "/codex_" + mode + ".json", trial / (mode + ".json")])
    save(trial / "deployment.json", {"compiler": read(trial / "compiler.json"), "float": read(trial / "float.json"),
         "board": read(trial / "serial.json"), "throughput": read(trial / "throughput.json"),
         "note": "development-only external judges; reserve board and verify rail topology/fingerprint before comparison"})


if __name__ == "__main__":
    main()
