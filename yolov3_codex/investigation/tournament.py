"""Equal-cap GPU tournament: fixed gradient recipe, TPE recipe search, NSGA-II pruning.

The external deployment command must write trial_dir/deployment.json. No test-set path
is passed to that command. This driver never substitutes FLOPs for measured latency/power.
"""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
from common import HERE, read, save, sha256


def execute_gpu(argv, cap, ledger, ledger_path, env):
    start = time.monotonic()
    process = subprocess.Popen(argv, env=env, start_new_session=True)
    try:
        code = process.wait(timeout=max(1, cap - 5))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        code = 124
    finally:
        elapsed = time.monotonic() - start
        ledger["gpu_reserved_seconds"] += elapsed
        ledger["jobs"].append({"argv": argv, "seconds": elapsed, "returncode": process.returncode})
        save(ledger_path, ledger)
    return code


def sample(trial, entry, base):
    config = copy.deepcopy(base)
    if entry == "bayesian":
        config["hyp"].update({"lr0": trial.suggest_float("lr0", 0.0002, 0.004, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 0.00001, 0.001, log=True),
            "hsv_v": trial.suggest_float("hsv_v", 0.1, 0.5),
            "fl_gamma": trial.suggest_categorical("fl_gamma", [0.0, 0.5, 1.0])})
    elif entry == "evolutionary":
        config["keep_fractions"] = [trial.suggest_categorical("keep_p%d" % p, [1.0, 0.875, 0.75, 0.5]) for p in [5, 4, 3]]
        pattern = trial.suggest_categorical("spatial_restore", ["none", "p3", "p4", "p3_p4"])
        config["restore_p3_p4_p5"] = {"none": [0,0,0], "p3": [1,0,0], "p4": [0,1,0], "p3_p4": [1,1,0]}[pattern]
    return config


def deployment_verdict(path):
    r = read(path)
    if not r["compiler"]["pass"]:
        raise ValueError("compiler gate failed")
    b, f = r["board"], r["float"]
    if b["backend"] != "dpu" or b["mode"] != "serial" or b.get("heldout", False):
        raise ValueError("search requires serial board profiling on development data only")
    if b["data_identity_sha256"] != f["data_identity_sha256"] or b["metadata_sha256"] != f["metadata_sha256"]:
        raise ValueError("float/INT8 evaluations do not share data and geometry metadata")
    if b["preprocess"] != f["preprocess"] or b["conf"] != f["conf"] or b["iou"] != f["iou"]:
        raise ValueError("float/INT8 postprocessing differs")
    for k in ["latency_p95_ms", "sustained_dataset_fps"]:
        if b[k] <= 0:
            raise ValueError("missing measured board performance")
    if "joules_per_image" not in r["throughput"]["power"]:
        raise ValueError("measured selected-rail energy is required; do not invent a proxy")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entry", choices=["gradient", "bayesian", "evolutionary"], required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--base", default=str(HERE / "configs/base.json"))
    ap.add_argument("--judge-command", help="JSON argv template; writes {trial_dir}/deployment.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-hours", type=float, default=24)
    ap.add_argument("--gpu-id", default="0")
    ap.add_argument("--search-trials", type=int, default=24)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--gpu-authorized", action="store_true", help="requires prior explicit user approval; finishing-time estimates are not approval")
    a = ap.parse_args()
    if a.gpu_hours <= 0 or a.search_trials < 1 or "," in a.gpu_id or "/" in a.gpu_id:
        ap.error("positive GPU hours/trials and exactly one physical GPU index/UUID are required")
    if not a.plan and not a.gpu_authorized:
        ap.error("ask the user and obtain approval before GPU training; Claude shares the RTX A400")
    base = read(a.base)
    if base.get("family", "v3") != "v3":
        ap.error("current user scope permits YOLOv3 only")
    out = Path(a.out).resolve()
    plan = {"family": "v3", "entry": a.entry, "gpu_hours_cap": a.gpu_hours, "gpu_count": 1,
        "search_hours_cap": 0 if a.entry == "gradient" else a.gpu_hours / 2,
        "final_training_hours_cap": a.gpu_hours if a.entry == "gradient" else a.gpu_hours / 2,
        "final_seeds": [17, 29, 43], "search_seed": 17, "search_trials": 0 if a.entry == "gradient" else a.search_trials,
        "baseline_weights_sha256": sha256(a.weights), "public_manifest_sha256": sha256(a.manifest),
        "limits_sha256": sha256(HERE / "configs/limits.json"),
        "base_config": base, "heldout_path": None,
        "comparison_scope": "pipeline comparison; use identical search space for claims about optimizer superiority"}
    out.mkdir(parents=True, exist_ok=True)
    save(out / "plan.json", plan)
    if a.plan:
        print(out / "plan.json")
        return
    if not a.judge_command:
        ap.error("an external --judge-command is mandatory for measured selection")
    data = read(a.manifest)
    if set(data.get("roles", {})) != {"train", "dev", "calib"}:
        raise ValueError("a prepared train/dev/calibration manifest is required; diagnostics are not training data")
    from data_manifest import disjoint
    disjoint(data["roles"])
    locked_limits = read(HERE / "configs/limits.json")
    if not (locked_limits["latency_ceiling_ms"] or locked_limits["reference_serial_p95_ms"]) or locked_limits["reference_joules_per_image"] is None:
        raise ValueError("measure and lock a common serial latency ceiling and reference energy before spending GPU budget")
    from common import bootstrap
    bootstrap()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; plan is saved, training has not started")
    # One lock per physical device across all entries using this harness.
    lock = open(HERE / ("gpu-" + a.gpu_id.replace("/", "_") + ".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger_path = out / "budget.json"
    if ledger_path.exists():
        raise ValueError("existing ledger: use a new output directory; never reset a tournament's spent budget")
    ledger = {"gpu_reserved_seconds": 0.0, "gpu_seconds_cap": a.gpu_hours * 3600, "jobs": []}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu_id, PYTHONDONTWRITEBYTECODE="1")
    judge_template = read(a.judge_command)
    if not isinstance(judge_template, list):
        raise ValueError("judge command must be a JSON argv array")

    def run(config, seed, seconds, name):
        if shutil.disk_usage(out).free < 1024 ** 3:
            raise RuntimeError("less than 1 GiB free; move experiment outputs to adequate storage")
        trial_dir = out / name
        trial_dir.mkdir()
        save(trial_dir / "config.json", config)
        remaining = ledger["gpu_seconds_cap"] - ledger["gpu_reserved_seconds"]
        cap = min(seconds, remaining)
        if cap < 120:
            raise RuntimeError("insufficient remaining GPU budget")
        argv = [sys.executable, str(HERE / "train_trial.py"), "--config", str(trial_dir / "config.json"),
            "--manifest", str(Path(a.manifest).resolve()), "--weights", str(Path(a.weights).resolve()),
            "--out", str(trial_dir), "--seconds", str(max(1, cap - 90)), "--seed", str(seed), "--gpu-authorized"]
        if execute_gpu(argv, cap, ledger, ledger_path, env):
            raise RuntimeError("training failed or exhausted its slot")
        slots = {"trial_dir": str(trial_dir), "weights": str(trial_dir / "model.pt"),
                 "metadata": str(trial_dir / "metadata.json"), "manifest": str(Path(a.manifest).resolve()), "python": sys.executable}
        command = [part.format(**slots) for part in judge_template]
        # This contract is CPU/VCK190-only. GPU validation must be a separately charged job.
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
        subprocess.run(command, env=cpu_env, check=True, timeout=7200)
        r = deployment_verdict(trial_dir / "deployment.json")
        return r

    chosen = base
    if a.entry != "gradient":
        import optuna
        sampler = optuna.samplers.TPESampler(seed=17, n_startup_trials=4) if a.entry == "bayesian" else optuna.samplers.NSGAIISampler(seed=17, population_size=8)
        directions = ["maximize"] if a.entry == "bayesian" else ["maximize", "minimize", "minimize"]
        study = optuna.create_study(directions=directions, sampler=sampler,
            storage="sqlite:///" + str(out / "study.sqlite3"), study_name=a.entry)
        records = []
        search_slot = a.gpu_hours * 1800 / a.search_trials
        for n in range(a.search_trials):
            trial = study.ask()
            config = sample(trial, a.entry, base)
            try:
                r = run(config, 17, search_slot, "search-%03d" % n)
                apvalue = r["board"]["metrics"]["map5095"]
                latency = r["board"]["latency_p95_ms"]
                energy = r["throughput"]["power"]["joules_per_image"]
                study.tell(trial, apvalue if a.entry == "bayesian" else [apvalue, latency, energy])
                records.append({"config": config, "ap": apvalue, "latency": latency, "energy": energy})
            except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                save(out / ("search-%03d-error.json" % n), {"error": str(error)})
            finally:
                # Only this driver's disposable search artifacts; keep configs, hashes, metrics and logs.
                directory = out / ("search-%03d" % n)
                for child in [directory / "model.pt", directory / "quantized", directory / "compiled"]:
                    if child.is_dir():
                        shutil.rmtree(child)
                    elif child.exists():
                        child.unlink()
                for prediction_file in directory.glob("*.predictions.json"):
                    prediction_file.unlink()
        if not records:
            raise RuntimeError("no externally judged search candidates; no winner")
        # Predeclared common latency/energy non-regression to the qualified reference.
        limits = read(HERE / "configs/limits.json")
        if sha256(HERE / "configs/limits.json") != plan["limits_sha256"]:
            raise ValueError("deployment limits changed after tournament plan was locked")
        ceiling = limits["latency_ceiling_ms"] or limits["reference_serial_p95_ms"]
        if ceiling is None or limits["reference_joules_per_image"] is None:
            raise ValueError("measure and lock reference latency/energy before selecting a finalist")
        feasible = [r for r in records if r["latency"] <= ceiling and r["energy"] <= limits["reference_joules_per_image"]]
        if not feasible:
            raise RuntimeError("no candidate meets common deployment constraints")
        chosen = max(feasible, key=lambda r: r["ap"])["config"]
    final_seconds = (a.gpu_hours * 3600 if a.entry == "gradient" else a.gpu_hours * 1800) / 3
    finals = []
    for seed in [17, 29, 43]:
        result = run(chosen, seed, final_seconds, "final-seed-%d" % seed)
        finals.append({"seed": seed, "result": result})
    save(out / "finalists-dev-only.json", finals)
    print("Development finalists saved; held-out scoring remains with the external judge.")


if __name__ == "__main__":
    main()
