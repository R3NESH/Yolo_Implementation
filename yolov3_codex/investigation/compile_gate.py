"""External compiler/XIR judge. Run inside the installed Vitis AI image."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
from common import save, sha256


def inspect(path, literal_zero_cpu=False):
    import xir
    g = xir.Graph.deserialize(str(path))
    counts, cpu, bad = Counter(), Counter(), []
    dpu = []
    for sub in g.get_root_subgraph().toposort_child_subgraph():
        device = sub.get_attr("device").upper() if sub.has_attr("device") else "UNKNOWN"
        counts[device] += 1
        if device == "DPU":
            dpu.append(sub)
        else:
            for op in sub.get_ops():
                kind = op.get_type()
                if kind in {"data", "data-fix", "const", "const-fix"}:
                    continue
                cpu[kind] += 1
                # Only terminal output conversion nodes can be bypassed by a raw INT8 DPU runner.
                if kind != "fix2float" or len(op.get_fanout_ops()) != 0 or literal_zero_cpu:
                    bad.append({"name": op.get_name(), "type": kind, "device": device})
    tensors = lambda ss: [{"name": t.name, "dims": list(t.dims), "fix_point": t.get_attr("fix_point") if t.has_attr("fix_point") else None} for t in ss]
    return {"xmodel": str(path), "sha256": sha256(path), "subgraphs": dict(counts),
            "cpu_graph_ops": dict(cpu), "unsupported_or_internal_cpu_ops": bad,
            "literal_zero_cpu_requested": literal_zero_cpu,
            "pass": len(dpu) == 1 and not bad,
            "acceptance": "one DPU subgraph; deploy raw INT8 runner; terminal fix2float may exist in unused graph wrapper",
            "dpu": [{"inputs": tensors(s.get_input_tensors()), "outputs": tensors(s.get_output_tensors()),
                     "fingerprint": str(s.get_attr("fingerprint")) if s.has_attr("fingerprint") else str(s.get_attr("dpu_fingerprint")) if s.has_attr("dpu_fingerprint") else None,
                     "workload": s.get_attr("workload") if s.has_attr("workload") else None} for s in dpu]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xmodel", type=Path, required=True)
    ap.add_argument("--arch", type=Path)
    ap.add_argument("--compile-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--literal-zero-cpu", action="store_true")
    a = ap.parse_args()
    path = a.xmodel
    compiler = None
    if a.compile_dir:
        if not a.arch:
            ap.error("--arch is required when compiling")
        a.compile_dir.mkdir(parents=True, exist_ok=True)
        command = ["vai_c_xir", "-x", str(path), "-a", str(a.arch), "-o", str(a.compile_dir), "-n", "candidate"]
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (a.compile_dir / "compiler.log").write_text(result.stdout)
        compiler = {"argv": command, "returncode": result.returncode, "arch": a.arch.read_text(), "arch_sha256": sha256(a.arch), "input_sha256": sha256(path)}
        if result.returncode:
            save(a.out, {"pass": False, "compiler": compiler})
            raise SystemExit(result.returncode)
        path = a.compile_dir / "candidate.xmodel"
    report = inspect(path, a.literal_zero_cpu)
    report["compiler"] = compiler
    save(a.out, report)
    print("PASS" if report["pass"] else "FAIL", a.out, report["subgraphs"], report["cpu_graph_ops"])
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
