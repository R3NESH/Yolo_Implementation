"""Make a CPU-only stripped FP16 copy using this repo's strip_optimizer helper."""
import argparse
import hashlib
from pathlib import Path
from common import bootstrap, load_model, save, sha256


def file_md5(path):
    result = hashlib.md5()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve() or args.out.exists():
        parser.error("choose a new output path; source checkpoints are read-only")
    bootstrap()
    import torch
    from utils.general import strip_optimizer
    args.out.parent.mkdir(parents=True, exist_ok=True)
    strip_optimizer(str(args.source), str(args.out))
    checkpoint = torch.load(str(args.out), map_location="cpu", weights_only=False)
    assert checkpoint.get("optimizer") is None and checkpoint.get("ema") is None
    assert checkpoint["epoch"] == -1
    model = checkpoint["model"]
    assert all(p.dtype == torch.float16 and not p.requires_grad for p in model.parameters())
    if args.out.stat().st_size >= 100_000_000:
        raise ValueError("stripped artifact still exceeds the 100 MB upload limit")
    reference = load_model(args.source).half().state_dict()
    actual = model.state_dict()
    assert reference.keys() == actual.keys()
    for name in reference:
        torch.testing.assert_close(reference[name], actual[name], rtol=0, atol=0)
    save(str(args.out) + ".json", {
        "source": str(args.source), "source_bytes": args.source.stat().st_size,
        "source_md5": file_md5(args.source), "source_sha256": sha256(args.source),
        "output": args.out.name, "bytes": args.out.stat().st_size,
        "md5": file_md5(args.out), "sha256": sha256(args.out),
        "precision": "fp16", "optimizer_removed": True, "epoch": -1,
        "parameters": sum(p.numel() for p in model.parameters()),
        "classes": model.model[-1].nc,
        "verification": "all state tensors exactly match the FP16 source inference model"})
    print(args.out, args.out.stat().st_size, "bytes; stripped FP16 verified")


if __name__ == "__main__":
    main()
