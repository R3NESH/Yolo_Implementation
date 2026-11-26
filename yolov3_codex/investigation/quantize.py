"""Deployment-aligned, calibration-only PTQ with native Vitis AI. No validation/test images."""
import argparse
from pathlib import Path
import sys
from common import REPO, array_items, bootstrap, read, save, sha256


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mode", choices=["calib", "test"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="DPUCVDX8G_ISA3_C32B6")
    a = ap.parse_args()
    if read(a.metadata).get("family") != "v3":
        ap.error("current user scope permits YOLOv3 only")
    bootstrap()
    import cv2
    import torch
    from pytorch_nndct.apis import torch_quantizer
    from export_dpu_wrapper_AB3 import YOLOv3DPUWrapper
    sys.path.insert(0, str(REPO / "host_vck190"))
    from yolov8_decode import letterbox
    from yolo_decode import preprocess
    torch.set_num_threads(1)
    meta, data = read(a.metadata), read(a.manifest)
    role = data["roles"]["calib"]
    ids = {r["id"] for r in role["records"]}
    images = [i for i in array_items(role["annotations"], "images") if i["id"] in ids]
    if not images:
        raise ValueError("no calibration images")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLOv3DPUWrapper(a.weights).cpu().eval()
    dummy = torch.zeros(1, 3, meta["input_size"], meta["input_size"])
    q = torch_quantizer(a.mode, model, (dummy,), device=torch.device("cpu"),
                        output_dir=str(out), target=a.target)
    with torch.no_grad():
        for item in images if a.mode == "calib" else images[:1]:
            image = cv2.imread(str(Path(role["images"]) / item["file_name"]))
            if image is None:
                raise ValueError("unreadable calibration image")
            if meta["preprocess"] == "resize_rgb_0_1":
                arr = preprocess(image, meta["input_size"], channels_first=True)
            else:
                arr, _, _ = letterbox(image, meta["input_size"], channels_first=True)
            q.quant_model(torch.from_numpy(arr[None].copy()))
    if a.mode == "calib":
        q.export_quant_config()
    else:
        q.export_xmodel(output_dir=str(out), deploy_check=False)
    save(out / (a.mode + "_provenance.json"), {"weights_sha256": sha256(a.weights),
        "metadata_sha256": sha256(a.metadata), "manifest_sha256": sha256(a.manifest),
        "calibration_image_ids": sorted(ids), "target": a.target,
        "transform": meta["preprocess"], "mode": a.mode})


if __name__ == "__main__":
    main()
