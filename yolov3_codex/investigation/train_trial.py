"""Time-bounded LeakyReLU finetuning/KD and dependency-safe hidden-channel pruning.

Consumes only a public train/dev/calibration manifest. No test argument exists.
Exports an ordinary full-model checkpoint compatible with the existing DPU wrapper.
This is a controlled finetuning recipe, not a replacement for a long COCO pretraining run.
"""
import argparse
from collections import defaultdict
import copy
import math
import random
import time
from pathlib import Path
import numpy as np
from common import MODEL_ROOT, array_items, bootstrap, load_model, metadata, read, save, sha256


def set_native_activation(module):
    """Replace each SiLU execution site with the measured native VCK190 slope."""
    import torch.nn as nn
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.LeakyReLU(26 / 256, inplace=True))
        else:
            set_native_activation(child)


def restore_spatial_kernels(model, counts):
    """Center-embed selected merged 1x1 kernels in 3x3 kernels, preserving initial function.

    Counts refer to the final residual blocks of stages P3/P4/P5. This restores a spatial
    learning opportunity; it does not recreate the original two-convolution bottleneck.
    """
    import torch
    from torch import nn
    changes = []
    for layer, count in zip([6, 8, 10], counts):
        blocks = list(model.model[layer].children())
        if not isinstance(count, int) or not 0 <= count <= len(blocks):
            raise ValueError("invalid spatial restoration block count")
        for offset in range(len(blocks) - count, len(blocks)):
            block = blocks[offset]
            conv = block.cv2.conv
            if type(block).__name__ != "Bottleneck_merged" or conv.kernel_size != (1, 1) or conv.stride != (1, 1) or conv.groups != 1:
                raise ValueError("spatial restoration requires a dense merged stride-1 1x1 kernel")
            new = nn.Conv2d(conv.in_channels, conv.out_channels, 3, padding=1,
                            bias=conv.bias is not None).to(conv.weight)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :, 1:2, 1:2].copy_(conv.weight)
                if conv.bias is not None:
                    new.bias.copy_(conv.bias)
            block.cv2.conv = new
            changes.append({"stage_layer": layer, "block": offset, "kernel_from": 1, "kernel_to": 3,
                            "initialization": "center copy; all neighboring kernel weights zero"})
    return changes


def prune_hidden(model, fractions, quantum=32):
    """Physically remove only private cv1->cv2 channels; preserve every residual/concat boundary.

    No arbitrary masks or zero weights are counted as a speedup. Grouped convs are rejected.
    Three decision groups: P5 neck, P4 neck, P3 neck. Final compiler/board decides savings.
    """
    import torch
    from torch import nn
    changes = []
    for indices, fraction in zip(((11,), (19, 20), (26, 27)), fractions):
        for index in indices:
            for name, block in model.model[index].named_modules():
                if type(block).__name__ != "Bottleneck":
                    continue
                c1, bn, c2 = block.cv1.conv, block.cv1.bn, block.cv2.conv
                if c1.groups != 1 or c2.groups != 1:
                    raise ValueError("hidden pruning supports dense convolutions only")
                old = c1.out_channels
                keep = min(old, max(quantum, int(old * fraction / quantum) * quantum))
                if keep == old:
                    continue
                # Fixed training-data-independent L1 ranking, followed by full recovery training.
                score = c1.weight.detach().abs().mean((1, 2, 3)) + c2.weight.detach().abs().mean((0, 2, 3))
                ids = score.topk(keep).indices.sort().values
                def conv_like(conv, ci, co):
                    return nn.Conv2d(ci, co, conv.kernel_size, conv.stride, conv.padding,
                                     conv.dilation, 1, conv.bias is not None, conv.padding_mode).to(conv.weight)
                first, second = conv_like(c1, c1.in_channels, keep), conv_like(c2, keep, c2.out_channels)
                norm = nn.BatchNorm2d(keep, bn.eps, bn.momentum, bn.affine, bn.track_running_stats).to(c1.weight)
                with torch.no_grad():
                    first.weight.copy_(c1.weight[ids])
                    second.weight.copy_(c2.weight[:, ids])
                    if c1.bias is not None:
                        first.bias.copy_(c1.bias[ids])
                    if c2.bias is not None:
                        second.bias.copy_(c2.bias)
                    if bn.affine:
                        norm.weight.copy_(bn.weight[ids]); norm.bias.copy_(bn.bias[ids])
                    if bn.track_running_stats:
                        norm.running_mean.copy_(bn.running_mean[ids]); norm.running_var.copy_(bn.running_var[ids])
                        norm.num_batches_tracked.copy_(bn.num_batches_tracked)
                block.cv1.conv, block.cv1.bn, block.cv2.conv = first, norm, second
                changes.append({"layer": str(index) + "." + name, "old_hidden": old, "new_hidden": keep})
    return changes


class CocoTrainingData:
    def __init__(self, role, size, hyp):
        self.role, self.size, self.hyp = role, size, hyp
        self.ids = [r["id"] for r in role["records"]]
        wanted = set(self.ids)
        self.images = {i["id"]: i for i in array_items(role["annotations"], "images") if i["id"] in wanted}
        self.annotations = defaultdict(list)
        self.classes = {c["id"]: k for k, c in enumerate(role["categories"])}
        for a in array_items(role["annotations"], "annotations"):
            if a["image_id"] in wanted and not a.get("iscrowd", 0) and min(a["bbox"][2:]) > 0:
                self.annotations[a["image_id"]].append(a)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        import cv2
        import torch
        from utils.augmentations import augment_hsv, letterbox, random_perspective
        ident = self.ids[k]
        image = cv2.imread(str(Path(self.role["images"]) / self.images[ident]["file_name"]))
        if image is None:
            raise ValueError("unreadable training image")
        image, ratio, pad = letterbox(image, self.size, auto=False)
        labels = []
        for a in self.annotations[ident]:
            x, y, w, h = a["bbox"]
            labels.append([self.classes[a["category_id"]], x * ratio[0] + pad[0], y * ratio[1] + pad[1],
                           (x + w) * ratio[0] + pad[0], (y + h) * ratio[1] + pad[1]])
        labels = np.asarray(labels, np.float32).reshape(-1, 5)
        image, labels = random_perspective(image, labels, degrees=self.hyp.get("degrees", 0),
            translate=self.hyp["translate"], scale=self.hyp["scale"], shear=0, perspective=0)
        augment_hsv(image, self.hyp["hsv_h"], self.hyp["hsv_s"], self.hyp["hsv_v"])
        if random.random() < self.hyp["fliplr"]:
            image = np.fliplr(image)
            if len(labels):
                labels[:, [1, 3]] = self.size - labels[:, [3, 1]]
        target = np.zeros((len(labels), 6), np.float32)
        if len(labels):
            xyxy = np.clip(labels[:, 1:], 0, self.size)
            target[:, 1] = labels[:, 0]
            target[:, 2:4] = (xyxy[:, :2] + xyxy[:, 2:]) / (2 * self.size)
            target[:, 4:6] = (xyxy[:, 2:] - xyxy[:, :2]) / self.size
        image = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(image).float() / 255, torch.from_numpy(target)


def collate(batch):
    import torch
    images, targets = zip(*batch)
    for i, target in enumerate(targets):
        target[:, 0] = i
    return torch.stack(images), torch.cat(targets)


def train(config, manifest, weights, out, seconds, seed, device="cuda:0", max_steps=None, gpu_authorized=False):
    if config.get("family", "v3") != "v3":
        raise ValueError("Current user scope permits YOLOv3 only")
    if device.startswith("cuda") and not gpu_authorized:
        raise RuntimeError("Ask the user before GPU training; Claude shares the 4 GB GPU. Explicit approval is required.")
    bootstrap()
    import torch
    import torch.nn.functional as F
    import yaml
    from utils.loss import ComputeLoss
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to substitute CPU into a GPU-budget tournament")
    cuda = device.startswith("cuda")
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    source_hash = sha256(weights)
    student = load_model(weights, device)
    teacher = copy.deepcopy(student).eval() if config.get("kd_weight", 0) else None
    if teacher:
        teacher.requires_grad_(False)
        teacher.model[-1].training = True  # raw logits, while all teacher batch norms stay frozen
    set_native_activation(student)
    restorations = restore_spatial_kernels(student, config.get("restore_p3_p4_p5", [0, 0, 0]))
    changes = prune_hidden(student, config.get("keep_fractions", [1, 1, 1]))
    categories = manifest["roles"]["train"]["categories"]
    if student.model[-1].nc != len(categories):
        raise ValueError("category count mismatch; do not silently remap/reinitialize the head")
    size = config["input_size"]
    hyp = yaml.safe_load((MODEL_ROOT / "data/hyps/hyp.scratch-low.yaml").read_text())
    hyp.update(config.get("hyp", {}))
    hyp["label_smoothing"] = config.get("label_smoothing", 0)
    # Use the same image-size/layer-count normalization as this repository's trainer.
    hyp["box"] *= 3 / student.model[-1].nl
    hyp["cls"] *= len(categories) / 80 * 3 / student.model[-1].nl
    hyp["obj"] *= (size / 640) ** 2 * 3 / student.model[-1].nl
    student.hyp = hyp
    student.requires_grad_(True)
    student.train()
    criterion = ComputeLoss(student)
    dataset = CocoTrainingData(manifest["roles"]["train"], size, hyp)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
        num_workers=0, collate_fn=collate, drop_last=False,
        generator=torch.Generator().manual_seed(seed))
    # Exclude normalization and bias parameters from weight decay.
    decay, no_decay = [], []
    for name, p in student.named_parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.SGD([{"params": decay, "weight_decay": hyp["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0}],
        lr=hyp["lr0"], momentum=hyp["momentum"], nesterov=True)
    start, steps, epochs, losses = time.monotonic(), 0, 0, []
    while time.monotonic() - start < seconds:
        for images, targets in loader:
            if time.monotonic() - start >= seconds or (max_steps and steps >= max_steps):
                break
            images, targets = images.to(device), targets.to(device)
            progress = min(1, (time.monotonic() - start) / max(seconds, 1))
            factor = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
            warmup = min(1.0, (steps + 1) / config.get("warmup_steps", 100))
            for group in optimizer.param_groups:
                group["lr"] = hyp["lr0"] * factor * warmup
            optimizer.zero_grad(set_to_none=True)
            raw = student(images)
            loss, _ = criterion(raw, targets)
            if teacher:
                with torch.no_grad():
                    reference = teacher(images)
                indices = criterion.build_targets(raw, targets)[2]
                kd = torch.zeros((), device=device)
                for p, t, (b, anchor, gy, gx) in zip(raw, reference, indices):
                    if b.numel():
                        # Foreground anchor distillation; intentionally excludes unmatched background.
                        kd += F.mse_loss(p[b, anchor, gy, gx, 4:].sigmoid(), t[b, anchor, gy, gx, 4:].sigmoid())
                loss = loss + config["kd_weight"] * images.shape[0] * kd
            if not torch.isfinite(loss).all():
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 10)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
            if steps == 1 or steps % 100 == 0:
                progress = {"seed": seed, "steps": steps, "elapsed_seconds": time.monotonic() - start,
                            "loss": losses[-1], "status": "training"}
                save(out / "codex_progress.json", progress)
                print("[codex] seed=%d step=%d elapsed=%.1fs loss=%.6f" %
                      (seed, steps, progress["elapsed_seconds"], losses[-1]), flush=True)
        epochs += 1
        if max_steps and steps >= max_steps:
            break
    if not steps:
        raise ValueError("no training steps completed")
    meta = metadata(student, size, [c["id"] for c in categories])
    meta["category_names"] = [c["name"] for c in categories]
    meta["training_seed"] = seed
    meta["preprocess"] = "resize_rgb_0_1" if config.get("deployment_preprocess") == "resize" else "letterbox114_rgb_0_1"
    meta["decode_policy"] = config.get("decode_policy", "full_then_threshold")
    meta["coco_bbox_decimals"] = 2
    meta["coco_score_decimals"] = 5
    artifact = out / "model.pt"
    cpu = copy.deepcopy(student).cpu().half().eval()
    torch.save({"model": cpu, "ema": None, "codex_config": config, "seed": seed,
                "source_sha256": source_hash, "pruning": changes, "spatial_restoration": restorations}, artifact)
    save(out / "metadata.json", meta)
    result = {"steps": steps, "epochs_started": epochs, "training_seconds": time.monotonic() - start,
        "last_loss": losses[-1], "seed": seed, "config": config, "pruning": changes,
        "spatial_restoration": restorations,
        "model_sha256": sha256(artifact), "source_sha256": source_hash,
        "parameters": sum(p.numel() for p in student.parameters()), "qat": False,
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2) if cuda else None,
        "warning": "float finetuning + foreground KD; PTQ follows separately; no claim of QAT/LSQ"}
    save(out / "training.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=3600)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, help="small CPU smoke runs only; not a tournament score")
    ap.add_argument("--gpu-authorized", action="store_true", help="only after explicit user approval for GPU training")
    a = ap.parse_args()
    print(train(read(a.config), read(a.manifest), a.weights, a.out, a.seconds, a.seed, a.device, a.max_steps, a.gpu_authorized))


if __name__ == "__main__":
    main()
