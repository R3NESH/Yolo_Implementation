# Codex YOLOv3 handoff

Branch: **codex/yolov3**. Repository: `R3NESH/Yolo_Implementation`.
Only YOLOv3 is in scope. This branch is based on `7d14d304a55c4257faba1d280c542e1c6e7d9887`.

## Machine roles and safety

**Train on the user's other, idle machine. Never start a Codex GPU job on the original workstation.**
The original GPU is reserved for the other agent. No Codex GPU job or queued trainer existed at
handoff; no optimizer-resume checkpoint exists. The shared board lock was owned by Claude and
was deliberately left untouched. The original working tree's branch, index and staged renames
must remain intact. Use separate worktrees for future Git operations there.

**Compile and run the VCK190 from the original workstation**, where its Vitis AI image and board
connection are already configured. Board: `root@192.168.1.21`. Our files belong under
`/SD_Card_Backup/Codex/`. `/SD_Card_Backup/YoloV3/` is read-only.

Before any board inference, `xdputil`, transfer, benchmark, or other heavy job, take the shared
directory lock `/tmp/vck190.lock` with `mkdir`, write `owner`, and wait/retry if it is occupied.
Release only our own completed job's lock. Do not infer availability from timestamps: the board's
clock has differed from the workstation's clock. `investigation/board_access.py` implements the
ownership protocol and retains the lock if a job might still be active after a transport failure.
Read-only `ls`/`cat` do not require the lock.

Do not install packages into the original `~/Desktop/Versal_AI/venv` or
`~/Documents/Yolo_v3_AB/yolov3_test/yolo_env`. No original-machine environment was modified for this handoff.

## What is actually implemented

All Codex code lives in `yolov3_codex/`; supporting model/utility sources are isolated copies.

- `investigation/train_trial.py`: YOLOv3-only, time-bounded LeakyReLU(26/256) finetuning,
  foreground matched-anchor distillation, safe private-channel pruning, and optional selective
  1x1-to-3x3 spatial-kernel restoration. A restored 3x3 begins with the old 1x1 in its center and
  zero neighboring weights, preserving the initial function. The teacher/student are both YOLOv3.
- `data_manifest.py` / `prepare_data.py`: canonical COCO classes, content/group-disjoint
  train/dev/calibration pools, with 512 train-only calibration images. The trainer reads COCO
  JSON directly; optional YOLO labels are provided for conventional YOLO tooling.
- `quantize.py` / `compile_gate.py`: target-aware native W8A8 calibration/export, real Vitis
  compiler invocation and XIR inspection. Target: `DPUCVDX8G_ISA3_C32B6`. One DPU partition,
  no internal CPU fallback. Terminal `fix2float` wrapper nodes may remain; the raw INT8 runner
  bypasses them. Literal zero CPU nodes is a different, stricter gate.
- `judge.py`, `confidence.py`, `adjudicate.py`: paired float/INT8 scoring, latency/throughput/
  power profiling, frozen test artifacts, paired bootstrap intervals and three-seed eligibility.
- `tournament.py`: prepared gradient / TPE / NSGA-II pipelines, each capped at 24 allocated
  GPU-hours with final seeds 17, 29, 43. These pipelines **have not run**. Its automatic deployment
  adapter expects board access and locked reference limits, so do not run it from the new machine yet.
- `final_kpi.py`: copies the user's five shared board scripts verbatim at run time, under the
  shared lock, and runs the full 5000-image common KPI protocol. It rejects contention or skipped images.

The three protected, untracked shared-harness files are intentionally **not** in this branch:
`host_vck190/board_kpi_vck190.py`, `failure_modes.py`, and `host_eval_conditions.py`.
Use the original workstation's `host_vck190/` at board-test time via `--harness-dir`.
The branch also does not contain the other agent's `train_lrelu.py`, training data lists, ablations,
calibration dataset, training runs or report generator. The standalone trainer uses its own
activation helper instead of depending on that agent's file.

## Current status and numbers

**No improved-model GPU finetune, new held-out result, or new board KPI result has been produced.**
No trained winner or sub-0.5-point INT8 loss is claimed. The starting checkpoint is an existing
80-class merged YOLOv3, not a newly trained Codex model.

New measured diagnostics on the original workstation:

| Measurement | Result |
| --- | --- |
| Full COCO training-label geometric anchor BPR at 416, ratio threshold 4 | 0.983653 |
| Valid non-crowd training boxes | 849,947; 355,354 COCO-small; 2 nonpositive boxes excluded |
| Original checkpoint backbone blocks | 1x1 followed by 3x3; 61,949,149 parameters |
| Verified 80-class merged baseline backbone blocks | 1x1 only; 34,528,157 parameters |
| Existing original SiLU-decomposed graph | 73 DPU partitions; 72 CPU sigmoid ops |
| Recompiled existing LeakyReLU graph | Compiler returned 0; one DPU partition; no internal CPU fallback |
| New FP32 inference, first 100 sorted **reused public val2017** IDs, plain resize | AP50 0.619433; AP50:95 0.385606 |
| Same weights/images/decode, letterbox | AP50 0.635498; AP50:95 0.384072 |

The saved original-checkpoint predictions have shifted learned classes and no person detections;
their first-100 person AP is zero. The verified merged 80-class model's saved board predictions
have person AP 0.343153 in that slice. Do not use `yolov3_original.pt` as a valid all-80-class baseline.

Historical **existing** full-val2017 board results: exact-SiLU merged YOLOv3 AP50 0.482907,
AP50:95 0.263884, about 0.96 FPS; replacing SiLU by LeakyReLU **without recovery training** gave
AP50 0.059085 and AP50:95 0.018792. The latter graph is fast to compile but is not an accuracy improvement.
The historical v8 comparisons in the archived HTML are out of the active YOLOv3-only scope.

CPU contract tests, source/geometry checks and the real existing-model compile passed.
The actual latest migration verification results are saved in
`yolov3_codex/investigation/results/codex_handoff_verification.json`.
See `VCK190_investigation.html` and the small JSON files in `investigation/results/` for details.

## The one checkpoint published through LFS

`yolov3_codex/weights/codex_yolov3_baseline_fp16.pt`

- Source: original `yolov3_test/runs/train/exp2/weights/best.pt`, independently copied before stripping.
- Produced with this repository's `utils.general.strip_optimizer`, with a separate output path.
- FP16; optimizer/EMA training payload removed; epoch reset to -1; 80 classes.
- **69,344,263 bytes**; MD5 `c6ccd7069a6d1571e8171f25583ca1f4`.
- SHA-256 `3b2e0583f32b4607634a6ff3f9a981dae2e4f8b524e393c0b893077e90c8f581`.
- Every saved state tensor was checked for exact equality to the source inference model converted to FP16.
- Its `.pt.json` sidecar records source/output checksums and verification.

No full checkpoint or duplicate original/merged weights are uploaded. This is the only new LFS
object required to start. LFS filters are already specified by the repository `.gitattributes`.

## Setup on the idle machine

Use a new directory and a separate Python **3.12** environment. Install Git LFS using the
machine's package manager first if `git lfs version` is unavailable. Authenticate GitHub normally;
no keys or credentials are included in this handoff.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch codex/yolov3 \
  https://github.com/R3NESH/Yolo_Implementation.git codex_yolov3
cd codex_yolov3
git checkout codex/yolov3
git lfs pull --include="yolov3_codex/weights/codex_yolov3_baseline_fp16.pt" --exclude=""

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pip==24.3.1 setuptools==75.6.0 wheel==0.45.1
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r yolov3_codex/requirements.txt
python -m pip check
```

The CPU validation environment on the original machine was Python 3.12 with torch 2.13.0+cu130;
its exact observed versions are saved in `investigation/requirements-observed.txt` as provenance,
not as an instruction to reinstall that shared environment. The portable setup above uses an
[officially documented matched PyTorch pair](https://pytorch.org/get-started/previous-versions/).
The pinned portable environment must pass the CPU tests below on the new machine before training;
it was not installed on the disk-constrained original workstation.

**CUDA note:** a compatible NVIDIA driver is required; installing PyTorch's CUDA wheel does not
repair the driver. CUDA 12.1 wheels are suitable for common Ampere/Ada GPUs. For a Blackwell GPU
requiring a newer CUDA build, use the official matched pair instead:

```bash
# Alternative to the torch 2.5.1 install above, not an additional mixed-version install:
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu130
```

Do not separately install TensorFlow, Jupyter, a CUDA toolkit package, or Ultralytics. The small
bundled `vitis_compat/ultralytics` package supplies the imported compatibility functions.
Modern setuptools removing `pkg_resources` is handled by packaging fallbacks in our isolated copy.

```bash
CUDA_VISIBLE_DEVICES="" python -B yolov3_codex/investigation/test_coordination.py -v
CUDA_VISIBLE_DEVICES="" python -B yolov3_codex/investigation/test_harness.py -v

# Only on the OTHER idle machine:
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

The tests use a synthetic CPU-only training step, do not contact the board, and do not start GPU training.

## COCO and data configuration

Allow roughly 27 GB for expanded COCO/labels and additional room for the Python environment,
archives, and experiment outputs. Nothing below should be downloaded on the original full disk.

```bash
export COCO_ROOT="$HOME/datasets/coco"
mkdir -p "$COCO_ROOT/archives" "$COCO_ROOT/images"
curl -fL --retry 3 -C - https://images.cocodataset.org/zips/train2017.zip \
  -o "$COCO_ROOT/archives/train2017.zip"
curl -fL --retry 3 -C - https://images.cocodataset.org/zips/val2017.zip \
  -o "$COCO_ROOT/archives/val2017.zip"
curl -fL --retry 3 -C - https://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  -o "$COCO_ROOT/archives/annotations_trainval2017.zip"
unzip -q "$COCO_ROOT/archives/train2017.zip" -d "$COCO_ROOT/images"
unzip -q "$COCO_ROOT/archives/val2017.zip" -d "$COCO_ROOT/images"
unzip -q "$COCO_ROOT/archives/annotations_trainval2017.zip" -d "$COCO_ROOT"

python -B yolov3_codex/investigation/prepare_data.py \
  --data yolov3_codex/data/codex_coco.yaml \
  --write-yolo-labels
```

Expected layout:

```text
$COCO_ROOT/
  annotations/instances_train2017.json
  annotations/instances_val2017.json
  images/train2017/000000xxxxxx.jpg
  images/val2017/000000xxxxxx.jpg
  labels/train2017/000000xxxxxx.txt
  labels/val2017/000000xxxxxx.txt
```

`yolov3_codex/data/codex_coco.yaml` uses `${COCO_ROOT}`. Set the variable or edit its `path`;
`prepare_data.py --coco-root /another/path` is an explicit override. Do not reuse old `/SN02DATA`
or `/home/aesicdab` data YAMLs. `prepare_data.py` writes canonical class indices (person=0),
ignores crowd/nonpositive boxes and generates both train/val YOLO labels. The inherited
`tools/coco_to_yolo_labels.py` is an alternative for **val2017 only**; our trainer itself reads JSON.

The generated `investigation/codex_public_manifest.json` has 117,775 train, 512 calibration and
5000 development images for the original canonical COCO files. It contains local paths and
content hashes, is intentionally ignored by Git, and must be regenerated on each machine.
Image-content and group overlaps are rejected. Public val2017 is already development data;
a pristine, independently held field test has **not** been provided.

## Exact training commands and next work

There is no existing Codex training run to resume. Start a memory check on the **other idle machine**:

```bash
python -u -B yolov3_codex/investigation/train_trial.py \
  --config yolov3_codex/investigation/configs/base.json \
  --manifest yolov3_codex/investigation/codex_public_manifest.json \
  --weights yolov3_codex/weights/codex_yolov3_baseline_fp16.pt \
  --out yolov3_codex/investigation/runs/codex_memory_probe \
  --device cuda:0 --gpu-authorized --seconds 60 --max-steps 2 --seed 17

python -u -B yolov3_codex/investigation/train_trial.py \
  --config yolov3_codex/investigation/configs/base.json \
  --manifest yolov3_codex/investigation/codex_public_manifest.json \
  --weights yolov3_codex/weights/codex_yolov3_baseline_fp16.pt \
  --out yolov3_codex/investigation/runs/codex_seed17_pilot \
  --device cuda:0 --gpu-authorized --seconds 3600 --seed 17 \
  > yolov3_codex/investigation/codex_seed17_pilot.log 2>&1
```

The baseline configuration is conservative batch 1 at 416, native LeakyReLU, SGD/cosine/warmup,
foreground KD weight 0.25, no pruning or restoration. Benchmark peak memory from `training.json`
before increasing batch size. Training augmentation uses letterbox; deployment calibration and
default scoring use **plain resize and project decode**, matching the user's mandatory v3 KPI
harness. The exported metadata carries that choice and COCO rounding settings.

Outputs: `model.pt`, `metadata.json`, `training.json`, and periodic `codex_progress.json`.
**Current limitation:** checkpoints are exported at the end of the bounded invocation, not at
every progress update. No optimizer/scaler/RNG resume is implemented. Use short bounded pilots
first; a future session should add resumable periodic checkpoints before unattended multi-hour runs.
The current trainer is float finetuning followed by PTQ, **not a validated QAT implementation**.

Continue from a completed run by replacing `--weights` with that run's `model.pt` and using a
new output directory. This is a **warm start**, not exact optimizer-state resumption; the
distillation teacher also starts from the supplied weights. For example:

```bash
python -u -B yolov3_codex/investigation/train_trial.py \
  --config yolov3_codex/investigation/configs/base.json \
  --manifest yolov3_codex/investigation/codex_public_manifest.json \
  --weights yolov3_codex/investigation/runs/codex_seed17_pilot/model.pt \
  --out yolov3_codex/investigation/runs/codex_seed17_continued \
  --device cuda:0 --gpu-authorized --seconds 3600 --seed 17
```

Next: measure development AP for native-activation recovery; then compare selective P3/P4 spatial
restoration (`restore_p3_p4_p5`) with private neck pruning (`keep_fractions`). Do not spend a large
anchor-search budget when the measured stock-anchor BPR is already 98.37%. Implement/validate
native-policy QAT if paired INT8 loss remains above target. Record memory checks, failed jobs,
training, teacher inference and GPU validation against the **24 GPU-hour cap per entry**.
Do not claim a method winner without the complete equal-budget, three-seed comparison.

The automatic tournament requires a measured common serial-latency/energy reference in
`configs/limits.json`; these values remain unset and must not be invented. Run the standalone
pilot first and keep board work on the original machine.

## Bring models/results back through this branch

Strip the candidate before adding it; do not commit the run directory:

```bash
python -B yolov3_codex/investigation/package_checkpoint.py \
  --source yolov3_codex/investigation/runs/codex_seed17_pilot/model.pt \
  --out yolov3_codex/weights/codex_seed17_fp16.pt
cp yolov3_codex/investigation/runs/codex_seed17_pilot/training.json \
  yolov3_codex/investigation/results/codex_seed17_training.json
cp yolov3_codex/investigation/runs/codex_seed17_pilot/metadata.json \
  yolov3_codex/investigation/results/codex_seed17_metadata.json
git add -- yolov3_codex/weights/codex_seed17_fp16.pt \
  yolov3_codex/weights/codex_seed17_fp16.pt.json \
  yolov3_codex/investigation/results/codex_seed17_training.json \
  yolov3_codex/investigation/results/codex_seed17_metadata.json
git commit -m "Codex YOLOv3: publish stripped seed17 candidate and metrics"
git push origin codex/yolov3
```

New `*.pt`, `*.pth` and `*.xmodel` files are LFS-filtered. Keep each artifact below 100 MB;
publish only the minimum best/canonical artifacts, not every intermediate or every seed.
Never force-push. Bring compiled `.xmodel` files back through this branch as well when available.

## Original workstation: compile and common board test

Do not switch or stage the live shared checkout. Fetch into a separate worktree:

```bash
ORIGINAL_REPO=/home/aesicdab/Documents/Yolo_v3_AB_New_Clone
git -C "$ORIGINAL_REPO" fetch yolo_impl codex/yolov3
GIT_LFS_SKIP_SMUDGE=1 git -C "$ORIGINAL_REPO" worktree add --detach ../codex_board FETCH_HEAD
cd /home/aesicdab/Documents/codex_board
git lfs pull --include="yolov3_codex/weights/codex_seed17_fp16.pt" --exclude=""

# These two locations are verified, read-only source data on the ORIGINAL workstation:
export COCO_ROOT=/home/aesicdab/Documents/Yolo_v3_AB/yolov3_test/datasets/coco
export ANNOTATIONS_ROOT=/home/aesicdab/Desktop/Versal_AI/datasets/coco/annotations
# No --write-yolo-labels here: do not change the original dataset.
python -B yolov3_codex/investigation/prepare_data.py \
  --coco-root "$COCO_ROOT" --annotations-root "$ANNOTATIONS_ROOT"

export DATA_ROOT="$COCO_ROOT"
for mode in calib test; do
  bash yolov3_codex/vitis_run.sh python investigation/quantize.py \
    --mode "$mode" --weights weights/codex_seed17_fp16.pt \
    --metadata investigation/results/codex_seed17_metadata.json \
    --manifest investigation/codex_public_manifest.json \
    --out investigation/codex_quant_seed17
done
# Inspect the single *.xmodel filename produced above, then compile it:
bash yolov3_codex/vitis_run.sh python investigation/compile_gate.py \
  --xmodel investigation/codex_quant_seed17/YOLOv3DPUWrapper_int.xmodel \
  --arch /opt/vitis_ai/compiler/arch/DPUCVDX8G/VCK190/arch.json \
  --compile-dir investigation/codex_compiled_seed17 \
  --out investigation/results/codex_seed17_compiler.json

# The host Python below is READ-ONLY reuse of the existing original environment:
/home/aesicdab/Desktop/Versal_AI/venv/bin/python -B yolov3_codex/investigation/final_kpi.py \
  --model yolov3_codex/investigation/codex_compiled_seed17/candidate.xmodel \
  --harness-dir "$ORIGINAL_REPO/host_vck190" \
  --out yolov3_codex/investigation/codex_kpi_seed17
```

The export filename shown is the standard wrapper name; verify the actual filename rather than
guessing if the installed exporter changes it. The Vitis image used previously was
`xilinx/vitis-ai-pytorch-cpu:latest`, NNDCT 3.5.0+60df3f1, torch 1.13.1. Reuse that installed image;
archive/pin its digest before a formal tournament. No GPU is requested by this CPU container.

`final_kpi.py` takes the shared lock, snapshots the five scripts from the original `host_vck190/`,
records hashes, transfers only into `/SD_Card_Backup/Codex/codex_*`, runs all 5000 images with
tag `codex`, conf 0.001, IoU 0.45 and `kpi_codex`, compresses results and rejects contention.
This is the same power/RAM method used by the other agent. Serial latency and batch-amortized
time remain different metrics; label them accurately. Public COCO competition scoring is not
an untouched field-test result. Native QAT and the <0.005 absolute AP-drop target remain unproven.

Commit only the candidate `.xmodel` under 100 MB and small results on a separate worktree,
then push `HEAD:refs/heads/codex/yolov3` without force. Do not add the other agent's harness files.
If the remote advances, reconcile inside the worktree; never reset the original live checkout.

## Omitted / too large / regenerable artifacts

Exact file sizes, MD5s and source paths are in
`yolov3_codex/investigation/results/codex_omitted_artifacts.json`.

| Item | Why not pushed / how to recover |
| --- | --- |
| Full source checkpoint, 276,736,084 bytes; MD5 `46e08a1f5e7103d5aae6967be2d282b0` | Over 100 MB and unnecessary for fresh finetuning; the exact inference model's stripped FP16 copy is included. For archival transfer only, scp/USB the read-only original `yolov3_test/runs/train/exp2/weights/best.pt` or our `baseline_80class.pt`; never commit it. |
| Expanded COCO images/labels, roughly 27 GB | Dataset directory has no single-file MD5; recreate from the official archives above. Optional SCP/USB from the original read-only data path; copy, do not move/delete. The omitted manifest records per-image SHA-256 hashes. |
| Original-machine `codex_public_manifest.json`, 27,866,217 bytes | Data-derived paths/hash inventory; regenerate with `prepare_data.py` on each machine. Its MD5 is in the omitted-artifact inventory. |
| Two first-100 FP32 prediction JSONs, about 11 MB each | Keep only their small metric summaries here. Recreate with `judge.py` and the archived diagnostic manifest after rebasing its data paths; not needed to start training. |
| Original 79-class/shifted checkpoints and duplicate merged weights | Not the starting model; avoid extra LFS objects. Optional historical diagnosis only, transferable by SCP/USB. |
| Regenerable old compiler-test xmodel gzip | Compiler logs/verdicts are included; regenerate from the source weights/toolchain if required. It is not a trained Codex candidate. |
| Another agent's live scripts/KPI outputs and shared environments | Deliberately excluded. Use the original shared harness read-only when board testing. Do not copy venvs, keys, `.env`, or `.claude/` into Git. |

For an optional archival copy, the user must supply the ORIGINAL workstation's reachable SSH
hostname/IP (not the board address):

```bash
scp "$ORIGINAL_WORKSTATION:/home/aesicdab/Documents/Yolo_v3_AB_New_Clone/yolov3_codex/baseline_80class.pt" ./
md5sum baseline_80class.pt
# Expected: 46e08a1f5e7103d5aae6967be2d282b0
```

No original workstation SSH endpoint was supplied, so this handoff does not invent one.
Do not transfer the 276 MB file for routine training; the LFS checkpoint is sufficient.

## Verification before/after publication

The handoff commit introduces only Codex files plus this root documentation, one 69.3 MB LFS
checkpoint, supporting source copies and small diagnostics. Existing files inherited from the
base repository are unchanged. No datasets or protected other-agent paths are introduced.
The original live checkout's HEAD/index fingerprint is checked separately. Final commit/ref,
introduced-file inventory and verification are recorded in the final chat response.
