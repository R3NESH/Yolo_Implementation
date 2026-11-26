# YOLOv3 continuation instructions

Read ../HANDOFF.md first. Work only on YOLOv3 in this folder.

## Machine restriction (latest instruction)

No Codex GPU job may start or continue on the original shared workstation.
The earlier request to proceed is superseded there. Training is authorized on the
user's OTHER idle machine: check its GPU is idle, use an isolated environment,
and run the CPU and memory smoke checks before a longer finetune.
No GPU training has occurred in this work; no optimizer resume state exists.

## Original workstation and board

The board remains attached to the ORIGINAL workstation, root@192.168.1.21.
Use /SD_Card_Backup/Codex/ for writes and treat /SD_Card_Backup/YoloV3/ as read-only.
Acquire the shared /tmp/vck190.lock directory before inference, xdputil, transfers,
or any heavy board work. Write owner, wait/retry when occupied, and release only
our own completed job's lock. Never remove Claude's lock or infer availability
from an estimated time. Use investigation/board_access.py and final_kpi.py.
Final comparison: unmodified shared host_vck190 scripts from the original machine,
all 5000 val2017 images, confidence .001, IoU .45, tag codex and kpi_codex output.
The protected shared KPI scripts are intentionally not committed to this branch.
Pass --harness-dir pointing at the original checkout's host_vck190 folder there.

## Git, environment, artifacts

Do not change the original checkout's branch/index/staged renames or another agent's
files. Use separate worktrees. Do not install into either shared environment.
Only codex/yolov3 is authorized for publication; never push or force-push main.
Explicitly stage our files; no git add -A. LFS is mandatory for .pt/.pth/.xmodel.
Only stripped FP16 checkpoints under 100 MB may be published; minimize LFS uploads.
Never publish datasets, full runs, .env, credentials, keys, or .claude/.
Original exp2/best.pt and original compiled folders are read-only.

Starting checkpoint: weights/codex_yolov3_baseline_fp16.pt (69,344,263 bytes).
Data: set COCO_ROOT and use data/codex_coco.yaml plus investigation/prepare_data.py.
Do not reuse historical /home/aesicdab paths as new-machine defaults.
Current code uses float finetuning + PTQ; native QAT is not implemented/validated.
