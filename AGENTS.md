# Start here

Read HANDOFF.md before continuing. Work only on YOLOv3, inside yolov3_codex/.

GPU training belongs ONLY on the user's other, idle machine. No Codex GPU job may
start or continue on the original shared workstation. The earlier "proceed"
authorization does not override this machine restriction.

Board tests belong ONLY on the original workstation. Use root@192.168.1.21,
the shared mkdir lock /tmp/vck190.lock, and /SD_Card_Backup/Codex/ for our files.
Do not delete another owner's lock or modify /SD_Card_Backup/YoloV3/.

Never alter the original shared checkout's branch/index, stage its existing renames,
or change the other agent's protected files. Use a separate worktree for Git work.
Push only to codex/yolov3, never to main and never with --force.

No datasets, credentials, .env files, .claude/, full training checkpoints or files
over 100 MB may be committed. New .pt/.pth/.xmodel artifacts must use Git LFS;
publish only stripped FP16 checkpoints under 100 MB and minimize LFS uploads.
