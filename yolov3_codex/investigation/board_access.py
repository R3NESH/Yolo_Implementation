"""Shared mkdir-based VCK190 ownership protocol; no model or probe runs on import."""
import os
from pathlib import PurePosixPath
import shlex
import subprocess
import sys
import time
import uuid

LOCK_DIR = "/tmp/vck190.lock"
CODEX_BOARD_ROOT = "/SD_Card_Backup/Codex"


def codex_directory(path):
    path = PurePosixPath(path)
    root = PurePosixPath(CODEX_BOARD_ROOT)
    if ".." in path.parts or (path != root and root not in path.parents):
        raise ValueError("board writes must stay under " + CODEX_BOARD_ROOT)
    return str(path)


class BoardLock:
    def __init__(self, host, purpose, retry_seconds=15, wait_seconds=None):
        self.host, self.purpose = host, purpose
        self.retry_seconds, self.wait_seconds = retry_seconds, wait_seconds
        self.token, self.acquired = uuid.uuid4().hex, False
        self.directory = LOCK_DIR
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                    "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15",
                    "-o", "ServerAliveCountMax=3", host]

    def _call(self, command, **kwargs):
        return subprocess.run(self.ssh + [command], **kwargs)

    def acquire(self):
        lock = shlex.quote(self.directory)
        owner = shlex.quote("codex %s token=%s" % (self.purpose, self.token))
        command = ("if mkdir " + lock + " 2>/dev/null; then "
                   "printf '%s %s\\n' " + owner + " \"$(date)\" > " + lock + "/owner; "
                   "else cat " + lock + "/owner 2>/dev/null; exit 75; fi")
        start = time.monotonic()
        while True:
            result = self._call(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            if result.returncode == 0:
                self.acquired = True
                return self
            if result.returncode != 75:
                raise RuntimeError("board lock SSH failed: " + result.stderr.strip())
            print("Board busy: " + (result.stdout.strip() or "owner file not yet available"), flush=True)
            if self.wait_seconds is not None and time.monotonic() - start >= self.wait_seconds:
                raise TimeoutError("board remains owned by another job")
            time.sleep(min(15, self.retry_seconds))

    def run(self, argv, cwd=None, seconds=3600, **kwargs):
        if not self.acquired:
            raise RuntimeError("take the shared board directory lock before a board job")
        lock = shlex.quote(self.directory)
        token = shlex.quote("token=" + self.token)
        command = ("grep -F -q -- " + token + " " + lock + "/owner || exit 77\n"
                   "test ! -e " + lock + "/job.pid || exit 76\n"
                   "printf '%s\\n' \"$$\" > " + lock + "/job.pid\n"
                   "codex_job_complete=0\n"
                   "trap 'if [ \"$codex_job_complete\" = 1 ]; then rm -f " + lock + "/job.pid; fi' EXIT\n"
                   "trap 'exit 130' HUP INT TERM\n"
                   "export CODEX_BOARD_LOCK_TOKEN=" + shlex.quote(self.token) + "\n")
        if cwd:
            command += "cd " + shlex.quote(codex_directory(cwd)) + " || exit 72\n"
        command += ("timeout -k 5 " + str(int(seconds)) + " " + shlex.join([str(v) for v in argv]) + "\n"
                    "codex_job_status=$?\n"
                    "codex_job_complete=1\n"
                    "exit \"$codex_job_status\"")
        kwargs.setdefault("check", True)
        kwargs.setdefault("timeout", seconds + 30)
        return self._call(command, **kwargs)

    def release(self):
        if not self.acquired:
            return
        lock = shlex.quote(self.directory)
        command = ("grep -F -q -- " + shlex.quote("token=" + self.token) + " " + lock + "/owner || exit 77\n"
                   "test ! -e " + lock + "/job.pid || exit 76\n"
                   "rm -rf " + lock)
        result = self._call(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
        if result.returncode:
            raise RuntimeError("lock retained: ownership changed or a board job may still be active; inspect " + self.directory + "/owner")
        self.acquired = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, kind, value, traceback):
        try:
            self.release()
        except Exception as error:
            if kind is None:
                raise
            print(str(error), file=sys.stderr)
        return False


def require_board_lock():
    """Raw DPU backend must be launched by a BoardLock.run wrapper, not standalone."""
    from pathlib import Path
    token = os.environ.get("CODEX_BOARD_LOCK_TOKEN")
    owner = Path(LOCK_DIR) / "owner"
    if not token or not owner.is_file() or ("token=" + token) not in owner.read_text():
        raise RuntimeError("raw DPU inference requires the shared /tmp/vck190.lock owned by this Codex job")
