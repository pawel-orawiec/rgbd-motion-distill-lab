"""Follow a detached job's log on the Colab VM until it ends (keeps the kernel busy).

Usage: colab ... exec -s SESSION -f benchmarks/colab/vm_tail.py --timeout 0 \
           --env VM_LOG=/content/out/r2_job.log [--env VM_FROM=<byte offset>]
Prints every new line and, every 20 s, ``TAIL_AT <offset>`` (bytes consumed so far); returns
when a line starts with JOB_OK or JOB_FAILED. If this exec is lost, the job keeps running; start
another follower with VM_FROM set to the last ``TAIL_AT`` (a few lines may repeat).
"""

import os
import time

path = os.environ.get("VM_LOG", "/content/out/job.log")
pos = int(os.environ.get("VM_FROM", "0"))
while not os.path.exists(path):
    time.sleep(2)
with open(path, encoding="utf-8", errors="replace") as fh:
    fh.seek(pos)
    buf = ""
    mark = time.monotonic()
    while True:
        if time.monotonic() - mark > 20:
            print(f"TAIL_AT {fh.tell() - len(buf.encode())}", flush=True)
            mark = time.monotonic()
        chunk = fh.read()
        if not chunk:
            time.sleep(2)
            continue
        buf += chunk
        *lines, buf = buf.split("\n")
        for line in lines:
            print(line, flush=True)
            if line.startswith(("JOB_OK", "JOB_FAILED")):
                print(f"TAIL_END offset={fh.tell()}", flush=True)
                raise SystemExit(0)
