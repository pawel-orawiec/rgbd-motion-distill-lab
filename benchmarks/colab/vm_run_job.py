"""Run a shell job in the foreground of the Colab kernel, streaming its output.

Keeping the kernel busy (instead of detaching) keeps the runtime visibly active, and streamed
output lets the local side save each artifact as soon as it is written.

Usage: colab ... exec -s SESSION -f benchmarks/colab/vm_run_job.py --timeout 0 \
           --env VM_JOB=/content/repo/benchmarks/colab/r0_l4_job.sh \
           [--env R0_STAGES="depth teacher"]
"""

import os
import subprocess

job = os.environ["VM_JOB"]
log_path = os.environ.get("VM_LOG", "/content/out/job.log")
os.makedirs(os.path.dirname(log_path), exist_ok=True)
proc = subprocess.Popen(
    ["bash", job], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
assert proc.stdout is not None
with open(log_path, "a", encoding="utf-8") as log:
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
rc = proc.wait()
print("JOB_OK" if rc == 0 else f"JOB_FAILED rc={rc}", flush=True)
