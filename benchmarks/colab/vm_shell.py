"""Run a shell command on a Colab VM through ``colab exec`` (SSH is not available).

Usage: colab --auth=adc --config ... exec -s SESSION -f benchmarks/colab/vm_shell.py \
           --env VM_CMD='...' [--env VM_DETACH=1 --env VM_LOG=/content/out/job.log]
With VM_DETACH=1 the command starts in a new session (survives the exec call) and logs to
VM_LOG; otherwise it runs to completion and its output is printed.
"""

import os
import subprocess

cmd = os.environ["VM_CMD"]
if os.environ.get("VM_DETACH") == "1":
    log = os.environ.get("VM_LOG", "/content/out/job.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "ab") as fh:
        p = subprocess.Popen(
            ["bash", "-c", cmd], stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
        )
    print(f"DETACHED pid={p.pid} log={log}")
else:
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    print(r.stdout[-20000:])
    print(r.stderr[-5000:])
    print(f"EXIT {r.returncode}")
