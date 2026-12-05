"""Admission checks for our validation jobs; no recorder process changes."""
import json,subprocess,time
from pathlib import Path


def capacity():
    backends=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if len(args)>1 and args[1].endswith(b'/sim_backend.py'):
            backends.append(int(proc.name))
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.free',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,check=True)
        utilization,free=(float(x.strip()) for x in result.stdout.splitlines()[0].split(','))
    except (OSError,ValueError,subprocess.SubprocessError):
        return dict(ready=False,reason='gpu_status_unavailable',backends=backends)
    ready=len(backends)<4 and free>=8192 and utilization<85
    return dict(ready=ready,backends=backends,gpu_utilization_percent=utilization,
        free_memory_mib=free,maximum_backends=4,required_free_memory_mib=8192,
        reason='capacity_available' if ready else 'gpu_or_process_capacity')
