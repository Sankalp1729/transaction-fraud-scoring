"""Measure the frozen fraud model through real local Uvicorn HTTP."""

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from api import ROOT
from phase3_cv import save, sha256


def measure(client, workers, count, warmup):
    payload = {"components": [0.] * 28, "amount": 50.}

    def request(_):
        started = time.perf_counter_ns()
        response = client.post("/score", json=payload).raise_for_status().json()
        if not (0 <= response["fraud_score"] <= 1 and isinstance(response["review"], bool)):
            raise ValueError("Unexpected score response")
        return (time.perf_counter_ns() - started) / 1e6

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(request, range(warmup)))
        times = list(pool.map(request, range(count)))
    p50, p95, p99 = np.percentile(times, [50, 95, 99]).tolist()
    return {"concurrency": workers, "warmup": warmup, "requests": count,
            "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    result = json.loads((args.run / "metrics.json").read_bytes())
    model = ROOT / result["model_path"]
    if sha256(model) != result["model_sha256"]:
        raise ValueError("The serving model differs from the evaluated artifact")
    spec = json.loads((ROOT / "protocols/stage-b3.json").read_bytes())["http"]
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    command = [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port),
               "--workers", "1", "--no-access-log"]
    settings = {**os.environ, "FRAUD_MODEL_ARTIFACT": str(model), "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1"}
    with (args.run / "uvicorn.log").open("xb") as log:
        server = subprocess.Popen(command, cwd=ROOT, env=settings, stdout=log, stderr=log)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as client:
                for _ in range(60):
                    if server.poll() is not None:
                        raise RuntimeError("Uvicorn exited before serving")
                    try:
                        client.get("/health").raise_for_status()
                        break
                    except httpx.ConnectError:
                        time.sleep(.25)
                else:
                    raise RuntimeError("Uvicorn did not start")
                summaries = []
                for workers in spec["concurrency"]:
                    summary, samples = measure(client, workers, spec["requests"], spec["warmup"])
                    summaries.append(summary)
                    save(args.run / f"http-samples-{workers}.json", samples)
        finally:
            server.terminate()
            server.wait(timeout=15)
    cpu = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    receipt = {"basis": "synthetic request, fitted fraud model, single-worker Uvicorn loopback HTTP",
               "command": [Path(sys.executable).name, *sys.orig_argv[1:]], "uvicorn_args": command[1:],
               "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "model_sha256": result["model_sha256"], "cpu": cpu, "logical_cpus": os.cpu_count(),
               "os": platform.platform(), "python": sys.version,
               "packages": {name: metadata.version(name) for name in ("httpx", "uvicorn", "xgboost")},
               "runs": summaries}
    save(args.run / "http-latency.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
