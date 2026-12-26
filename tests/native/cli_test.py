import importlib.util
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
binary = sys.argv[1]
required = {"schema_version": str, "device": str, "benchmark": str, "unit": str,
            "samples": list, "validated": bool, "provenance": str}
for options in (["--bytes", "-1"], ["--device", "2147483648"], ["--samples", "0"],
                ["--warmup", "21"], ["--wat", "1"], ["--bytes"],
                ["--bytes", "268435457"], ["--samples", "1", "--bytes", "257"]):
    p = subprocess.run([binary, *options], capture_output=True, text=True, timeout=15)
    r = json.loads(p.stdout)
    assert all(type(r[k]) is kind for k, kind in required.items()), r
    assert r["schema_version"] == "1.0" and r["benchmark"] == "memory_copy" and r["unit"] == "GB/s"
    if options != ["--samples", "1", "--bytes", "257"]:
        assert p.returncode == 1 and r["execution_status"] == "error", r
    if p.returncode != 0:
        assert r["validated"] is False and r["samples"] == [] and r["errors"], r
        assert r["native_details"]["summary"] is None and r["provenance"] == "unavailable"
    else:
        assert r["validated"] and r["provenance"] == "measured" and len(r["samples"]) == 1
    assert r["acceptance"] == "inconclusive"

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("replay", root / "native/replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
fixture = json.loads(Path(__file__).with_name("synthetic.json").read_text())
assert all(type(fixture[k]) is kind for k, kind in required.items())
assert replay.summarize(fixture) == ("NVIDIA GTX 1660 Ti: median 242.100 GB/s payload; "
    "range 241.200..243.800; n=3; provenance=synthetic; acceptance=inconclusive")
for changes in ({"schema_version": "2.0"}, {"validated": False}, {"samples": []},
                {"samples": [True]}, {"samples": [float("nan")]}, {"samples": [-1]}):
    try:
        replay.summarize(dict(fixture, **changes))
    except ValueError:
        pass
    else:
        raise AssertionError(changes)
print("CLI contract, failure output and synthetic replay checks passed")
