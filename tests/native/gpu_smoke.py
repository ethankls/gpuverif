import json
import subprocess
import sys

for size in (1, 257, 65539):
    p = subprocess.run([sys.argv[1], "--bytes", str(size), "--samples", "2", "--warmup", "1"],
                       text=True, capture_output=True, timeout=8)
    r = json.loads(p.stdout)
    if r["execution_status"] == "unsupported":
        print(r["errors"])
        sys.exit(77)
    assert p.returncode == 0, r
    assert r["validated"] is True and len(r["samples"]) == 2
    assert all(x > 0 for x in r["samples"])
    assert all(x["validated"] for x in r["native_details"]["raw_samples"])
print("GPU exact-byte irregular-size checks passed; timings are smoke checks only")
