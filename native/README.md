# Native memory-copy benchmark

Build a release executable on a CPU-only machine:

```sh
cmake -S native -B /tmp/compute-release -DCMAKE_BUILD_TYPE=Release -DCOMPUTE_ENABLE_CUDA=OFF
cmake --build /tmp/compute-release --parallel 2
ctest --test-dir /tmp/compute-release --output-on-failure --no-tests=error
/tmp/compute-release/compute-bandwidth
```

The executable prints one JSON record. Exit code 77 means unsupported, 1 means an execution or configuration error, and 0 means validated measurement completion. Acceptance remains inconclusive because this component has no acceptance policy. CPU-only output has an empty device name, empty throughput samples, and an explicit unsupported reason. It never invents a GPU.

Build with a CUDA toolkit and an explicit target architecture, for example `75` for a Turing device:

```sh
cmake -S native -B /tmp/compute-cuda -DCMAKE_BUILD_TYPE=Release -DCOMPUTE_REQUIRE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build /tmp/compute-cuda --parallel 2
ctest --test-dir /tmp/compute-cuda --output-on-failure --no-tests=error
```

Select the architecture for your actual deployment. `COMPUTE_REQUIRE_CUDA=ON` fails configuration when CUDA compilation is unavailable. CUDA is optional by default. Set `COMPUTE_ENABLE_CUDA=OFF` to guarantee a build without CUDA linkage. CUDA builds require toolkit support for C++17 and the device UUID property. No third-party runtime dependencies are added to CPU builds. Tests additionally use Python 3's standard library.

Run the smallest reproducible hardware check within a permitted allocation:

```sh
timeout 15s /tmp/compute-cuda/compute-bandwidth --device 0 --bytes 65539 --samples 2 --warmup 1 > /tmp/copy-smoke.json
python3 native/replay.py /tmp/copy-smoke.json
```

Visible ordinals respect CUDA visibility configuration. Discovery records all visible devices with model, UUID, compute capability, device memory, L2 size, runtime, and driver. Treat UUIDs as private when sharing output. No topology or telemetry inference is made. Unsupported telemetry is `null`.

The default workload copies 16 MiB between device allocations, with two warmups and five measured samples. Bounds are 1 byte to 256 MiB per buffer, 1 to 100 samples, and 0 to 20 warmups. Three device buffers must occupy at most half of currently free device memory. The controller stops starting iterations after a 10-second sampling budget. This check cannot interrupt a hung CUDA operation; use an external timeout as shown. GPU CTest checks use 1, 257, and 65539 bytes and skip explicitly without supported hardware.

Initialization uploads the source and poison buffers on the benchmark stream and explicitly synchronizes that stream before host initialization buffers can be released. Initialization completes before any timing event.

Each iteration restores the destination from a separate poison buffer containing the bitwise complement of every source byte. Source data uses a deterministic, nonuniform byte pattern. A copy that does nothing therefore fails even after earlier successful copies. The poison copy precedes the start event on the same stream. CUDA events bracket only one `cudaMemcpyAsync` device-to-device operation on that stream, and the stop event completes before elapsed time is read. Full-buffer device-to-host readback and exact byte comparison follow every copy, including warmups. No tolerance applies. Allocation, initialization, poison copy, validation, JSON, and host overhead are outside the measured interval.

Top-level schema version `1.0` follows the supplied shared contract. `device` is the selected measured model, `benchmark` is `memory_copy`, `unit` is `GB/s`, and `samples` contains individual payload rates `N / seconds / 1e9`. Actual results have `provenance: measured`. Failed or unavailable runs have `validated: false`, `samples: []`, and `provenance: unavailable`. Additional fields retain execution errors, configuration, raw durations in milliseconds, device discovery, and build provenance. Non-finite failed timings are JSON `null`. Throughput appears only after all warmups and samples validate, durations are finite and positive, and explicit cleanup succeeds.

`native_details.summary` reports median duration, minimum, maximum, and rates derived from median duration. For even sample counts, the median is the arithmetic mean of the two middle durations. Effective read-plus-write bandwidth is `2*N/t`; payload bandwidth is `N/t`. Both use decimal GB/s. The replay report instead calculates the median of top-level rate samples, which can differ for even counts. There are no tail-percentile claims or dropped slow samples. Timing is device execution, while `elapsed_seconds` is monotonic end-to-end host duration.

This smoke workload can fit in L2 and reuses buffers. The poison operation also affects cache state. Results describe this copy workload and do not establish physical DRAM traffic, peak DRAM bandwidth, or application throughput. There is no performance baseline or comparison in this milestone. Use a coordinated protocol with sizes larger than L2 before assessing sustained device-memory bandwidth.

The build records the source revision, dirty state at CMake configuration, a SHA-256 digest of ordered native source-file hashes, compiler versions, build type, and CUDA architectures. Configure again after source or Git changes to refresh provenance. Keep the same toolchain and architecture when reproducing a build. Source digest includes untracked native source files; no full environment or host names are collected. Dirty-state provenance is not a substitute for preserving the matching source patch with private run artifacts.

Buffers, stream, and events have noncopyable RAII owners. Normal cleanup checks CUDA return values and suppresses metrics on failure. Destructors provide nonthrowing fallback release during unwinding; destructor errors cannot be reported safely. CUDA discovery, allocation, copy, event, completion, readback, and explicit release errors include the operation and visible device ordinal. An unavailable driver is an execution error rather than a fabricated no-device result.

Replay the supplied synthetic fixture without loading CUDA:

```sh
python3 native/replay.py tests/native/synthetic.json
```

The expected output has median `242.100 GB/s`, range `241.200..243.800`, three samples, and `provenance=synthetic`. It is a rendering test and provides no physical performance evidence.
