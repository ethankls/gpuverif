#include "compute/bandwidth.hpp"
#include "build_info.hpp"
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>

int main(int argc, char** argv) {
    const auto wall_start = std::chrono::system_clock::now();
    const auto start = std::chrono::steady_clock::now();
    const auto stamp = std::chrono::system_clock::to_time_t(wall_start);
    const auto utc = *std::gmtime(&stamp);
    std::ostringstream time;
    time << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    compute::Result r;
    try {
        r.config = compute::parse_config(argc, argv);
        auto backend = compute::make_backend();
        r = compute::run(*backend, r.config);
    } catch (const std::exception& e) { r.error = e.what(); }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout.imbue(std::locale::classic());
    std::cout << "{\"schema_version\":\"1.0\",\"benchmark\":\"memory_copy\",\"unit\":\"GB/s\",\"device\":";
    std::string name;
    for (const auto& d : r.devices) if (d.ordinal == r.config.device) name = d.name;
    std::cout << compute::quote_json(name) << ",\"validated\":" << (r.summary ? "true" : "false")
        << ",\"provenance\":" << compute::quote_json(r.summary ? "measured" : "unavailable")
        << ",\"execution_status\":" << compute::quote_json(r.status)
        << ",\"acceptance\":\"inconclusive\",\"errors\":[";
    if (!r.error.empty()) std::cout << compute::quote_json(r.error);
    std::cout << "],\"samples\":[";
    std::cout << std::setprecision(17);
    if (r.summary) {
        for (std::size_t i = 0; i < r.samples.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << static_cast<double>(r.config.bytes) / (r.samples[i].duration_ms * 1e6);
        }
    }
    std::cout << "],\"rate_definition\":\"payload_bytes/seconds/1e9\",\"native_details\":" << compute::json(r)
        << ",\"run_id\":" << compute::quote_json(time.str() + "-" + std::to_string(wall_start.time_since_epoch().count()))
        << ",\"started_at_utc\":" << compute::quote_json(time.str())
        << ",\"elapsed_seconds\":" << elapsed
        << ",\"benchmark_version\":\"0.1.0\",\"build\":{\"source_revision\":" << compute::quote_json(COMPUTE_REVISION)
        << ",\"source_dirty\":" << COMPUTE_DIRTY
        << ",\"source_digest\":" << compute::quote_json(COMPUTE_DIGEST)
        << ",\"compiler\":" << compute::quote_json(COMPUTE_COMPILER)
        << ",\"cuda_compiler\":" << compute::quote_json(COMPUTE_CUDA_COMPILER)
        << ",\"cuda_architectures\":" << compute::quote_json(COMPUTE_ARCHITECTURES)
        << ",\"configuration\":" << compute::quote_json(COMPUTE_BUILD_TYPE) << "}}\n";
    return r.status == "completed" ? 0 : r.status == "unsupported" ? 77 : 1;
}
