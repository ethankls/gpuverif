#include "compute/bandwidth.hpp"
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
namespace compute {
std::string json(const Result& r) {
    std::ostringstream out; out.imbue(std::locale::classic()); out << std::setprecision(17);
    out << "{\"config\":{\"device\":" << r.config.device << ",\"bytes\":" << r.config.bytes
        << ",\"samples\":" << r.config.samples << ",\"warmup\":" << r.config.warmup
        << "},\"timing\":\"CUDA events on one nonblocking stream; D2D copy only\",\"validation\":\"exact full-buffer byte comparison after every copy including warmup\",\"telemetry\":null,\"raw_samples\":[";
    for (std::size_t i = 0; i < r.samples.size(); ++i) {
        if (i) out << ',';
        out << "{\"duration_ms\":";
        if (std::isfinite(r.samples[i].duration_ms)) out << r.samples[i].duration_ms; else out << "null";
        out << ",\"validated\":" << (r.samples[i].validated ? "true" : "false") << '}';
    }
    out << "],\"devices\":[";
    for (std::size_t i = 0; i < r.devices.size(); ++i) {
        if (i) out << ',';
        const auto& d = r.devices[i];
        out << "{\"ordinal\":" << d.ordinal << ",\"name\":" << quote_json(d.name) << ",\"uuid\":" << quote_json(d.uuid)
            << ",\"total_memory_bytes\":" << d.total_memory_bytes << ",\"compute_major\":" << d.compute_major
            << ",\"compute_minor\":" << d.compute_minor << ",\"runtime_version\":" << d.runtime_version
            << ",\"driver_version\":" << d.driver_version << ",\"l2_cache_bytes\":" << d.l2_cache_bytes << '}';
    }
    out << "],\"summary\":";
    if (r.summary) {
        const auto& s = *r.summary;
        out << "{\"median_ms\":" << s.median_ms << ",\"min_ms\":" << s.min_ms << ",\"max_ms\":" << s.max_ms
            << ",\"payload_gb_s_from_median_duration\":" << s.payload_gb_s
            << ",\"effective_gb_s_from_median_duration\":" << s.effective_gb_s << '}';
    } else out << "null";
    out << '}'; return out.str();
}
}
