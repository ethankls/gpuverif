#include "compute/bandwidth.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace compute {
void validate_config(const Config& c) {
    if (c.device < 0 || c.bytes == 0 || c.bytes > 256ULL * 1024 * 1024 ||
        c.samples == 0 || c.samples > 100 || c.warmup > 20)
        throw std::invalid_argument("device must be nonnegative; bytes 1..268435456; samples 1..100; warmup 0..20");
}
Config parse_config(int argc, const char* const* argv) {
    Config c;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[i + 1];
        std::uint64_t n = 0;
        const auto p = std::from_chars(value.data(), value.data() + value.size(), n);
        if (p.ec != std::errc{} || p.ptr != value.data() + value.size())
            throw std::invalid_argument("invalid unsigned integer for " + key);
        if (key == "--bytes" && n <= std::numeric_limits<std::size_t>::max()) c.bytes = static_cast<std::size_t>(n);
        else if (key == "--device" && n <= static_cast<unsigned>(std::numeric_limits<int>::max())) c.device = static_cast<int>(n);
        else if (key == "--samples" && n <= std::numeric_limits<unsigned>::max()) c.samples = static_cast<unsigned>(n);
        else if (key == "--warmup" && n <= std::numeric_limits<unsigned>::max()) c.warmup = static_cast<unsigned>(n);
        else throw std::invalid_argument("unknown option or out-of-range value for " + key);
    }
    validate_config(c);
    return c;
}
Result run(Backend& backend, const Config& c) {
    Result r; r.config = c;
    bool prepared = false;
    try {
        validate_config(c);
        r.devices = backend.discover();
        if (r.devices.empty()) throw Unsupported("no visible CUDA device");
        if (std::none_of(r.devices.begin(), r.devices.end(), [&](const auto& d) { return d.ordinal == c.device; }))
            throw std::invalid_argument("selected device is not visible");
        std::vector<std::uint8_t> pattern(c.bytes);
        for (std::size_t i = 0; i < pattern.size(); ++i)
            pattern[i] = static_cast<std::uint8_t>((i * 131U + (i >> 8U) * 17U + 29U) & 255U);
        prepared = true;
        backend.prepare(c, pattern);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (unsigned i = 0; i < c.warmup + c.samples; ++i) {
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("10-second sampling budget exhausted");
            const double ms = backend.copy();
            if (i >= c.warmup) r.samples.push_back({ms, false});
            const bool valid = backend.readback() == pattern;
            if (i >= c.warmup) r.samples.back().validated = valid;
            if (!valid) throw std::runtime_error("device copy failed exact full-buffer validation");
            if (!std::isfinite(ms) || ms <= 0) throw std::runtime_error("CUDA event duration must be finite and positive");
        }
        backend.finish(); prepared = false;
        std::vector<double> times;
        for (const auto& s : r.samples) times.push_back(s.duration_ms);
        std::sort(times.begin(), times.end());
        const auto n = times.size();
        const double median = n % 2 ? times[n / 2] : (times[n / 2 - 1] + times[n / 2]) / 2;
        const double rate = static_cast<double>(c.bytes) / (median * 1e6);
        r.summary = Summary{median, times.front(), times.back(), rate, 2 * rate};
        r.status = "completed";
    } catch (const Unsupported& e) { r.status = "unsupported"; r.error = e.what(); }
      catch (const std::exception& e) { r.error = e.what(); }
    if (prepared) {
        try { backend.finish(); }
        catch (const std::exception& e) { r.error += std::string("; cleanup: ") + e.what(); }
    }
    return r;
}
std::string quote_json(const std::string& text) {
    std::ostringstream out; out.imbue(std::locale::classic()); out << '"';
    for (const unsigned char c : text) {
        switch (c) {
        case '"': out << "\\\""; break;
        case '\\': out << "\\\\"; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (c < 32 || c >= 127) out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(c) << std::dec;
            else out << c;
        }
    }
    out << '"'; return out.str();
}
}
