#include "compute/bandwidth.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
class Fake final : public compute::Backend {
public:
    bool corrupt = false;
    bool fail_finish = false;
    bool fail_readback = false;
    bool fail_copy = false;
    bool truncate = false;
    bool no_devices = false;
    bool finished = false;
    unsigned calls = 0;
    double duration = 2;
    std::vector<double> durations;
    std::vector<std::uint8_t> expected;
    std::vector<compute::DeviceInfo> discover() override { if (no_devices) return {}; return {{0, "fake", "synthetic", 1000000}}; }
    void prepare(const compute::Config&, const std::vector<std::uint8_t>& pattern) override { expected = pattern; }
    double copy() override { ++calls; if (fail_copy) throw std::runtime_error("completion error"); return durations.empty() ? duration : durations.at(calls - 1); }
    std::vector<std::uint8_t> readback() override {
        if (fail_readback) throw std::runtime_error("readback error");
        auto out = expected;
        if (truncate) out.pop_back();
        if (corrupt) out.back() ^= 1;
        return out;
    }
    void finish() override { finished = true; if (fail_finish) throw std::runtime_error("cleanup error"); }
};
}
int main() {
    try {
        compute::Config c;
        c.bytes = 1000; c.samples = 3; c.warmup = 1;
        Fake good;
        auto r = compute::run(good, c);
        require(r.status == "completed" && r.summary.has_value(), "valid run must report summary");
        require(good.calls == 4 && good.finished, "warmup and cleanup must run");
        require(r.samples.size() == 3 && r.summary->median_ms == 2, "raw samples and median");
        require(std::abs(r.summary->payload_gb_s - 0.0005) < 1e-12, "N/t decimal rate");
        require(std::abs(r.summary->effective_gb_s - 0.001) < 1e-12, "2N/t decimal rate");
        Fake varied; varied.durations = {5, 1, 3, 2};
        auto varying = compute::run(varied, c);
        require(varying.summary && varying.summary->median_ms == 2 && varying.summary->min_ms == 1 && varying.summary->max_ms == 3, "varied durations use median and full range");
        auto even_config = c; even_config.samples = 4; even_config.warmup = 0;
        Fake even; even.durations = {4, 1, 2, 8};
        auto even_result = compute::run(even, even_config);
        require(even_result.summary && even_result.summary->median_ms == 3 && even_result.samples.size() == 4, "even median averages middle durations without exclusions");
        Fake corrupt; corrupt.corrupt = true;
        r = compute::run(corrupt, c);
        require(r.status == "error" && !r.summary && corrupt.finished, "corruption must suppress performance");
        c.warmup = 0;
        for (int fault = 0; fault < 4; ++fault) {
            Fake bad;
            bad.fail_finish = fault == 0; bad.fail_readback = fault == 1;
            bad.fail_copy = fault == 2; bad.truncate = fault == 3;
            auto failed = compute::run(bad, c);
            require(failed.status == "error" && !failed.summary && bad.finished, "backend failures suppress metrics and clean up");
        }
        Fake missing; missing.no_devices = true;
        require(compute::run(missing, c).status == "unsupported", "no devices must be unsupported");
        Fake invalid_device;
        auto other = c; other.device = 1;
        require(compute::run(invalid_device, other).status == "error", "invisible ordinal must reject");
        for (double d : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            Fake bad; bad.duration = d;
            r = compute::run(bad, c);
            require(r.status == "error" && !r.summary && bad.finished, "invalid duration must suppress rates");
        }
        for (const char* value : {"-1", "0", "18446744073709551616", "12x"}) {
            const char* argv[] = {"benchmark", "--bytes", value};
            bool rejected = false;
            try { compute::parse_config(3, argv); } catch (const std::exception&) { rejected = true; }
            require(rejected, "invalid size must reject");
        }
        const char* args[] = {"benchmark", "--device", "-1"};
        bool rejected = false;
        try { compute::parse_config(3, args); } catch (const std::exception&) { rejected = true; }
        require(rejected, "negative device must reject");
        require(compute::quote_json("a\"\n\\\x01") == "\"a\\\"\\n\\\\\\u0001\"", "JSON escaping");
        std::cout << "native core checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
