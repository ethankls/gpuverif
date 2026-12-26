#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace compute {
struct Config {
    int device = 0;
    std::size_t bytes = 16 * 1024 * 1024;
    unsigned samples = 5;
    unsigned warmup = 2;
};
struct DeviceInfo {
    int ordinal = 0;
    std::string name;
    std::string uuid;
    std::uint64_t total_memory_bytes = 0;
    int compute_major = 0;
    int compute_minor = 0;
    int runtime_version = 0;
    int driver_version = 0;
    int l2_cache_bytes = 0;
};
struct Sample {
    double duration_ms = 0;
    bool validated = false;
};
struct Summary {
    double median_ms;
    double min_ms;
    double max_ms;
    double payload_gb_s;
    double effective_gb_s;
};
struct Result {
    Config config;
    std::string status = "error";
    std::vector<DeviceInfo> devices;
    std::vector<Sample> samples;
    std::optional<Summary> summary;
    std::string error;
};
class Unsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::vector<DeviceInfo> discover() = 0;
    virtual void prepare(const Config&, const std::vector<std::uint8_t>&) = 0;
    virtual double copy() = 0;
    virtual std::vector<std::uint8_t> readback() = 0;
    virtual void finish() = 0;
};
void validate_config(const Config& config);
Config parse_config(int argc, const char* const* argv);
Result run(Backend& backend, const Config& config);
std::unique_ptr<Backend> make_backend();
std::string json(const Result& result);
std::string quote_json(const std::string& text);
}
