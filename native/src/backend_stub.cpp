#include "compute/bandwidth.hpp"
namespace compute {
namespace {
class NoCuda final : public Backend {
    std::vector<DeviceInfo> discover() override { throw Unsupported("native component built without CUDA toolkit support"); }
    void prepare(const Config&, const std::vector<std::uint8_t>&) override { throw Unsupported("CUDA unavailable"); }
    double copy() override { throw Unsupported("CUDA unavailable"); }
    std::vector<std::uint8_t> readback() override { throw Unsupported("CUDA unavailable"); }
    void finish() override {}
};
}
std::unique_ptr<Backend> make_backend() { return std::make_unique<NoCuda>(); }
}
