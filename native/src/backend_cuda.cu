#include "compute/bandwidth.hpp"
#include <cuda_runtime.h>
#include <iomanip>
#include <sstream>
#include <utility>

namespace compute {
namespace {
void check(cudaError_t code, const char* operation, int device) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " on visible device " + std::to_string(device) + ": " + cudaGetErrorName(code) + ": " + cudaGetErrorString(code));
}
class Buffer {
public:
    void* ptr = nullptr;
    int device = 0;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void allocate(std::size_t n, int d) { device = d; check(cudaMalloc(&ptr, n), "cudaMalloc", device); }
    void close() { if (ptr) { auto p = std::exchange(ptr, nullptr); check(cudaFree(p), "cudaFree", device); } }
};
class Stream {
public:
    cudaStream_t handle = nullptr;
    int device = 0;
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
    void create(int d) { device = d; check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "cudaStreamCreateWithFlags", device); }
    void close() { if (handle) { auto h = std::exchange(handle, nullptr); check(cudaStreamDestroy(h), "cudaStreamDestroy", device); } }
};
class Event {
public:
    cudaEvent_t handle = nullptr;
    int device = 0;
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { if (handle) cudaEventDestroy(handle); }
    void create(int d) { device = d; check(cudaEventCreate(&handle), "cudaEventCreate", device); }
    void close() { if (handle) { auto h = std::exchange(handle, nullptr); check(cudaEventDestroy(h), "cudaEventDestroy", device); } }
};
class Cuda final : public Backend {
    int device_ = 0;
    std::size_t bytes_ = 0;
    Buffer source_, destination_, poison_;
    Stream stream_;
    Event start_, stop_;
public:
    std::vector<DeviceInfo> discover() override {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice) throw Unsupported("no visible CUDA device");
        check(status, "cudaGetDeviceCount", -1);
        int runtime = 0, driver = 0;
        check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion", -1);
        check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion", -1);
        std::vector<DeviceInfo> out;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            check(cudaGetDeviceProperties(&p, i), "cudaGetDeviceProperties", i);
            std::ostringstream uuid;
            uuid << std::hex << std::setfill('0');
            for (unsigned char byte : p.uuid.bytes) uuid << std::setw(2) << static_cast<unsigned>(byte);
            out.push_back({i, p.name, uuid.str(), p.totalGlobalMem, p.major, p.minor, runtime, driver, p.l2CacheSize});
        }
        return out;
    }
    void prepare(const Config& c, const std::vector<std::uint8_t>& pattern) override {
        device_ = c.device; bytes_ = c.bytes;
        check(cudaSetDevice(device_), "cudaSetDevice", device_);
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo", device_);
        if (bytes_ > free / 6) throw std::runtime_error("three device buffers exceed half of available device memory");
        stream_.create(device_); start_.create(device_); stop_.create(device_);
        source_.allocate(bytes_, device_); destination_.allocate(bytes_, device_); poison_.allocate(bytes_, device_);
        std::vector<std::uint8_t> poison(pattern);
        for (auto& byte : poison) byte ^= 255;
        const auto source_upload = cudaMemcpyAsync(source_.ptr, pattern.data(), bytes_, cudaMemcpyHostToDevice, stream_.handle);
        const auto poison_upload = source_upload == cudaSuccess
            ? cudaMemcpyAsync(poison_.ptr, poison.data(), bytes_, cudaMemcpyHostToDevice, stream_.handle)
            : cudaSuccess;
        const auto completion = cudaStreamSynchronize(stream_.handle);
        check(source_upload, "cudaMemcpyAsync source H2D pageable", device_);
        check(poison_upload, "cudaMemcpyAsync poison H2D pageable", device_);
        check(completion, "cudaStreamSynchronize initialization", device_);
    }
    double copy() override {
        check(cudaMemcpyAsync(destination_.ptr, poison_.ptr, bytes_, cudaMemcpyDeviceToDevice, stream_.handle), "cudaMemcpyAsync poison D2D", device_);
        check(cudaEventRecord(start_.handle, stream_.handle), "cudaEventRecord start", device_);
        check(cudaMemcpyAsync(destination_.ptr, source_.ptr, bytes_, cudaMemcpyDeviceToDevice, stream_.handle), "cudaMemcpyAsync measured D2D", device_);
        check(cudaEventRecord(stop_.handle, stream_.handle), "cudaEventRecord stop", device_);
        check(cudaEventSynchronize(stop_.handle), "cudaEventSynchronize stop", device_);
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start_.handle, stop_.handle), "cudaEventElapsedTime", device_);
        return ms;
    }
    std::vector<std::uint8_t> readback() override {
        std::vector<std::uint8_t> out(bytes_);
        check(cudaMemcpy(out.data(), destination_.ptr, bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy validation D2H pageable", device_);
        return out;
    }
    void finish() override {
        std::string errors;
        const auto release = [&](auto operation) {
            try { operation(); }
            catch (const std::exception& e) { if (!errors.empty()) errors += "; "; errors += e.what(); }
        };
        release([&] { if (stream_.handle) check(cudaStreamSynchronize(stream_.handle), "cudaStreamSynchronize cleanup", device_); });
        release([&] { stop_.close(); });
        release([&] { start_.close(); });
        release([&] { destination_.close(); });
        release([&] { poison_.close(); });
        release([&] { source_.close(); });
        release([&] { stream_.close(); });
        if (!errors.empty()) throw std::runtime_error(errors);
    }
};
}
std::unique_ptr<Backend> make_backend() { return std::make_unique<Cuda>(); }
}
