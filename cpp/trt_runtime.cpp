/*
 * trt_runtime.cpp — C++ TensorRT inference runtime for BEVNet.
 *
 * Loads a serialised TensorRT FP16 engine (bevnet_fp16.trt) and runs
 * inference on dummy or real camera inputs.
 *
 * Build:
 *   g++ -O3 -std=c++17 trt_runtime.cpp \
 *       -I/usr/local/cuda/include \
 *       -I/usr/local/TensorRT/include \
 *       -L/usr/local/cuda/lib64 -L/usr/local/TensorRT/lib \
 *       -lnvinfer -lnvonnxparser -lcudart \
 *       -o bevnet_trt
 *
 * Usage:
 *   ./bevnet_trt --engine outputs/export/bevnet_fp16.trt --warmup 10 --runs 100
 *
 * SpaceX relevance:
 *   All Starship/Falcon flight-critical inference runs in C++ on the flight
 *   computer. This template shows how to deploy a TRT engine in C++ with
 *   proper CUDA stream management, memory pinning, and latency reporting —
 *   the same pattern used for Starship landing vision.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <chrono>
#include <cassert>
#include <string>
#include <memory>
#include <stdexcept>

// TensorRT headers (required at build time)
#include <NvInfer.h>
#include <cuda_runtime_api.h>

using namespace nvinfer1;

// ── CUDA error checking ───────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__      \
                      << ": " << cudaGetErrorString(err) << std::endl;      \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)


// ── TensorRT logger ───────────────────────────────────────────────────────

class TRTLogger : public ILogger {
public:
    Severity min_severity;
    explicit TRTLogger(Severity sev = Severity::kWARNING) : min_severity(sev) {}

    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= min_severity) {
            const char* prefix =
                severity == Severity::kERROR   ? "[E]" :
                severity == Severity::kWARNING ? "[W]" :
                severity == Severity::kINFO    ? "[I]" : "[V]";
            std::cerr << prefix << " " << msg << "\n";
        }
    }
};


// ── Engine loading ────────────────────────────────────────────────────────

ICudaEngine* load_engine(const std::string& path, IRuntime* runtime) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) {
        throw std::runtime_error("Cannot open engine: " + path);
    }
    size_t size = f.tellg();
    f.seekg(0);
    std::vector<char> buf(size);
    f.read(buf.data(), size);
    return runtime->deserializeCudaEngine(buf.data(), size);
}


// ── Tensor shape helpers ──────────────────────────────────────────────────

size_t volume(const Dims& d) {
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= d.d[i];
    return v;
}

std::string shape_str(const Dims& d) {
    std::string s = "(";
    for (int i = 0; i < d.nbDims; ++i) {
        s += std::to_string(d.d[i]);
        if (i + 1 < d.nbDims) s += ", ";
    }
    return s + ")";
}


// ── Runtime class ─────────────────────────────────────────────────────────

class BEVNetRuntime {
public:
    BEVNetRuntime(const std::string& engine_path, int device_id = 0)
        : logger_(ILogger::Severity::kWARNING)
    {
        CUDA_CHECK(cudaSetDevice(device_id));
        CUDA_CHECK(cudaStreamCreate(&stream_));

        runtime_.reset(createInferRuntime(logger_));
        engine_.reset(load_engine(engine_path, runtime_.get()));
        if (!engine_) throw std::runtime_error("Engine deserialization failed");

        context_.reset(engine_->createExecutionContext());
        if (!context_) throw std::runtime_error("Context creation failed");

        _allocate_buffers();

        std::cout << "[BEVNet] Engine loaded: " << engine_path << "\n";
        std::cout << "[BEVNet] Bindings: " << engine_->getNbBindings() << "\n";
        for (int i = 0; i < engine_->getNbBindings(); ++i) {
            std::cout << "  [" << i << "] " << engine_->getBindingName(i)
                      << "  " << shape_str(engine_->getBindingDimensions(i))
                      << (engine_->bindingIsInput(i) ? "  [INPUT]" : "  [OUTPUT]")
                      << "\n";
        }
    }

    ~BEVNetRuntime() {
        for (auto& b : device_bufs_) CUDA_CHECK(cudaFree(b));
        for (auto& b : host_bufs_)   CUDA_CHECK(cudaFreeHost(b));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }

    // Run inference — fills device_bufs_[input_idx] with data, returns latency ms
    double infer(int n_runs = 1) {
        // Fill input with zeros (replace with real camera features in production)
        for (int i = 0; i < engine_->getNbBindings(); ++i) {
            if (engine_->bindingIsInput(i)) {
                size_t bytes = vol_[i] * sizeof(float);
                CUDA_CHECK(cudaMemsetAsync(device_bufs_[i], 0, bytes, stream_));
            }
        }

        // Warmup
        context_->enqueueV2(device_bufs_.data(), stream_, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // Timed runs
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < n_runs; ++r) {
            context_->enqueueV2(device_bufs_.data(), stream_, nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto t1 = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count()
                    / n_runs;
        return ms;
    }

    void print_output_stats() {
        for (int i = 0; i < engine_->getNbBindings(); ++i) {
            if (engine_->bindingIsInput(i)) continue;
            float* h = static_cast<float*>(host_bufs_[i]);
            CUDA_CHECK(cudaMemcpyAsync(h, device_bufs_[i],
                       vol_[i] * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            float mn = *std::min_element(h, h + vol_[i]);
            float mx = *std::max_element(h, h + vol_[i]);
            float mean = std::accumulate(h, h + vol_[i], 0.0f) / vol_[i];
            std::cout << "  Output '" << engine_->getBindingName(i)
                      << "'  shape=" << shape_str(engine_->getBindingDimensions(i))
                      << "  min=" << mn << "  max=" << mx
                      << "  mean=" << mean << "\n";
        }
    }

private:
    TRTLogger  logger_;
    cudaStream_t stream_;

    std::unique_ptr<IRuntime,        std::function<void(IRuntime*)>>
        runtime_{nullptr, [](IRuntime* r){ if (r) r->destroy(); }};
    std::unique_ptr<ICudaEngine,     std::function<void(ICudaEngine*)>>
        engine_{nullptr,  [](ICudaEngine* e){ if (e) e->destroy(); }};
    std::unique_ptr<IExecutionContext, std::function<void(IExecutionContext*)>>
        context_{nullptr, [](IExecutionContext* c){ if (c) c->destroy(); }};

    std::vector<void*>   device_bufs_;
    std::vector<void*>   host_bufs_;
    std::vector<size_t>  vol_;

    void _allocate_buffers() {
        int n = engine_->getNbBindings();
        device_bufs_.resize(n);
        host_bufs_.resize(n);
        vol_.resize(n);

        for (int i = 0; i < n; ++i) {
            Dims dims = engine_->getBindingDimensions(i);
            vol_[i]   = volume(dims);
            size_t bytes = vol_[i] * sizeof(float);

            CUDA_CHECK(cudaMalloc(&device_bufs_[i], bytes));
            CUDA_CHECK(cudaMallocHost(&host_bufs_[i], bytes));
        }
    }
};


// ── CLI entrypoint ────────────────────────────────────────────────────────

void print_help(const char* prog) {
    std::cout << "Usage: " << prog
              << " --engine <path.trt> [--warmup N] [--runs N] [--stats]\n"
              << "  --engine  : path to serialised TRT engine (.trt)\n"
              << "  --warmup  : warmup iterations before timing (default: 10)\n"
              << "  --runs    : timed iterations (default: 100)\n"
              << "  --stats   : print output tensor statistics\n";
}

int main(int argc, char* argv[]) {
    std::string engine_path;
    int warmup = 10, runs = 100;
    bool show_stats = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "--engine" && i+1 < argc) engine_path = argv[++i];
        else if (arg == "--warmup" && i+1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--runs"   && i+1 < argc) runs   = std::stoi(argv[++i]);
        else if (arg == "--stats")                show_stats = true;
        else if (arg == "--help")  { print_help(argv[0]); return 0; }
    }

    if (engine_path.empty()) {
        std::cerr << "Error: --engine required\n";
        print_help(argv[0]);
        return 1;
    }

    try {
        BEVNetRuntime rt(engine_path);

        // Warmup
        std::cout << "\nWarmup (" << warmup << " runs)...\n";
        rt.infer(warmup);

        // Benchmark
        std::cout << "Benchmarking (" << runs << " runs)...\n";
        double ms = rt.infer(runs);

        std::cout << "\n====================================================\n";
        std::cout << "  BEVNet TensorRT Inference Benchmark\n";
        std::cout << "====================================================\n";
        std::cout << "  Engine:      " << engine_path << "\n";
        std::cout << "  Mean latency: " << ms << " ms\n";
        std::cout << "  Throughput:   " << 1000.0 / ms << " FPS\n";
        std::cout << "  Tesla HW4 target: 10 ms (100 FPS)\n";
        std::cout << "  Gap to target: " << ms / 10.0 << "x\n";
        std::cout << "====================================================\n";

        if (show_stats) {
            std::cout << "\nOutput tensor statistics:\n";
            rt.print_output_stats();
        }

    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
