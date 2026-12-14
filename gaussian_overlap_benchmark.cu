#include <cuda_runtime.h>

#include "gaussian_overlap.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{
constexpr int threadsPerBlock = 256;
constexpr int warmupRuns = 5;
constexpr int repetitions = 101;
constexpr std::size_t cpuPairsPerSampleTarget = 8192;
constexpr double absoluteTolerance = 1e-12;
constexpr double relativeTolerance = 1e-12;
constexpr unsigned long long randomSeed = 20261214ULL;
volatile double benchmarkSink = 0.0;

struct ErrorStats
{
    double maximumAbsolute = 0.0;
    double maximumRelative = 0.0;
};

struct Timings
{
    double cpuMedian = 0.0;
    double cpuMinimum = 0.0;
    double kernelMedian = 0.0;
    double kernelMinimum = 0.0;
    double endToEndMedian = 0.0;
    double endToEndMinimum = 0.0;
    std::size_t cpuPassesPerSample = 1;
    ErrorStats kernelError;
    ErrorStats endToEndError;
};

void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        std::cerr << operation << " failed: " << cudaGetErrorString(result) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

__global__ void gaussianOverlapKernel(
    const GaussianPair* pairs, double* results, std::size_t count)
{
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count)
    {
        results[index] =
            gaussianOverlapFormula(pairs[index].left, pairs[index].right);
    }
}

std::vector<GaussianPair> makePairs(std::size_t count, std::mt19937_64& random)
{
    std::uniform_real_distribution<double> exponent(0.1, 2.0);
    std::uniform_real_distribution<double> coordinate(-4.0, 4.0);

    std::vector<GaussianPair> pairs(count);
    for (GaussianPair& pair : pairs)
    {
        pair.left = {
            exponent(random), coordinate(random), coordinate(random), coordinate(random)};
        pair.right = {
            exponent(random), coordinate(random), coordinate(random), coordinate(random)};
    }
    return pairs;
}

std::vector<double> calculateCpuResults(const std::vector<GaussianPair>& pairs)
{
    std::vector<double> results(pairs.size());
    for (std::size_t index = 0; index < pairs.size(); ++index)
    {
        results[index] =
            gaussianOverlapFormula(pairs[index].left, pairs[index].right);
    }
    return results;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
double timeCpuBatch(
    const std::vector<GaussianPair>& pairs,
    std::vector<double>& results,
    std::size_t passes)
{
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t pass = 0; pass < passes; ++pass)
    {
        for (std::size_t index = 0; index < pairs.size(); ++index)
        {
            results[pass * pairs.size() + index] =
                gaussianOverlapFormula(pairs[index].left, pairs[index].right);
        }
    }
    const auto stop = std::chrono::steady_clock::now();

    for (double result : results)
    {
        benchmarkSink = benchmarkSink + result;
    }
    return std::chrono::duration<double, std::milli>(stop - start).count() /
           static_cast<double>(passes);
}

void launchKernel(
    const GaussianPair* devicePairs,
    double* deviceResults,
    std::size_t count,
    int blocks)
{
    gaussianOverlapKernel<<<blocks, threadsPerBlock>>>(
        devicePairs, deviceResults, count);
    checkCuda(cudaGetLastError(), "Launching gaussianOverlapKernel");
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0)
    {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}

double minimum(const std::vector<double>& values)
{
    return *std::min_element(values.begin(), values.end());
}

ErrorStats compareResults(
    const std::vector<double>& reference, const std::vector<double>& actual)
{
    ErrorStats errors;
    for (std::size_t index = 0; index < reference.size(); ++index)
    {
        const double difference = std::abs(actual[index] - reference[index]);
        const double relative =
            reference[index] == 0.0
                ? (difference == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                : difference / std::abs(reference[index]);
        errors.maximumAbsolute = std::max(errors.maximumAbsolute, difference);
        errors.maximumRelative = std::max(errors.maximumRelative, relative);

        const double allowed =
            absoluteTolerance + relativeTolerance * std::abs(reference[index]);
        if (difference > allowed)
        {
            std::cerr << "CPU/GPU mismatch at index " << index
                      << ": CPU=" << reference[index]
                      << ", GPU=" << actual[index]
                      << ", absolute error=" << difference << '\n';
            std::exit(EXIT_FAILURE);
        }
    }
    return errors;
}

Timings benchmarkBatch(
    std::size_t count,
    std::mt19937_64& random,
    cudaEvent_t startEvent,
    cudaEvent_t stopEvent)
{
    const std::vector<GaussianPair> pairs = makePairs(count, random);
    const std::vector<double> cpuReference = calculateCpuResults(pairs);
    std::vector<double> gpuResults(count);
    std::vector<double> cpuResults(count);

    GaussianPair* devicePairs = nullptr;
    double* deviceResults = nullptr;
    const std::size_t pairBytes = count * sizeof(GaussianPair);
    const std::size_t resultBytes = count * sizeof(double);
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&devicePairs), pairBytes),
              "Allocating benchmark input pairs");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResults), resultBytes),
              "Allocating benchmark results");
    checkCuda(cudaMemcpy(devicePairs, pairs.data(), pairBytes, cudaMemcpyHostToDevice),
              "Copying benchmark inputs to the GPU");

    const int blocks =
        static_cast<int>((count + threadsPerBlock - 1) / threadsPerBlock);
    const std::size_t cpuPasses = std::max<std::size_t>(
        1, (cpuPairsPerSampleTarget + count - 1) / count);
    cpuResults.resize(count * cpuPasses);
    for (int run = 0; run < warmupRuns; ++run)
    {
        timeCpuBatch(pairs, cpuResults, cpuPasses);
        launchKernel(devicePairs, deviceResults, count, blocks);
        checkCuda(cudaDeviceSynchronize(), "Warming up the GPU kernel");
    }

    std::vector<double> cpuTimes;
    std::vector<double> kernelTimes;
    std::vector<double> endToEndTimes;
    cpuTimes.reserve(repetitions);
    kernelTimes.reserve(repetitions);
    endToEndTimes.reserve(repetitions);

    for (int run = 0; run < repetitions; ++run)
    {
        cpuTimes.push_back(timeCpuBatch(pairs, cpuResults, cpuPasses));
    }

    for (int run = 0; run < repetitions; ++run)
    {
        checkCuda(cudaEventRecord(startEvent), "Recording kernel start event");
        launchKernel(devicePairs, deviceResults, count, blocks);
        checkCuda(cudaEventRecord(stopEvent), "Recording kernel stop event");
        checkCuda(cudaEventSynchronize(stopEvent), "Waiting for kernel timing event");
        float elapsedMilliseconds = 0.0f;
        checkCuda(cudaEventElapsedTime(&elapsedMilliseconds, startEvent, stopEvent),
                  "Reading kernel elapsed time");
        kernelTimes.push_back(elapsedMilliseconds);
    }

    checkCuda(cudaMemcpy(gpuResults.data(), deviceResults, resultBytes,
                         cudaMemcpyDeviceToHost),
              "Copying kernel-only results to the CPU");
    const ErrorStats kernelError = compareResults(cpuReference, gpuResults);

    for (int run = 0; run < warmupRuns; ++run)
    {
        checkCuda(cudaMemcpy(devicePairs, pairs.data(), pairBytes, cudaMemcpyHostToDevice),
                  "Warming up host-to-device copy");
        launchKernel(devicePairs, deviceResults, count, blocks);
        checkCuda(cudaDeviceSynchronize(), "Warming up end-to-end GPU run");
        checkCuda(cudaMemcpy(gpuResults.data(), deviceResults, resultBytes,
                             cudaMemcpyDeviceToHost),
                  "Warming up device-to-host copy");
    }

    for (int run = 0; run < repetitions; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        checkCuda(cudaMemcpy(devicePairs, pairs.data(), pairBytes, cudaMemcpyHostToDevice),
                  "Copying benchmark inputs to the GPU");
        launchKernel(devicePairs, deviceResults, count, blocks);
        checkCuda(cudaDeviceSynchronize(), "Synchronizing end-to-end GPU run");
        checkCuda(cudaMemcpy(gpuResults.data(), deviceResults, resultBytes,
                             cudaMemcpyDeviceToHost),
                  "Copying benchmark results to the CPU");
        const auto stop = std::chrono::steady_clock::now();
        endToEndTimes.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
    }
    const ErrorStats endToEndError = compareResults(cpuReference, gpuResults);

    checkCuda(cudaFree(devicePairs), "Freeing benchmark input pairs");
    checkCuda(cudaFree(deviceResults), "Freeing benchmark results");

    Timings timings;
    timings.cpuMedian = median(cpuTimes);
    timings.cpuMinimum = minimum(cpuTimes);
    timings.kernelMedian = median(kernelTimes);
    timings.kernelMinimum = minimum(kernelTimes);
    timings.endToEndMedian = median(endToEndTimes);
    timings.endToEndMinimum = minimum(endToEndTimes);
    timings.cpuPassesPerSample = cpuPasses;
    timings.kernelError = kernelError;
    timings.endToEndError = endToEndError;
    return timings;
}

std::string hostCompiler()
{
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER) +
           " (full " + std::to_string(_MSC_FULL_VER) + ")";
#else
    return "unknown host compiler";
#endif
}

std::string csvQuote(const std::string& value)
{
    std::string quoted = "\"";
    for (char character : value)
    {
        if (character == '"')
        {
            quoted += "\"\"";
        }
        else
        {
            quoted += character;
        }
    }
    quoted += '"';
    return quoted;
}

void writeCsvRow(
    std::ofstream& output,
    const std::string& gpuName,
    const std::string& cpuModel,
    int computeMajor,
    int computeMinor,
    std::size_t logicalProcessors,
    std::size_t count,
    const Timings& timings)
{
    const double kernelSpeedup = timings.cpuMedian / timings.kernelMedian;
    const double endToEndSpeedup = timings.cpuMedian / timings.endToEndMedian;

    output << csvQuote(gpuName) << ','
           << csvQuote(cpuModel) << ','
           << computeMajor << '.' << computeMinor << ','
           << CUDART_VERSION / 1000 << '.'
           << (CUDART_VERSION % 1000) / 10 << ','
           << csvQuote(hostCompiler()) << ','
           << csvQuote("nvcc -std=c++17 -arch=sm_75 -Xcompiler=/O2") << ','
           << "double,"
           << csvQuote("CPU: formula and result writes; kernel: CUDA event around "
                       "kernel with input preloaded; end-to-end: host wall time "
                       "for H2D, kernel, synchronization, and D2H; allocations "
                       "and input generation excluded")
           << ',' << randomSeed << ','
           << csvQuote("uniform[0.1,2.0]") << ','
           << csvQuote("uniform[-4.0,4.0]") << ','
           << logicalProcessors << ',' << count << ','
           << warmupRuns << ',' << repetitions << ','
           << timings.cpuPassesPerSample << ','
           << timings.cpuMedian << ',' << timings.cpuMinimum << ','
           << timings.kernelMedian << ',' << timings.kernelMinimum << ','
           << timings.endToEndMedian << ',' << timings.endToEndMinimum << ','
           << timings.kernelError.maximumAbsolute << ','
           << timings.kernelError.maximumRelative << ','
           << timings.endToEndError.maximumAbsolute << ','
           << timings.endToEndError.maximumRelative << ','
           << kernelSpeedup << ',' << endToEndSpeedup << '\n';
    output.flush();
    if (!output)
    {
        std::cerr << "Failed while writing benchmark CSV output.\n";
        std::exit(EXIT_FAILURE);
    }
}
} // namespace

int main(int argc, char* argv[])
{
    const std::string cpuModel = argc > 1 ? argv[1] : "not supplied";
    const std::string csvPath = argc > 2 ? argv[2] : "benchmark_results.csv";

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "Checking CUDA devices");
    if (deviceCount == 0)
    {
        std::cerr << "No CUDA-capable GPU was found.\n";
        return EXIT_FAILURE;
    }

    cudaDeviceProp deviceProperties{};
    checkCuda(cudaGetDeviceProperties(&deviceProperties, 0), "Getting GPU information");
    const std::size_t logicalProcessors = std::thread::hardware_concurrency();

    std::ofstream output(csvPath, std::ios::out | std::ios::trunc);
    if (!output)
    {
        std::cerr << "Could not open CSV output file: " << csvPath << '\n';
        return EXIT_FAILURE;
    }
    output << "gpu_name,cpu_model,compute_capability,cuda_runtime,host_compiler,"
              "compiler_options,precision,timing_boundaries,random_seed,"
              "exponent_distribution,center_coordinate_distribution,"
              "cpu_logical_processors,batch_size,"
              "warmup_runs,repetitions,cpu_passes_per_sample,"
              "cpu_median_ms,cpu_min_ms,"
              "gpu_kernel_median_ms,gpu_kernel_min_ms,"
              "gpu_with_transfers_median_ms,gpu_with_transfers_min_ms,"
              "kernel_max_abs_error,kernel_max_rel_error,"
              "end_to_end_max_abs_error,end_to_end_max_rel_error,"
              "cpu_over_kernel_speedup,cpu_over_end_to_end_speedup\n";

    cudaEvent_t startEvent{};
    cudaEvent_t stopEvent{};
    checkCuda(cudaEventCreate(&startEvent), "Creating kernel start event");
    checkCuda(cudaEventCreate(&stopEvent), "Creating kernel stop event");

    std::cout << std::setprecision(9)
              << "GPU: " << deviceProperties.name << " (compute capability "
              << deviceProperties.major << '.' << deviceProperties.minor << ")\n"
              << "CPU: " << cpuModel << " (" << logicalProcessors
              << " logical processors)\n"
              << "CUDA runtime: " << CUDART_VERSION / 1000 << '.'
              << (CUDART_VERSION % 1000) / 10 << "; precision: double\n"
              << "Compiler options: nvcc -std=c++17 -arch=sm_75 -Xcompiler=/O2\n"
              << "Warm-ups: " << warmupRuns << "; measured repetitions: "
              << repetitions << "; CSV: " << csvPath << '\n'
              << "End-to-end timing includes H2D copy, kernel launch, device "
                 "synchronization, and D2H copy; allocations are excluded.\n";
    std::cout << "CPU small-batch samples are averaged over enough passes to "
              << "time at least " << cpuPairsPerSampleTarget
              << " pair calculations.\n";

    std::mt19937_64 random(randomSeed);
    constexpr std::size_t batchSizes[] = {
        1, 16, 64, 256, 1003, 1536, 2048, 3072, 4096,
        6144, 8192, 10240, 12288, 16384, 65536, 262144
    };

    for (std::size_t count : batchSizes)
    {
        const Timings timings =
            benchmarkBatch(count, random, startEvent, stopEvent);
        writeCsvRow(output, deviceProperties.name, cpuModel,
                    deviceProperties.major, deviceProperties.minor,
                    logicalProcessors, count, timings);

        std::cout << "N=" << count
                  << " CPU median=" << timings.cpuMedian << " ms"
                  << " (" << timings.cpuPassesPerSample
                  << " passes/sample)"
                  << ", GPU kernel median=" << timings.kernelMedian << " ms"
                  << ", GPU incl. transfers median=" << timings.endToEndMedian << " ms"
                  << ", CPU/GPU end-to-end=" << timings.cpuMedian / timings.endToEndMedian
                  << "x"
                  << ", max abs error=" << timings.endToEndError.maximumAbsolute
                  << '\n';
    }

    checkCuda(cudaEventDestroy(startEvent), "Destroying kernel start event");
    checkCuda(cudaEventDestroy(stopEvent), "Destroying kernel stop event");
    std::cout << "Benchmark complete. CSV saved to: " << csvPath << '\n';
    return 0;
}
