#include <cuda_runtime.h>

#include "gaussian_overlap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

static_assert(std::is_trivially_copyable<GaussianPair>::value,
              "GaussianPair must be safe to copy between CPU and GPU memory.");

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

    // The final block may have extra threads; they must not access past count.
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
        pair.left = {exponent(random), coordinate(random), coordinate(random), coordinate(random)};
        pair.right = {exponent(random), coordinate(random), coordinate(random), coordinate(random)};
    }
    return pairs;
}

bool runBatch(std::size_t count, std::mt19937_64& random)
{
    if (count == 0)
    {
        std::cout << "Batch 0: PASS (empty batch; no GPU launch needed)\n";
        return true;
    }

    const std::vector<GaussianPair> pairs = makePairs(count, random);
    std::vector<double> cpuResults(count);
    std::vector<double> gpuResults(count);

    for (std::size_t index = 0; index < count; ++index)
    {
        cpuResults[index] =
            gaussianOverlapFormula(pairs[index].left, pairs[index].right);
    }

    GaussianPair* devicePairs = nullptr;
    double* deviceResults = nullptr;
    const std::size_t pairBytes = count * sizeof(GaussianPair);
    const std::size_t resultBytes = count * sizeof(double);

    checkCuda(cudaMalloc(reinterpret_cast<void**>(&devicePairs), pairBytes),
              "Allocating GPU input pairs");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResults), resultBytes),
              "Allocating GPU results");
    checkCuda(cudaMemcpy(devicePairs, pairs.data(), pairBytes, cudaMemcpyHostToDevice),
              "Copying pairs to the GPU");

    constexpr int threadsPerBlock = 256;
    const int blocks = static_cast<int>(
        (count + threadsPerBlock - 1) / threadsPerBlock);
    gaussianOverlapKernel<<<blocks, threadsPerBlock>>>(
        devicePairs, deviceResults, count);
    checkCuda(cudaGetLastError(), "Launching gaussianOverlapKernel");
    checkCuda(cudaDeviceSynchronize(), "Waiting for gaussianOverlapKernel");

    checkCuda(cudaMemcpy(gpuResults.data(), deviceResults, resultBytes,
                         cudaMemcpyDeviceToHost),
              "Copying results back to the CPU");
    checkCuda(cudaFree(devicePairs), "Freeing GPU input pairs");
    checkCuda(cudaFree(deviceResults), "Freeing GPU results");

    constexpr double absoluteTolerance = 1e-12;
    constexpr double relativeTolerance = 1e-12;
    double maximumAbsoluteError = 0.0;
    double maximumRelativeError = 0.0;
    bool passed = true;

    for (std::size_t index = 0; index < count; ++index)
    {
        const double difference = std::abs(gpuResults[index] - cpuResults[index]);
        const double relativeError =
            cpuResults[index] == 0.0
                ? (difference == 0.0 ? 0.0 : INFINITY)
                : difference / std::abs(cpuResults[index]);

        maximumAbsoluteError = std::max(maximumAbsoluteError, difference);
        maximumRelativeError = std::max(maximumRelativeError, relativeError);

        const double allowedError =
            absoluteTolerance + relativeTolerance * std::abs(cpuResults[index]);
        if (difference > allowedError)
        {
            std::cerr << "Mismatch at pair " << index << ": CPU="
                      << cpuResults[index] << ", GPU=" << gpuResults[index]
                      << ", absolute error=" << difference << '\n';
            passed = false;
        }
    }

    std::cout << "Batch " << count << ": " << (passed ? "PASS" : "FAIL")
              << ", blocks=" << blocks
              << ", threads/block=" << threadsPerBlock
              << ", max absolute error=" << maximumAbsoluteError
              << ", max relative error=" << maximumRelativeError << '\n';

    const std::size_t valuesToShow = std::min<std::size_t>(count, 3);
    for (std::size_t index = 0; index < valuesToShow; ++index)
    {
        std::cout << "  pair[" << index << "]: CPU=" << cpuResults[index]
                  << ", GPU=" << gpuResults[index] << '\n';
    }

    return passed;
}

int main()
{
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "Checking CUDA devices");
    if (deviceCount == 0)
    {
        std::cerr << "No CUDA-capable GPU was found.\n";
        return EXIT_FAILURE;
    }

    cudaDeviceProp deviceProperties{};
    checkCuda(cudaGetDeviceProperties(&deviceProperties, 0), "Getting GPU information");

    std::cout << std::setprecision(16)
              << "GPU overlap check on " << deviceProperties.name << '\n'
              << "Precision: double; comparison: abs error <= "
              << "1e-12 + 1e-12 * abs(CPU result)\n";

    std::mt19937_64 random(20261214);
    constexpr std::size_t batchSizes[] = {0, 1, 257, 1003};
    bool allPassed = true;
    for (std::size_t count : batchSizes)
    {
        allPassed = runBatch(count, random) && allPassed;
    }

    if (!allPassed)
    {
        return EXIT_FAILURE;
    }

    std::cout << "All CPU/GPU overlap comparisons passed.\n";
    return EXIT_SUCCESS;
}
