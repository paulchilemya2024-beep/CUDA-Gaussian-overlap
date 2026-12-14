#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gaussian_overlap.hpp"

void validateGaussian(const Gaussian& gaussian)
{
    if (!std::isfinite(gaussian.exponent) || gaussian.exponent <= 0.0)
    {
        throw std::invalid_argument("Gaussian exponent must be finite and greater than zero.");
    }

    if (!std::isfinite(gaussian.x) ||
        !std::isfinite(gaussian.y) ||
        !std::isfinite(gaussian.z))
    {
        throw std::invalid_argument("Gaussian center coordinates must be finite.");
    }
}

// Validate inputs before calling the shared host/device formula.
double gaussianOverlap(const Gaussian& left, const Gaussian& right)
{
    validateGaussian(left);
    validateGaussian(right);
    return gaussianOverlapFormula(left, right);
}

std::vector<double> gaussianOverlaps(const std::vector<GaussianPair>& pairs)
{
    std::vector<double> results;
    results.reserve(pairs.size());
    for (const GaussianPair& pair : pairs)
    {
        results.push_back(gaussianOverlap(pair.left, pair.right));
    }
    return results;
}

void expect(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void expectNear(double actual, double expected, double tolerance, const char* message)
{
    expect(std::abs(actual - expected) <= tolerance, message);
}

void testIdenticalFunctions()
{
    const Gaussian function{0.8, 0.0, 0.0, 0.0};
    expectNear(gaussianOverlap(function, function), 1.0, 1e-12,
               "identical normalized functions should have unit overlap");
}

void testSwappedInputs()
{
    const Gaussian left{0.7, -0.2, 0.3, 0.1};
    const Gaussian right{1.4, 0.4, -0.1, 0.8};
    expectNear(gaussianOverlap(left, right), gaussianOverlap(right, left), 1e-14,
               "swapping the two functions should not change the overlap");
}

void testPythonQuadratureReferences()
{
    const std::vector<GaussianPair> pairs{
        {{0.8, 0.0, 0.0, 0.0}, {0.8, 0.0, 0.0, 0.0}},
        {{0.7, -0.2, 0.3, 0.1}, {1.4, 0.4, -0.1, 0.8}},
        {{1.2, 0.0, 0.0, 0.0}, {0.45, 1.1, 0.2, -0.4}}
    };
    // Independent Simpson quadrature results from check_overlap_quadrature.py.
    const std::array<double, 3> numericalReferences{
        1.0,
        0.571397245350005,
        0.529916246152260
    };
    const std::vector<double> results = gaussianOverlaps(pairs);

    for (std::size_t index = 0; index < results.size(); ++index)
    {
        expectNear(results[index], numericalReferences[index], 1e-10,
                   "C++ result should agree with the independent Python quadrature");
    }
}

void testIncreasingSeparation()
{
    const Gaussian origin{0.8, 0.0, 0.0, 0.0};
    const Gaussian closer{0.8, 1.0, 0.0, 0.0};
    const Gaussian farther{0.8, 2.0, 0.0, 0.0};
    const double closerOverlap = gaussianOverlap(origin, closer);
    const double fartherOverlap = gaussianOverlap(origin, farther);

    expect(closerOverlap > fartherOverlap,
           "overlap should decrease as the centers move farther apart");
}

void testInvalidExponents()
{
    const Gaussian valid{0.8, 0.0, 0.0, 0.0};
    const std::array<double, 4> invalidExponents{
        0.0,
        -1.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()
    };

    for (double exponent : invalidExponents)
    {
        bool rejected = false;
        try
        {
            gaussianOverlap(Gaussian{exponent, 0.0, 0.0, 0.0}, valid);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        expect(rejected, "zero, negative, or non-finite exponents must be rejected");
    }
}

void testEmptyBatch()
{
    const std::vector<double> results = gaussianOverlaps({});
    expect(results.empty(), "an empty input batch should produce an empty result");
}

bool runTest(const char* name, void (*test)())
{
    try
    {
        test();
        std::cout << "PASS: " << name << '\n';
        return true;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << name << " - " << error.what() << '\n';
        return false;
    }
}

int main()
{
    std::cout << std::setprecision(15)
              << "CPU reference tests for normalized spherical s-Gaussian overlaps\n";

    bool allPassed = true;
    allPassed = runTest("identical functions", testIdenticalFunctions) && allPassed;
    allPassed = runTest("swapped inputs", testSwappedInputs) && allPassed;
    allPassed = runTest("Python quadrature reference values", testPythonQuadratureReferences) && allPassed;
    allPassed = runTest("increasing separation", testIncreasingSeparation) && allPassed;
    allPassed = runTest("invalid exponents", testInvalidExponents) && allPassed;
    allPassed = runTest("empty batch", testEmptyBatch) && allPassed;

    if (!allPassed)
    {
        return 1;
    }

    std::cout << "All CPU reference tests passed.\n";
    return 0;
}
