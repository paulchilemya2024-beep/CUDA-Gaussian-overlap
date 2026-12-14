#pragma once

#include <math.h>

// Coordinates use Bohr, so the exponent is in inverse Bohr squared.
struct Gaussian
{
    double exponent;
    double x;
    double y;
    double z;
};

struct GaussianPair
{
    Gaussian left;
    Gaussian right;
};

#if defined(__CUDACC__)
#define GAUSSIAN_HOST_DEVICE __host__ __device__
#else
#define GAUSSIAN_HOST_DEVICE
#endif

// Evaluate the closed-form overlap. Callers must validate positive exponents.
GAUSSIAN_HOST_DEVICE inline double gaussianOverlapFormula(
    const Gaussian& left, const Gaussian& right)
{
    const double scale =
        left.exponent > right.exponent ? left.exponent : right.exponent;
    const double scaledAlpha = left.exponent / scale;
    const double scaledBeta = right.exponent / scale;
    const double scaledSum = scaledAlpha + scaledBeta;

    const double prefactorBase =
        2.0 * ::sqrt(scaledAlpha * scaledBeta) / scaledSum;
    const double reducedExponent =
        scale * (scaledAlpha * scaledBeta / scaledSum);

    const double dx = left.x - right.x;
    const double dy = left.y - right.y;
    const double dz = left.z - right.z;
    const double distanceSquared = dx * dx + dy * dy + dz * dz;

    return ::pow(prefactorBase, 1.5) *
           ::exp(-reducedExponent * distanceSquared);
}

#undef GAUSSIAN_HOST_DEVICE
