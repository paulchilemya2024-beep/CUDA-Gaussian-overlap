# CUDA Gaussian Overlap

A small C++17/CUDA project for evaluating overlaps between normalized,
spherical s-type Gaussian functions, checking the result against a CPU
reference, and measuring the effect of GPU launch and transfer costs.

## What is computed

Each function is

```text
phi_alpha(r; A) = (2 alpha / pi)^(3/4) * exp(-alpha * |r - A|^2)
```

Its input is a positive exponent `alpha` and a center `A = (x, y, z)`.
This project uses Bohr for center coordinates and inverse Bohr squared for
exponents. The output is one dimensionless overlap value for a pair of
functions:

```text
S = [2 sqrt(alpha beta) / (alpha + beta)]^(3/2)
    * exp[-alpha beta |A - B|^2 / (alpha + beta)]
```

Identical normalized functions have overlap 1. Moving their centers apart
reduces the exponential factor and therefore the overlap.

The shared formula is in `gaussian_overlap.hpp`. The CPU wrapper rejects
non-positive or non-finite exponents and non-finite centers. The CUDA kernel
expects valid inputs, assigns one thread to each pair, and bounds-checks the
thread index.

## Build and run

Run these commands from the workspace root. The CPU reference uses the
available MSYS2 `g++`:

```powershell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic cuda-gaussian-overlap\gaussian_overlap_cpu.cpp -o cuda-gaussian-overlap\gaussian_overlap_cpu.exe
.\cuda-gaussian-overlap\gaussian_overlap_cpu.exe
```

For CUDA builds, use an x64 Visual Studio Native Tools Command Prompt so
`cl.exe` is available. The commands below use the CUDA 13.5 and Visual Studio
Build Tools paths used for the recorded run:

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe" -std=c++17 -arch=sm_75 cuda-gaussian-overlap\gaussian_overlap_cuda.cu -o cuda-gaussian-overlap\gaussian_overlap_cuda.exe
cuda-gaussian-overlap\gaussian_overlap_cuda.exe
```

To run the benchmark and write a fresh CSV:

```cmd
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe" -std=c++17 -arch=sm_75 -Xcompiler=/O2 cuda-gaussian-overlap\gaussian_overlap_benchmark.cu -o cuda-gaussian-overlap\gaussian_overlap_benchmark.exe
cuda-gaussian-overlap\gaussian_overlap_benchmark.exe "AMD Ryzen 5 3550H with Radeon Vega Mobile Gfx" cuda-gaussian-overlap\benchmark_results.csv
```

The benchmark runs 5 warm-ups and 101 measured repetitions for each batch
size. The first argument records the CPU model in the CSV; change it if running
on different hardware. To regenerate the chart from the CSV:

```powershell
python cuda-gaussian-overlap\plot_benchmark.py
```

The Python checks and chart generator use only the standard library:

```powershell
python cuda-gaussian-overlap\check_overlap_quadrature.py
```

## Tests and numerical checks

`gaussian_overlap_cpu.cpp` checks:

- identical functions have overlap 1;
- swapping the inputs preserves the result;
- increasing center separation reduces overlap;
- zero, negative, NaN, and infinite exponents are rejected;
- an empty batch returns an empty result;
- three representative C++ results match independent Python quadrature values.

`check_overlap_quadrature.py` uses composite Simpson integration of the
separable three-dimensional Gaussian product for identical functions, unequal
exponents, and separated centers. It agrees with the analytic expression to
about `2.22e-16` absolute error for the identical case and within `2.22e-16`
for all three cases.

`gaussian_overlap_cuda.cu` compares CPU and GPU results for batch sizes 0, 1,
257, and 1,003 using fixed-seed inputs. It uses double precision and accepts
an error no greater than
`1e-12 + 1e-12 * abs(CPU result)`. The absolute term handles values near zero;
the relative term scales the allowance for larger overlaps. For 1,003 pairs,
the observed maximum absolute error was `1.11e-16`.

## Benchmark method and results

The recorded run used:

- GPU: NVIDIA GeForce GTX 1650, compute capability 7.5;
- CPU: AMD Ryzen 5 3550H with Radeon Vega Mobile Gfx, 8 logical
  processors;
- CUDA Toolkit/runtime: 13.5;
- host compiler: MSVC 1950 (full version 195035728);
- options: `nvcc -std=c++17 -arch=sm_75 -Xcompiler=/O2`;
- precision: double;
- fixed random seed: `20261214`, exponents uniform in `[0.1, 2.0]`, center
  coordinates uniform in `[-4.0, 4.0]`.

The CPU median measures the overlap formula and result writes, excluding
allocation and input generation. For small batches, it averages enough
repeated calculations to time at least 8,192 pair evaluations; the actual
number of passes is recorded in the CSV.

The kernel-only median uses CUDA events around the kernel with input data
already on the GPU. The transfer-inclusive measurement uses a host wall clock
around host-to-device copy, kernel launch, device synchronization, and
device-to-host copy. Both GPU measurements exclude device allocations and
input generation. The CSV contains the timing boundaries, warm-up/repetition
counts, medians, minima, and numerical errors.

Selected medians from this run:

| Batch | CPU (ms) | GPU kernel only (ms) | GPU including transfers (ms) | CPU / GPU end-to-end |
|---:|---:|---:|---:|---:|
| 1,003 | 0.0463 | 0.0279 | 0.1321 | 0.35x |
| 4,096 | 0.2033 | 0.0287 | 0.2090 | 0.97x |
| 6,144 | 0.3201 | 0.0491 | 0.3111 | 1.03x |
| 8,192 | 0.4177 | 0.0508 | 0.3189 | 1.31x |
| 262,144 | 17.4363 | 1.0879 | 7.3102 | 2.39x |

Ratios above 1 mean the GPU path was faster. In this run the first sampled
median win including transfers was at 6,144 pairs, but the advantage was only
about 3%; the crossover should be treated as approximate. At 1,003 pairs the
GPU kernel itself was faster, but launch and transfer costs made the complete
GPU path slower. At 8,192 pairs and larger, the end-to-end advantage was
clearer in this run. These are measurements from one laptop and one run, not a
universal threshold.

![Median CPU and GPU runtime by batch size](benchmark_chart.svg)

The full measurements and hardware/compiler metadata are in
`benchmark_results.csv`.

## Current scope

This is a baseline for normalized, spherical s-type Gaussian pairs only. It
does not yet implement higher angular momentum functions, contracted basis
functions, screening, overlap matrices, or an optimized CPU/vectorized
baseline. The benchmark uses a simple one-thread-per-pair kernel and pageable
host vectors. Its purpose is to show correctness and the effect of transfers
and launch overhead before trying further optimizations.
