<h1 align="center">SGEMM CUDA Kernels: Single Precision General Matrix Multiplication in CUDA</h1>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/baseline-cuBLAS-76B900?logo=nvidia&logoColor=white" alt="cuBLAS">
  <img src="https://img.shields.io/badge/precision-fp32-404040" alt="fp32">
  <img src="https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(Ampere%2C%20CC%208.6)-404040" alt="GPU">
</p>

Matrix multiplication is the core of every neural network, and the textbook GPU version spends almost all of its time
waiting on memory. This repo builds SGEMM (single-precision general matrix multiply) from scratch in CUDA on an
RTX 3060 Ti, one optimization at a time, with every kernel, the benchmarks and what each step showed.

<p align="center">
  <a href="#performance">Performance</a> ·
  <a href="#matrix-multiplication-on-a-gpu">SGEMM</a> ·
  <a href="#how-the-best-kernel-works">How it works</a> ·
  <a href="#the-optimization-ladder">Ladder</a> ·
  <a href="#what-the-numbers-showed">Lessons</a> ·
  <a href="#how-its-verified">Verification</a> ·
  <a href="#quick-start">Setup</a> ·
  <a href="#whats-next">Next</a> ·
  <a href="#references">References</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/overview_dark.svg">
    <img width="1000" alt="Left: the RTX 3060 Ti memory hierarchy as a pyramid, registers at 256 KB per SM, shared memory and L1 at 128 KB per SM, a 4 MB L2 cache, and 8 GB of GDDR6 at 448 GB/s. Middle: how the best kernel tiles C, with one block's 128 × 128 tile of C, the 128 × 8 slice of A and 8 × 128 slice of B it stages in shared memory as it walks along K, and one thread's 8 × 8 tile held in registers. Right: share of cuBLAS on a 4096 × 4096 SGEMM, naive kernel 1.29%, best kernel 90.94%, cuBLAS 100%, 70× faster than naive with the same arithmetic." src="assets/diagrams/overview_light.svg">
  </picture>
</p>

---

## Performance

Here's where the kernels land against cuBLAS, on the same inputs and in the same process: a 4096 × 4096 × 4096 fp32
multiply on a 3060 Ti.

| | % of cuBLAS | vs naive |
|---|---:|---:|
| Naive kernel | 1.29% | 1× |
| **Best kernel (vectorized 2D blocktiling)** | **90.94%** | **70×** |
| Warptiled kernel | 87.68% | 68× |
| cuBLAS (`cublasSgemm`) | 100% | 78× |

- It's **70× faster** than the naive kernel, which does exactly the same arithmetic. The whole gain is in how the data
  gets to the math.
- It runs on **plain fp32 CUDA cores**, the same as `cublasSgemm`: no tensor cores and no hand-written assembly.
- cuBLAS is still about **1.1× faster**, and warptiling, which should close that gap, currently doesn't.
  [What's next](#whats-next) covers both.

## Matrix multiplication on a GPU

### What SGEMM computes

$$C = \alpha \cdot AB + \beta \cdot C$$

- **A** (M × K) and **B** (K × N) are the inputs and **C** (M × N) is the output. Every element of C is the dot
  product of one row of A with one column of B.
- **α and β** scale the product and the old C. The benchmarks use α = 1 and β = 0, so it's a plain C = AB.
- At M = N = K = 4096 that's 2 · 4096³ ≈ **137 billion** floating-point operations, one multiply and one add per term.

Every element of C is independent of the others, so the work splits naturally across threads: one element, or one
small tile of elements, per thread.

### Why the textbook version is slow

The naive kernel gives each thread one element of C and reads its row and column straight from global memory. That's
2K loads for 2K operations, so every value fetched from DRAM gets used for a single multiply-add and thrown away. The
GPU can do math far faster than its memory can feed it at that ratio, so it spends its time waiting.

The fix is to move data into faster memory and reuse it. A GPU has three levels that matter here:

- **Global memory** is the card's 8 GB of GDDR6, at 448 GB/s. It's only fast when the 32 threads of a *warp* (the
  group of threads that run one instruction together) read one contiguous chunk, which is called a *coalesced* access.
- **Shared memory (SMEM)** is a small on-chip scratchpad that the threads of one block share. It's much faster than
  global memory, but it holds kilobytes, not gigabytes.
- **Registers** are private to each thread and the fastest storage there is.

Every kernel below is the same idea pushed further: **load a value once into faster memory, then reuse it for as
many multiply-adds as possible.**

## How the best kernel works

The naive kernel and the best one do the same 137 billion operations. The difference is where each value lives on its
way to the math, and how many times it gets used once it's there.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/naive_vs_best_dark.svg">
  <img alt="Side by side, the path of each value from global memory to the math. Naive kernel: A and B in global memory go straight into registers, one value of A and one of B, skipping shared memory entirely; one multiply-add uses them and they're dropped; the loop goes back to DRAM for the next k, 4,096 times, then each thread writes one element of C. That's 2 global loads per multiply-add and 1.29% of cuBLAS. Best kernel: float4 loads bring a 128 × 8 slice of A (transposed) and an 8 × 128 slice of B into shared memory once per block; each thread reads 16 values into registers, 8 of A and 8 of B, and does a 64-multiply-add outer product; it loops over the slice's 8 columns, then over 512 slices of K, and writes an 8 × 8 tile of C with float4 stores. That's 1/64 of a global load per multiply-add and 90.94% of cuBLAS." src="assets/diagrams/naive_vs_best_light.svg">
</picture>

The best kernel splits C into tiles at three levels, so each value of A and B is read from global memory once per
block, from shared memory once per thread, and then used 8 times from a register.

| Level | Size | Owned by | Lives in |
|---|---|---|---|
| Block tile | 128 × 128 of C | one block of 256 threads | — |
| Slices of A and B | 128 × 8 and 8 × 128 | the whole block, loaded together | shared memory |
| Thread tile | 8 × 8 of C | one thread | 64 accumulators in registers |

The block walks along K in steps of 8, with a `__syncthreads()` barrier on either side of each step so no thread
reads a slice that's still being written.

- **Loads are 128 bits wide.** Each thread copies one `float4` of A and one of B per step. 256 threads × 4 floats is
  exactly one 128 × 8 slice, so a whole slice loads in a single pass.
- **A is transposed on the way in.** It's stored column by column in shared memory, so the 8 values of A a thread
  needs for one step sit next to each other instead of 8 floats apart.
- **The math is an outer product.** For each of the 8 columns of the slice, a thread multiplies its 8 values of A by
  its 8 values of B: 64 multiply-adds for 16 shared-memory reads.
- **C is written once**, with `float4` stores, applying α and β on the way out.

The warptiled kernel keeps the same loop but adds a level in between: each warp owns a 32 × 64 piece of a 64 × 128
block tile, and each thread computes 2 × 2 sub-tiles of 4 × 4 inside it.

## The optimization ladder

The kernel was built in seven steps, each one building on the last, and every step is kept as its own kernel in
[`kernels/`](kernels).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/ladder_dark.svg">
  <img alt="The steps in order with their share of cuBLAS and speedup over the previous step: 1 naive 1.29% (baseline), 2 coalesced 9.46% (7.33×), 3 tiled 12.66% (1.34×), 4 1D blocktiling 39.37% (3.11×), 5 2D blocktiling 79.27% (2.01×), 6 vectorized 90.94% (1.15×, the best), 7 warptiled 87.68% (0.96×, slower), then 8 autotuned warptiling as work in progress." src="assets/diagrams/ladder_light.svg">
</picture>

4096 × 4096 × 4096, fp32, α = 1, β = 0. "Speedup" is over the previous step, the same as the diagram, and each row
links to its kernel.

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Kernel</th>
      <th>What it does</th>
      <th align="right">% of cuBLAS¹</th>
      <th align="right">Speedup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5"><strong>Phase 1: Memory access</strong></td>
    </tr>
    <tr>
      <td>1</td>
      <td><a href="kernels/naive.cuh">Naive</a></td>
      <td>One thread per element of C</td>
      <td align="right">1.29%</td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td>2</td>
      <td><a href="kernels/coalesced.cuh">Coalesced</a></td>
      <td>Neighboring threads take neighboring columns</td>
      <td align="right">9.46%</td>
      <td align="right">7.33×</td>
    </tr>
    <tr>
      <td>3</td>
      <td><a href="kernels/tiled.cuh">Tiled</a></td>
      <td>32 × 32 tiles of A and B in shared memory</td>
      <td align="right">12.66%</td>
      <td align="right">1.34×</td>
    </tr>
    <tr>
      <td colspan="5"><strong>Phase 2: More work per thread</strong></td>
    </tr>
    <tr>
      <td>4</td>
      <td><a href="kernels/blocktiled-1d.cuh">1D blocktiling</a></td>
      <td>8 outputs per thread</td>
      <td align="right">39.37%</td>
      <td align="right">3.11×</td>
    </tr>
    <tr>
      <td>5</td>
      <td><a href="kernels/blocktiled-2d.cuh">2D blocktiling</a></td>
      <td>8 × 8 outputs per thread, from registers</td>
      <td align="right">79.27%</td>
      <td align="right">2.01×</td>
    </tr>
    <tr>
      <td colspan="5"><strong>Phase 3: Wider loads &amp; warp tiling</strong></td>
    </tr>
    <tr>
      <td>6</td>
      <td><a href="kernels/vectorized.cuh">Vectorized</a></td>
      <td><code>float4</code> loads and stores, A transposed</td>
      <td align="right"><strong>90.94%</strong></td>
      <td align="right">1.15×</td>
    </tr>
    <tr>
      <td>7</td>
      <td><a href="kernels/warptiled.cuh">Warptiled</a></td>
      <td>Warp-level tiles between block and thread</td>
      <td align="right">87.68%</td>
      <td align="right">0.96×</td>
    </tr>
  </tbody>
</table>

¹ Only the share of cuBLAS was recorded for this round. Absolute TFLOPS and per-kernel profiles come with the next
round of profiling, and speedups here are ratios of these percentages.

## What the numbers showed

Most of what mattered came down to memory, not math. These come from the share-of-cuBLAS numbers alone; a full
Nsight Compute pass is next.

- **Changing which thread gets which element was worth 7×.** The naive and coalesced kernels do the exact same
  arithmetic. In the naive one, neighboring threads take neighboring rows, so their reads of A land 16 KB apart.
  Giving them neighboring columns instead makes each warp's reads of B and writes of C one contiguous chunk.
- **Cutting global reads 32× bought 1.34×.** Tiling reads each value from global memory once per block instead of once
  per thread, but every multiply-add still needs two shared-memory reads, so the bottleneck just moved on chip.
- **The biggest win was more work per thread.** Computing 8, then 8 × 8 outputs per thread reuses every loaded value
  from registers, and those two steps were worth **6.3×** together.
- **Adding a level of tiling made it slower.** Warptiling is how CUTLASS-style kernels are organized, but with
  hand-picked sizes it lands about 4% behind the kernel it builds on. Occupancy (how many warps each SM can keep in
  flight) is the likely cause.

## How it's verified

Speed only counts if the answer is right, so the kernels get checked against a plain CPU version and timed against
cuBLAS on the same buffers.

- **A CPU reference.** [`scripts/kernel-runner/main.cu`](scripts/kernel-runner/main.cu) has a triple-loop SGEMM that
  checks every element of C to within 1e-2 and prints the first mismatch. It's O(N³) on the CPU, so it's meant for
  small matrices.
- **cuBLAS as the baseline.** [`scripts/benchmark/benchmark.cu`](scripts/benchmark/benchmark.cu) runs the kernel and
  `cublasSgemm` on the same device buffers, from 256 to 4096. cuBLAS is column-major, so it's called with A and B
  swapped, which gives the row-major C directly.

## Quick start

```bash
# benchmark against cuBLAS at 256, 512, 1024, 2048 and 4096
nvcc -O3 -arch=sm_86 scripts/benchmark/benchmark.cu -lcublas -o benchmark && ./benchmark

# run one kernel at 4096 (uncomment verify_result to check it on the CPU at a small size)
nvcc -O3 -arch=sm_86 scripts/kernel-runner/main.cu -o runner && ./runner
```

To try a different kernel, swap the kernel name and launch dimensions in the script (see the table below).

<details>
<summary>Requirements and how things are measured</summary>

**Requirements:** an NVIDIA GPU and the CUDA toolkit (`nvcc` and cuBLAS). `-arch=sm_86` is the 3060 Ti; use your
card's compute capability. Matrices are row-major, and apart from the naive and coalesced kernels, sizes must be a
multiple of the block tile.

- **Timing:** 10 warmup launches, then 100 timed launches with CUDA events, averaged.
- **Throughput:** TFLOPS is 2·M·N·K over the average time, and the share of cuBLAS is this kernel's TFLOPS over
  cuBLAS's, measured in the same process on the same buffers.

</details>

<details>
<summary>Launch configuration for each kernel</summary>

| Kernel | Block | Grid |
|---|---|---|
| `sgemm_naive` | `dim3(32, 32)` | `dim3(CEIL_DIV(M, 32), CEIL_DIV(N, 32))` |
| `sgemm_coalesced`, `sgemm_tiled` | `dim3(32, 32)` | `dim3(CEIL_DIV(N, 32), CEIL_DIV(M, 32))` |
| `sgemm_1d_bt` | `512` | `dim3(CEIL_DIV(N, 64), CEIL_DIV(M, 64))` |
| `sgemm_2d_bt`, `sgemm_vectorized` | `256` | `dim3(CEIL_DIV(N, 128), CEIL_DIV(M, 128))` |
| `sgemm_warptiled` | `128` | `dim3(CEIL_DIV(N, 128), CEIL_DIV(M, 64))` |

</details>

<details>
<summary>Repository layout</summary>

```
.
├── kernels/                    # one kernel per optimization step
│   ├── naive.cuh               #   1. one thread per element
│   ├── coalesced.cuh           #   2. coalesced global access
│   ├── coalesced-1d.cuh        #      the same idea with a 1D thread block
│   ├── tiled.cuh               #   3. shared-memory tiling
│   ├── tiled-pointers.cuh      #      the same, advancing pointers instead of indexing
│   ├── blocktiled-1d.cuh       #   4. 8 outputs per thread
│   ├── blocktiled-2d.cuh       #   5. 8 × 8 outputs per thread
│   ├── vectorized.cuh          #   6. float4 loads and stores (fastest)
│   └── warptiled.cuh           #   7. warp-level tiling
├── scripts/
│   ├── benchmark/benchmark.cu  # TFLOPS against cuBLAS, 256 to 4096
│   └── kernel-runner/main.cu   # run one kernel, with an optional CPU check
└── assets/diagrams/            # README diagrams, light and dark (python make_diagrams.py, standard library only)
```

</details>

## What's next

### Closing the last 9%

cuBLAS is about 1.1× faster than the best kernel here, and warptiling, the step that should close the gap, is
currently 4% slower than the kernel it builds on. Neither has been profiled yet, so this is where things stand, not a
diagnosis:

- **Warptiling's sizes are hand-picked.** The 64 × 128 block tile was already shrunk from 128 × 128 to fit more blocks
  per SM, and the warp and thread tiles were chosen to match. The best combination depends on registers, shared memory
  and occupancy together, which is a search problem, not a guess.
- **There's no profile yet.** The share of cuBLAS says how far off each kernel is, but not why. A full Nsight Compute
  pass on every kernel is what will say where the remaining time goes.

### What's left to add

| Change | What it fixes | Status |
|---|---|---|
| **Autotuner** | Sweeps block, warp and thread tile sizes for warptiling instead of hand-picking them | in progress |
| **Full profile** | Nsight Compute on every kernel, plus absolute TFLOPS, to diagnose the gap to cuBLAS | planned |
| **Arbitrary sizes** | Bounds checks so the tiled kernels handle sizes that aren't a multiple of the tile | planned |

## References

**Inspired by**
- Simon Boehm, [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM)
- NVIDIA Technical Blog, [*CUTLASS: Fast Linear Algebra in CUDA C++*](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)

**NVIDIA documentation**
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html): Coalesced Access to Global Memory and Shared Memory
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html): Shared Memory
- [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html): `cublas<t>gemm()`
