# cuSOLVER batched eigh: ~4.4 GB persistent VRAM overhead

Minimal reproduction for [mjlab#753](https://github.com/mujocolab/mjlab/issues/753).

## Background

In reinforcement learning (RL) for robotics, domain randomization perturbs
each robot's physical parameters (mass, center of mass, and inertia tensor) to
improve sim to real transfer. A typical setup runs 4096 parallel environments
on a single GPU, each with roughly 20 rigid bodies (e.g. a humanoid).

For physically consistent inertia randomization, the
[pseudo inertia parameterization (Rucker & Wensing, 2022)](https://par.nsf.gov/servlets/purl/10347458)
factors the 4x4 pseudo inertia matrix J via Cholesky decomposition
(J = LL^T), applies a random upper triangular perturbation U, then recovers
the new body parameters from J' = (UL)(UL)^T. Recovering the principal moments
and principal frame orientation from J' requires eigendecomposition of the 3x3
inertia tensor at the center of mass, once per body per environment. At 4096
environments and 20 bodies, this amounts to roughly 82,000 small
eigendecompositions per call.

The Cholesky step operates only on the default (unperturbed) body parameters,
so it processes roughly 20 matrices regardless of the number of environments.
The eigendecomposition step operates on every environment times every body
(environments x bodies), making it the dominant cost.

## Problem

`torch.linalg.eigh` delegates to NVIDIA's cuSOLVER library for GPU
eigendecomposition. When called on batched 3x3 matrices, cuSOLVER allocates
internal workspace buffers that persist in PyTorch's CUDA caching allocator.
This overhead is invisible to `torch.cuda.memory_allocated()` (which tracks
only tensor storage) but visible to `torch.cuda.memory_reserved()` and
`nvidia-smi` (which report the full allocator pool).

At the batch sizes typical in RL (environments x bodies, so 82k to 328k
matrices), cuSOLVER reserves approximately **4.4 GB** of persistent GPU memory
that is never released, even after all result tensors are freed. cuSOLVER also
imposes an undocumented batch size limit of roughly 32,000 matrices, requiring
additional chunking logic to avoid runtime errors.

The Cholesky call alone would also load cuSOLVER and trigger the same overhead,
even though its batch is small. Both calls are replaced to avoid loading the
library entirely.

## Solution

For small, fixed size matrices (3x3 and 4x4), cuSOLVER is unnecessary. We
replace `torch.linalg.eigh` with a
[cyclic Jacobi eigendecomposition](https://en.wikipedia.org/wiki/Jacobi_eigenvalue_algorithm)
and `torch.linalg.cholesky` with an unrolled analytical Cholesky. Both run
entirely as standard PyTorch tensor operations with no external library
dependencies.

The Jacobi method repeatedly applies planar (Givens) rotations, each of which
exactly diagonalizes a 2x2 subblock of the matrix. For a 3x3 symmetric matrix,
one sweep consists of three rotations (one per off diagonal pair). The off
diagonal norm decreases quadratically with each sweep, so five sweeps reach
machine precision for 3x3. The accumulated product of all rotations yields the
eigenvector matrix.

Results on RTX 5070 Ti, PyTorch 2.10, CUDA 12.8:

| Method | Peak GPU memory | Wall time (82k matrices) |
|--------|-----------------|--------------------------|
| cuSOLVER (chunked at 16k) | 4,452 MB | 6.68 ms |
| Jacobi (5 sweeps) | 29 MB | 3.83 ms |

The Jacobi implementation:

1. Eliminates ~4.4 GB of persistent GPU memory overhead.
2. Removes the cuSOLVER batch size limit, so no chunking is needed.
3. Is 1.7x faster at the typical batch size of 82k matrices.
4. Matches `torch.linalg.eigh` to float32 precision (max error ~6e-6).

## Usage

The script measures GPU memory, wall time, and correctness for both methods
across all combinations of environment and body counts.

```bash
uv run main.py
uv run main.py --n-envs 4096 8192 --n-bodies 20 40
```

Example output:

```
GPU:     NVIDIA GeForce RTX 5070 Ti Laptop GPU
PyTorch: 2.10.0+cu128

============================================================
Peak GPU memory (reserved by PyTorch CUDA allocator)
============================================================

  4096 envs x 20 bodies = 81920 matrices
  Jacobi eigh_3x3                52.4 MB
  cuSOLVER eigh (chunked)      4475.3 MB

  4096 envs x 40 bodies = 163840 matrices
  Jacobi eigh_3x3                73.4 MB
  cuSOLVER eigh (chunked)      4498.4 MB

  8192 envs x 20 bodies = 163840 matrices
  Jacobi eigh_3x3                73.4 MB
  cuSOLVER eigh (chunked)      4477.4 MB

  8192 envs x 40 bodies = 327680 matrices
  Jacobi eigh_3x3               115.3 MB
  cuSOLVER eigh (chunked)      4498.4 MB

============================================================
Speed (median of 20 runs, 3 warmup)
============================================================
  4096x20 ( 81920):  Jacobi   3.85 ms   cuSOLVER   5.34 ms   (1.4x)
  4096x40 (163840):  Jacobi   4.25 ms   cuSOLVER  10.15 ms   (2.4x)
  8192x20 (163840):  Jacobi   4.29 ms   cuSOLVER  12.81 ms   (3.0x)
  8192x40 (327680):  Jacobi   8.20 ms   cuSOLVER  20.20 ms   (2.5x)

============================================================
Correctness
============================================================
  Eigenvalue max error vs torch.linalg.eigh: 5.72e-06
  Reconstruction max error (V D V^T vs A):   5.72e-06
```
