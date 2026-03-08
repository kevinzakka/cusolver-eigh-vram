"""cuSOLVER batched eigh VRAM overhead: measurement and Jacobi alternative."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import tyro

# Cholesky 4x4.


def cholesky_4x4(A: torch.Tensor) -> torch.Tensor:
  """Analytical Cholesky for batched 4x4 SPD matrices.

  Unrolled column by column. Exact for any SPD input; avoids loading the
  cuSOLVER shared library.
  """
  L = torch.zeros_like(A)
  L[..., 0, 0] = torch.sqrt(A[..., 0, 0])
  L[..., 1, 0] = A[..., 1, 0] / L[..., 0, 0]
  L[..., 2, 0] = A[..., 2, 0] / L[..., 0, 0]
  L[..., 3, 0] = A[..., 3, 0] / L[..., 0, 0]
  L[..., 1, 1] = torch.sqrt(A[..., 1, 1] - L[..., 1, 0] ** 2)
  L[..., 2, 1] = (A[..., 2, 1] - L[..., 2, 0] * L[..., 1, 0]) / L[..., 1, 1]
  L[..., 3, 1] = (A[..., 3, 1] - L[..., 3, 0] * L[..., 1, 0]) / L[..., 1, 1]
  L[..., 2, 2] = torch.sqrt(A[..., 2, 2] - L[..., 2, 0] ** 2 - L[..., 2, 1] ** 2)
  L[..., 3, 2] = (
    A[..., 3, 2] - L[..., 3, 0] * L[..., 2, 0] - L[..., 3, 1] * L[..., 2, 1]
  ) / L[..., 2, 2]
  L[..., 3, 3] = torch.sqrt(
    A[..., 3, 3] - L[..., 3, 0] ** 2 - L[..., 3, 1] ** 2 - L[..., 3, 2] ** 2
  )
  return L


# Jacobi eigendecomposition 3x3.


def eigh_3x3_jacobi(
  A: torch.Tensor,
  sweeps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Batched eigendecomposition for 3x3 symmetric matrices via cyclic Jacobi.

  Five sweeps converge to machine precision for 3x3. Returns eigenvalues in
  ascending order and eigenvectors as columns.
  """
  D = A.clone()
  V = torch.eye(3, device=A.device, dtype=A.dtype).expand_as(D).clone()

  for _ in range(sweeps):
    for p, q in ((0, 1), (0, 2), (1, 2)):
      r = 3 - p - q
      apq = D[..., p, q]
      app = D[..., p, p]
      aqq = D[..., q, q]

      # Givens rotation angle via the stable Jacobi formula.
      diff = aqq - app
      denom = 2 * apq
      tau = diff / denom
      t = torch.sign(tau) / (torch.abs(tau) + torch.sqrt(1 + tau * tau))
      t = torch.where(torch.abs(denom) > 1e-30, t, torch.zeros_like(t))

      c = 1 / torch.sqrt(1 + t * t)
      s = t * c

      # Update diagonal and off diagonal elements.
      D[..., p, p] = app - t * apq
      D[..., q, q] = aqq + t * apq
      D[..., p, q] = D[..., q, p] = 0

      arp = D[..., r, p].clone()
      arq = D[..., r, q].clone()
      D[..., r, p] = D[..., p, r] = c * arp - s * arq
      D[..., r, q] = D[..., q, r] = s * arp + c * arq

      # Accumulate eigenvectors.
      vp = V[..., :, p].clone()
      vq = V[..., :, q].clone()
      c_exp = c.unsqueeze(-1)
      s_exp = s.unsqueeze(-1)
      V[..., :, p] = c_exp * vp - s_exp * vq
      V[..., :, q] = s_exp * vp + c_exp * vq

  # Sort ascending to match torch.linalg.eigh convention.
  eigenvalues = torch.stack([D[..., 0, 0], D[..., 1, 1], D[..., 2, 2]], dim=-1)
  idx = eigenvalues.argsort(dim=-1)
  eigenvalues = eigenvalues.gather(-1, idx)
  V = V.gather(-1, idx.unsqueeze(-2).expand_as(V))

  return eigenvalues, V


# Helpers.


def make_batched_sym_3x3(n: int, device: str = "cuda") -> torch.Tensor:
  """Random symmetric positive definite 3x3 matrices."""
  A = torch.randn(n, 3, 3, device=device)
  return A @ A.mT + 0.01 * torch.eye(3, device=device)


def measure_reserved(label: str, fn) -> float:
  """Run fn(), report peak reserved GPU memory (MB)."""
  torch.cuda.empty_cache()
  torch.cuda.reset_peak_memory_stats()
  fn()
  torch.cuda.synchronize()
  peak_mb = torch.cuda.max_memory_reserved() / 1e6
  torch.cuda.empty_cache()
  print(f"  {label:25s}  {peak_mb:>8.1f} MB")
  return peak_mb


def time_ms(fn, *args, warmup: int = 3, repeats: int = 20) -> float:
  """Median wall time in ms."""
  for _ in range(warmup):
    fn(*args)
  torch.cuda.synchronize()
  times = []
  for _ in range(repeats):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    times.append((time.perf_counter() - t0) * 1000)
  times.sort()
  return times[len(times) // 2]


# CLI.


@dataclass
class Args:
  """cuSOLVER vs Jacobi: GPU memory and speed benchmark."""

  n_envs: list[int] = field(default_factory=lambda: [4096, 8192])
  """Number of parallel environments."""

  n_bodies: list[int] = field(default_factory=lambda: [20, 40])
  """Number of rigid bodies per environment."""

  chunk_size: int = 16384
  """Max batch per cuSOLVER call (avoids cusolverDnXsyevBatched limit)."""


def main() -> None:
  args = tyro.cli(Args)

  if not torch.cuda.is_available():
    print("CUDA not available.")
    return

  print(f"GPU:     {torch.cuda.get_device_name()}")
  print(f"PyTorch: {torch.__version__}")
  print()

  # Warm up CUDA runtime (but not cuSOLVER).
  _ = torch.randn(10, 10, device="cuda") @ torch.randn(10, 10, device="cuda").mT
  torch.cuda.synchronize()

  # GPU memory.

  print("=" * 60)
  print("Peak GPU memory (reserved by PyTorch CUDA allocator)")
  print("=" * 60)

  for ne in args.n_envs:
    for nb in args.n_bodies:
      n = ne * nb
      A = make_batched_sym_3x3(n)

      print(f"\n  {ne} envs x {nb} bodies = {n} matrices")

      measure_reserved("Jacobi eigh_3x3", lambda A=A: eigh_3x3_jacobi(A))

      def cusolver(A=A):
        chunks_w, chunks_v = [], []
        for chunk in A.split(args.chunk_size, dim=0):
          w, v = torch.linalg.eigh(chunk)
          chunks_w.append(w)
          chunks_v.append(v)
        return torch.cat(chunks_w, 0), torch.cat(chunks_v, 0)

      measure_reserved("cuSOLVER eigh (chunked)", cusolver)

  # Speed.

  print()
  print("=" * 60)
  print("Speed (median of 20 runs, 3 warmup)")
  print("=" * 60)

  for ne in args.n_envs:
    for nb in args.n_bodies:
      n = ne * nb
      A = make_batched_sym_3x3(n)

      def cusolver_chunked(A=A):
        for chunk in A.split(args.chunk_size, dim=0):
          torch.linalg.eigh(chunk)

      t_jacobi = time_ms(eigh_3x3_jacobi, A)
      t_cusolver = time_ms(cusolver_chunked)

      ratio = t_cusolver / t_jacobi if t_jacobi > 0 else float("inf")
      print(
        f"  {ne}x{nb} ({n:>6}):  "
        f"Jacobi {t_jacobi:>6.2f} ms   "
        f"cuSOLVER {t_cusolver:>6.2f} ms   "
        f"({ratio:.1f}x)"
      )

  # Correctness.

  print()
  print("=" * 60)
  print("Correctness")
  print("=" * 60)

  torch.manual_seed(42)
  A = make_batched_sym_3x3(1000)
  vals_ref, _ = torch.linalg.eigh(A)
  vals_jacobi, vecs_jacobi = eigh_3x3_jacobi(A)

  val_err = (vals_ref - vals_jacobi).abs().max().item()
  recon = vecs_jacobi @ torch.diag_embed(vals_jacobi) @ vecs_jacobi.mT
  recon_err = (recon - A).abs().max().item()
  print(f"  Eigenvalue max error vs torch.linalg.eigh: {val_err:.2e}")
  print(f"  Reconstruction max error (V D V^T vs A):   {recon_err:.2e}")


if __name__ == "__main__":
  main()
