# artensor-tenferro

An optional contraction backend for artensor built on
[tenferro](https://github.com/tensor4all/tenferro-rs), a Rust tensor library, running on the
CPU or on CUDA GPUs. With it installed, artensor's contraction functions accept
`backend="tenferro"`:

```python
import torch
from artensor import quantum_circuit_simulation

amplitudes, bitstrings = quantum_circuit_simulation(
    "circuit.qsim", bitstrings, sc_target=30, device="cuda", backend="tenferro"
)
```

The same argument works on `tensor_contraction`, `tensor_contraction_sparse`,
`tensor_network_contraction` and `TensorNetworkSimulation.contraction`. Inputs and results stay
torch tensors, and the result lands on `device`. The torch backend remains the default.

## Install

You need Rust 1.96 or newer (see [rustup.rs](https://rustup.rs)). From the artensor
repository:

```bash
pip install ./tenferro_backend
```

For CUDA, enable the `cuda` feature at build time:

```bash
MATURIN_PEP517_ARGS="--features cuda" pip install ./tenferro_backend
```

At run time a CUDA build needs an NVIDIA driver, cuBLAS and NVRTC from the CUDA toolkit, and
cuTENSOR 2. They are loaded when the first CUDA backend opens. cuBLAS and NVRTC are found through
the system's library search (`LD_LIBRARY_PATH`) as `libcublas.so` and `libnvrtc.so`, or under
their CUDA 12 names. cuTENSOR is found the same way, or at the path in `TENFERRO_CUTENSOR_PATH`.
CUDA 13 works too: put the toolkit's `lib64`, which has the unversioned names, on
`LD_LIBRARY_PATH`. The tests passed that way with cuBLAS 13, NVRTC 13 and cuTENSOR 2.8
(`pip install cutensor-cu13`). Check the build with:

```python
import artensor_tenferro
artensor_tenferro.CUDA_BUILD, artensor_tenferro.cuda_available()
```

For development, `maturin develop --release` builds the extension into the active environment.

## How it works

`artensor/tenferro_backend.py` compiles a contraction scheme into a short program over numbered
slots. The program has binary einsums, row selections, reshapes and concatenations, and follows
`tensor_contraction` or `tensor_contraction_sparse` step by step. The extension runs it on one
tenferro engine, and the loop over sliced bonds runs inside the extension too. So a sliced
contraction is one call, and its tensors stay on the GPU between slices. Each array crosses
between NumPy and tenferro once, without reordering. A row-major array is used as the
column-major tensor with its axes reversed, and the program's axes and labels are mapped to
match.

The backend keeps one engine per device (`artensor.tenferro_backend.get_backend`). A CPU engine
uses `torch.get_num_threads()` threads, so `torch.set_num_threads` sets both backends.

tenferro's CPU workers pin themselves, one to a CPU, to CPUs of the calling process's CPU set,
spread over its NUMA nodes (threadteam 0.6). Every process picks the same CPUs, and nothing
moves the workers off a busy one. So when several processes run at once, or other jobs keep some
CPUs busy, give each process its own idle CPUs, for example with `taskset -c`. The calling
thread gets its own CPU set back when each call returns. (tenferro 0.12 left it on a single CPU,
tensor4all/tenferro-rs#2597, so torch's next four 3072 × 3072 matmuls took 42 s instead of
0.2 s; artensor had to restore the set after every call.)

## Differences from the torch backend

- **No autograd:** results do not track gradients.
- **Inputs are left unchanged:** the torch functions overwrite entries of the `tensors` they are
  given; the tenferro path does not.
- **Scientific notation:** `tensor_contraction_sparse(..., scientific_notation=True)` is
  supported, but not inside a sliced contraction. The simulation functions never combine them.
- **Dtypes:** complex64, complex128, float32 and float64.
- **GPUs:** CUDA contractions go through cuTENSOR. On a V100S (sm_70), the cuTENSOR 2 library
  tested here refuses to create a handle (`CUTENSOR_STATUS_NOT_SUPPORTED`), so use newer GPUs.
  The tests ran on an A100 (tenferro 0.12) and on an RTX 5090 (tenferro 0.13), and the
  benchmark also on an H800.

## Performance

[`bench_backends.py`](bench_backends.py) times both backends on a 30-qubit, 14-cycle random
circuit with 1,000 sparse-state amplitudes, on one artensor scheme (10^11.7 flops, largest
tensor 2^30). The network is `data/n30m14` of
[Fanerst/sampled-einsum](https://github.com/Fanerst/sampled-einsum) at commit c482b79. Each timed
call starts from host tensors and ends with the result on the device, and the two backends run
alternately in one process.

On the CPU, with 16 threads of 2× Xeon Platinum 8268 and torch 2.5.1 (2026-12-07), both backends
ran on the same 16 idle cores of one socket (`taskset -c`):

| dtype | torch | tenferro 0.12 | tenferro 0.13 |
|---|---|---|---|
| complex64 | 40–42 s | 111–132 s | 46–48 s |
| complex128 | 64–68 s | 208–226 s | 86 s |

tenferro 0.13 is 2.4–2.8× faster than 0.12 here and within 1.1–1.3× of torch. The amplitudes are
the same in both versions and agree with torch's to 1e-6 (complex64) and 2e-15 (complex128).
Without the CPU mask, while another user's job held CPUs 0–14 of that host, tenferro 0.13 took
60–62 s in complex64: seven of its workers had pinned themselves to busy CPUs (see above).

On an A100 80GB PCIe, with tenferro 0.12 and torch 2.5.1 (2026-11-23):

| dtype | torch | tenferro 0.12 |
|---|---|---|
| complex64 | 0.85–1.06 s | 9.7–10.0 s |
| complex128 | 1.3–2.2 s | 19.8–20.5 s |

Most of that gap was tenferro 0.12's 4 GiB pool budget. Large intermediates were handed back to
the driver at stream drains and mapped again by the next allocation: 7.9 s of a 9.6 s run
(tensor4all/tenferro-rs#2706). With the budget raised to the device's size
(tensor4all/tenferro-rs#2717), tenferro's main branch matched torch there, 0.86 s in complex64.
tenferro 0.13 keeps up to 90% of the device by default; see [GPU memory](#gpu-memory).

On an H800 80GB, with torch 2.14.1 and cuTENSOR 2.6.0 (2026-12-07), times of the second and
third of three runs (the first adds one-time setup):

| dtype | torch | tenferro 0.12 | tenferro 0.13 |
|---|---|---|---|
| complex64 | 0.41 s | 2.3–2.5 s | 0.54–0.76 s |
| complex128 | 14.6 s | 12.5 s | 9.3–9.4 s |

There tenferro 0.13 is 3.3–4.3× faster than 0.12 in complex64, run for run, and within 1.3–1.9×
of torch; on its own it took 0.53–0.54 s. The H800's double-precision throughput is a small
fraction of the A100's, so complex128 is slow there on both backends, and tenferro is the faster
one.

On a 32 GB RTX 5090, with torch 2.14.1 and cuTENSOR 2.8.1 (2026-12-07), this scheme does not fit
on tenferro. Its largest steps contract a 2^30 tensor (8 GiB in complex64) with a two-qubit gate
or with a block of up to six qubits. One such step needs three times the tensor's size on torch.
On tenferro 0.13 it needs three times for a gate and four times for a six-qubit block, so 32 GiB
here; on tenferro 0.12, four and five times. These counts come from single steps on a 2^29
tensor and include cuTENSOR's workspace, which depends on the cuTENSOR version: with cuTENSOR
2.6.0 the six-qubit block needs 3.5 times on tenferro 0.13 (tensor4all/tenferro-rs#2706). So
torch runs the complex64 case in 0.7–0.8 s with a peak of 24 GiB, while both tenferro versions
run out of device memory, whatever the pool budget. Neither backend fits complex128.

## GPU memory

tenferro allocates device memory from a CUDA memory pool and keeps what it frees there for
reuse. The pool gives idle memory back to the driver only when the device is synchronized, and
only what is above its budget: `TENFERRO_CUDA_POOL_RELEASE_MIB`, in MiB, by default 90% of the
device's memory (tensor4all/tenferro-rs#2795). tenferro 0.13's own calls do not trigger that
release. So after a call the pool keeps the call's peak footprint, whatever the budget, until
something synchronizes the device.

On an RTX 5090, a tenferro 0.13 call that contracted a 4 GiB tensor left 16 GiB in the pool, and
two more tenferro calls left it there. `torch.cuda.synchronize()` then brought it down to 4 GiB
with a budget of 0, and left it at 16 GiB with the default budget. (tenferro 0.12 gave memory
back down to its 4 GiB budget at its next call.)

torch in the same process could still use that memory. On an H800 with 52.5 GiB free and 26 GiB
idle in tenferro's pool, torch allocated 72 GiB in 4 GiB tensors, and the pool's idle memory
went to torch; a single 68.5 GiB allocation failed, though. So when torch or another process
runs out of memory after tenferro's calls, set a lower budget before the first tenferro call,
and call `torch.cuda.synchronize()` in tenferro's process after its calls:

```bash
export TENFERRO_CUDA_POOL_RELEASE_MIB=4096
```

The pool always keeps at least 256 MiB. A low budget costs time, since each call after a release
maps its memory again: on the H800, with the device synchronized before each call, a budget of
4096 made the complex64 benchmark take 0.60 s instead of 0.53 s. In the other direction, call
`torch.cuda.empty_cache()` after torch's work, so that tenferro can use the memory torch has
cached.

## Versions

The crate builds against tenferro 0.13 from crates.io (released 2026-12-05). For this backend,
0.13 brings, among other changes:

- threadteam 0.6: the calling thread is no longer left on one CPU (tensor4all/tenferro-rs#2597);
- no one-thread copy in CPU einsum with large results (tensor4all/tenferro-rs#2716);
- strided operands read in place on CUDA (tensor4all/tenferro-rs#2721), and the axes of CUDA
  gathers and concatenations merged before dispatch (tensor4all/tenferro-rs#2727; the backend
  merges them as well);
- no stream drain per CUDA launch (tensor4all/tenferro-rs#2667);
- a CUDA pool budget of 90% of the device, and an explicit `TENFERRO_CUDA_POOL_RELEASE_MIB` up
  to the device's memory (tensor4all/tenferro-rs#2795, tensor4all/tenferro-rs#2717).

A build is tied to its tenferro version: after pulling a new artensor, run the `pip install`
above again.
