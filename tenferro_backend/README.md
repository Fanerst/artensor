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

The backend keeps one engine per device (`artensor.tenferro_backend.get_backend`), and
`artensor.tenferro_backend.empty_cache()` hands their cached device memory back (see
[GPU memory](#gpu-memory)). A CPU engine uses `torch.get_num_threads()` threads, so
`torch.set_num_threads` sets both backends.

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
  The tests ran on an A100 (tenferro 0.12 and 0.14) and on an RTX 5090 (tenferro 0.13), and
  the benchmark also on an H800, and on the A100 and the RTX 5090 with tenferro 0.14.

## Performance

[`bench_backends.py`](bench_backends.py) times both backends on a 30-qubit, 14-cycle random
circuit with 1,000 sparse-state amplitudes, on one artensor scheme (10^11.7 flops, largest
tensor 2^30). The network is `data/n30m14` of
[Fanerst/sampled-einsum](https://github.com/Fanerst/sampled-einsum) at commit c482b79. Each timed
call starts from host tensors and ends with the result on the device. The two backends run
alternately in one process, and on CUDA each hands its cached device memory back after its call.

On the CPU, with 16 threads of 2× Xeon Platinum 8268 and torch 2.5.1, both backends ran on the
same 16 idle cores of one socket (`taskset -c`), tenferro 0.12 and 0.13 on 2026-12-07 and 0.14 on
2026-12-14:

| dtype | torch | tenferro 0.12 | tenferro 0.13 | tenferro 0.14 |
|---|---|---|---|---|
| complex64 | 39–42 s | 111–132 s | 46–48 s | 33–34 s |
| complex128 | 63–68 s | 208–226 s | 86 s | 67–69 s |

Against torch in the same runs, tenferro 0.14 took 0.86 times torch's time in complex64 and 1.07
times in complex128; 0.13 took 1.1–1.2 and 1.3 times, and 0.12 about 3 times. In 0.14 the
amplitudes agree with torch's to 1.1e-6 (complex64) and 2e-15 (complex128), as before.
Without the CPU mask, while another user's job held CPUs 0–14 of that host, tenferro 0.13 took
60–62 s in complex64: seven of its workers had pinned themselves to busy CPUs (see above).

On an A100 80GB PCIe, with tenferro 0.12 and torch 2.5.1 (2026-11-23):

| dtype | torch | tenferro 0.12 |
|---|---|---|
| complex64 | 0.85–1.06 s | 9.7–10.0 s |
| complex128 | 1.3–2.2 s | 19.8–20.5 s |

Most of that gap was tenferro 0.12's 4 GiB pool budget. Large intermediates were handed back to
the driver at stream drains and mapped again by the next allocation: 7.9 s of a 9.6 s run
(tensor4all/tenferro-rs#2706). On the same machine with tenferro 0.14 (2026-12-15; driver
535.54.03, CUDA 12.2, cuTENSOR 2.6.0), complex64 took 1.46 s against torch's 0.87 s, with either
CUDA allocator (see [GPU memory](#gpu-memory)). The default one peaked at 27,083 MiB, like torch
at 27,075 MiB, and the pool at 35,325 MiB. On another A100, with newer CUDA libraries (torch 2.15
built for CUDA 13.2), the tenferro maintainers measured 0.72 s against torch's 0.89 s for 0.14, at
torch's peak (tensor4all/tenferro-rs#3085).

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

On a 32 GB RTX 5090, with torch 2.14.1 and cuTENSOR 2.8.1, this scheme fits on tenferro 0.14
(2026-12-14). Its largest steps contract a 2^30 tensor (8 GiB in complex64) with a two-qubit gate
or with a block of up to six qubits, and such a step needs three times the tensor's size on
torch. tenferro 0.13 and 0.12 ran out of device memory here (2026-12-07): counting cuTENSOR's
workspace, they needed four and five times the tensor's size for a six-qubit block. In complex64,
times of the second and later runs:

| | torch | tenferro 0.14 |
|---|---|---|
| each backend alone | 0.69 s | 0.59 s |
| alternating in one process | 0.68 s | 0.65–0.70 s |
| peak device memory (nvidia-smi) | 27,152 MiB | 27,140 MiB |

Alternating costs tenferro 0.06–0.11 s per call. About 0.04 s of that is mapping its memory
again after handing it back (see [GPU memory](#gpu-memory)): on its own, with `empty_cache()`
after every call, it took 0.63 s. The amplitudes agree with torch's to 1.2e-6, relative to the
largest. Neither backend fits complex128. The first tenferro call on a machine also compiles
tenferro's CUDA kernels, about a minute, and later processes reuse them from
`~/.cache/tenferro`.

## GPU memory

tenferro keeps the device memory it frees for its own reuse. Since tenferro 0.14 its CUDA
allocator is a caching allocator over the driver's virtual memory API, like torch's with
expandable segments (tensor4all/tenferro-rs#3030). It gives cached memory back to the driver only
when one of its own allocations fails, or when asked:

```python
from artensor import tenferro_backend

tenferro_backend.empty_cache()  # every tenferro backend; empty_cache("cuda:1") for one device
```

Until then torch cannot use that memory, in the same process or in another one. So call
`empty_cache()` after tenferro's work when torch needs the memory, as `torch.cuda.empty_cache()`
does in the other direction; [`bench_backends.py`](bench_backends.py) does both between its calls.
On the RTX 5090 above, tenferro held 25.9 GiB after a call of the benchmark, and without
`empty_cache()` torch's next call ran out of memory; with it, every call ran. `empty_cache()`
frees no live tensor, and the next tenferro call maps its memory again. On the benchmark that
cost 0.04 s on the RTX 5090 (0.63 s instead of 0.59 s), but 0.56 s on the A100 with driver 535
(2.02 s instead of 1.46 s). `empty_cache()` itself took about 33 ms for 6 GiB on the RTX 5090.

Setting `TENFERRO_CUDA_ALLOCATOR=pool` before the first CUDA backend opens brings back tenferro
0.13's memory pool. torch could use that pool's idle memory (tenferro 0.13 on an H800), but on
the RTX 5090 the pool ran out of memory in one of nine calls of the benchmark run on its own. The pool's budget,
`TENFERRO_CUDA_POOL_RELEASE_MIB`, applies only to the pool; the default allocator ignores it.

## Versions

The crate builds against tenferro 0.14 from crates.io (released 2026-12-14). For this backend, 0.14
brings, among other changes:

- the caching allocator of [GPU memory](#gpu-memory) as the CUDA default
  (tensor4all/tenferro-rs#3030, tensor4all/tenferro-rs#3085);
- cuTENSOR workspaces sized and borrowed per call (tensor4all/tenferro-rs#3010,
  tensor4all/tenferro-rs#3032), the larger of a contraction's workspace and output allocated first
  (tensor4all/tenferro-rs#3096, tensor4all/tenferro-rs#3085), and binary contractions whose output
  lists the operands' free axes in swapped order written without a transposed copy
  (tensor4all/tenferro-rs#3085).

Together they let the benchmark fit a 32 GB GPU, where it now runs faster than torch.

A build is tied to its tenferro version: after pulling a new artensor, run the `pip install`
above again.
