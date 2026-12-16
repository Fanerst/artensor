"""Time artensor's sparse-state contraction with backend="torch" and backend="tenferro".

This is the benchmark behind the Performance table in README.md: the 30-qubit, 14-cycle random
circuit (n30 m14) with 1,000 sparse-state amplitudes, on one fixed contraction scheme. The two
backends run alternately in one process, `--repeats` times each.

The network comes from https://github.com/Fanerst/sampled-einsum (commit c482b79), whose
`scripts/export_circuit.py` exported it from artensor's `examples/circuit_n30_m14_s0_e0_pEFGH.py`:
`data/n30m14/network.json` (labels, contraction path, bitstrings, reference amplitudes) and
`data/n30m14/tensors.bin`. The scheme is artensor's contraction tree rebuilt from that path, with
artensor's sparse scheme compiled from its depth-first order (sc_target 30), so every run
contracts the same scheme.

Each timed call starts from host tensors and ends with the result on the device, synchronized:
torch's tensors are moved to the device inside the timing, and tenferro's are converted and
uploaded inside its call. Each line of output is one JSON record: the time, the fidelity against
the reference amplitudes and, on CUDA, the device memory left free after the call (and torch's
peak allocation). A tenferro call that fails (for example out of device memory) prints its error
instead, and the runs go on. A torch call that fails ends the process: artensor's torch path
prints the failing step and exits.

Usage, from the artensor repository with the extension installed:

    python tenferro_backend/bench_backends.py DATA_DIR --device cuda --dtype complex64
    python tenferro_backend/bench_backends.py DATA_DIR --device cpu --threads 16

On CUDA the two backends share the device, so each hands its cached blocks back after its call:
torch with `torch.cuda.empty_cache()` after every call, and tenferro with
`artensor.tenferro_backend.empty_cache()` when torch runs too (see README.md). A tenferro-only
run keeps tenferro's cache between calls.
"""

import argparse
import json
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("data_dir", help="folder with network.json and tensors.bin")
parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N (default cpu)")
parser.add_argument("--dtype", default="complex64", choices=["complex64", "complex128"])
parser.add_argument("--threads", type=int, default=16, help="CPU threads for both backends")
parser.add_argument("--repeats", type=int, default=3, help="timed calls of each backend")
parser.add_argument(
    "--backends", default="torch,tenferro", help="comma-separated, run in this order"
)
parser.add_argument(
    "--artensor",
    default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    help="artensor checkout to import (default: this repository)",
)
args = parser.parse_args()
sys.path.insert(0, args.artensor)

torch.set_num_threads(args.threads)
from artensor import (  # noqa: E402
    AbstractTensorNetwork,
    ContractionTree,
    contraction_scheme_sparse,
    tensor_contraction_sparse,
)
from artensor import tenferro_backend  # noqa: E402

SC_TARGET = 30
dtype = {"complex64": torch.complex64, "complex128": torch.complex128}[args.dtype]
dev = torch.device(args.device)
backends = args.backends.split(",")

with open(os.path.join(args.data_dir, "network.json")) as f:
    ex = json.load(f)
labels, outputs, bitstrings = ex["inputs"], ex["output"], ex["bitstrings"]
reference = np.array([complex(re, im) for re, im in ex["reference"]])
# tensors.bin is column-major; transpose each tensor into artensor's row-major order.
raw = np.fromfile(os.path.join(args.data_dir, "tensors.bin"), dtype="<c16")
tensors, offset = [], 0
for ls in labels:
    r = len(ls)
    t = raw[offset : offset + 2**r].reshape((2,) * r).transpose(tuple(reversed(range(r))))
    tensors.append(np.ascontiguousarray(t))
    offset += 2**r
assert offset == raw.size

output_set = set(outputs)
n_labels = max(max(ls) for ls in labels) + 1
tensor_bonds = {i: [l for l in ls if l not in output_set] for i, ls in enumerate(labels)}
bond_dims = {l: 2.0 for l in range(n_labels) if l not in output_set}
final_nodes = [next(i for i, ls in enumerate(labels) if out in ls) for out in outputs]
tn = AbstractTensorNetwork(
    deepcopy(tensor_bonds), deepcopy(bond_dims), final_nodes, len(bitstrings)
)
# The exported path is in SSA form: each contraction's result gets the next new id.
rep = list(range(len(labels)))
order = []
for a, b in ex["path"]:
    order.append((rep[a], rep[b]))
    rep.append(rep[a])
ctree = ContractionTree(tn, order, 0)
complexity = [float(x) for x in ctree.tree_complexity()]
ctree.tree_order_dfs = lambda: list(order)
scheme, _, bitstrings_sorted = contraction_scheme_sparse(
    deepcopy(ctree), bitstrings, sc_target=SC_TARGET
)

position = {b: k for k, b in enumerate(bitstrings_sorted)}


def fidelity(a, b):
    return float(abs(np.vdot(b, a)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


print(
    f"tc 10^{complexity[0]:.2f}, sc 2^{complexity[1]:.1f}; scheme {len(scheme)} steps, "
    f"{len(bitstrings)} bitstrings; torch {torch.__version__}, {args.device}, "
    f"{args.threads} threads, {args.dtype}",
    flush=True,
)
host = [torch.from_numpy(t).to(dtype) for t in tensors]
results = {}
for k in range(1, args.repeats + 1):
    for backend in backends:
        line = {
            "backend": backend,
            "device": args.device,
            "threads": args.threads,
            "dtype": args.dtype,
            "run": k,
        }
        ts = out = None
        try:
            sync()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            ts = [t.to(dev) for t in host]
            out = tensor_contraction_sparse(ts, scheme, backend=backend)
            sync()
            line["seconds"] = round(time.perf_counter() - t0, 3)
            if dev.type == "cuda" and backend == "torch":
                line["torch_peak_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
        except RuntimeError as exc:  # e.g. out of device memory: report it, go on
            line["error"] = (str(exc).strip().splitlines() or [repr(exc)])[-1][-300:]
        if out is not None:
            amps_sorted = out.reshape(-1).cpu().numpy().astype(np.complex128)
            amps = np.array([amps_sorted[position[b]] for b in bitstrings])
            results[backend] = amps
            line["fidelity"] = fidelity(amps, reference)
            first = backends[0]
            if backend != first and first in results:
                ref = results[first]
                diff = np.max(np.abs(amps - ref)) / np.max(np.abs(ref))
                line[f"max_rel_diff_vs_{first}"] = float(diff)
        del ts, out
        if dev.type == "cuda":
            # Each allocator keeps its cached blocks from the other: torch's always, and
            # tenferro's since tenferro 0.14.
            torch.cuda.empty_cache()
            if backend == "tenferro" and len(backends) > 1:
                tenferro_backend.empty_cache(dev)
            line["device_free_gib"] = round(torch.cuda.mem_get_info(dev)[0] / 2**30, 1)
        print(json.dumps(line), flush=True)
