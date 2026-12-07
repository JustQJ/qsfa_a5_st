"""Compare the three QSFA entry points with one operator call per ACLGraph replay."""

import argparse
import json
import os
from importlib import import_module, metadata
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch_npu

import qsfa_a5_st as st


def fill_sparse_indices(arrays, seed):
    indices = arrays["sparse_indices"].copy()
    rng = np.random.default_rng(seed)
    ends = arrays["actual_seq_lengths_query"]
    kv_lengths = np.repeat(arrays["actual_seq_lengths_kv"], np.diff(ends, prepend=0))
    for row, length in zip(indices[:, 0], kv_lengths, strict=True):
        valid = row[row >= 0]
        if len(valid) < row.size:
            available = np.setdiff1d(np.arange(length, dtype=row.dtype), valid, assume_unique=True)
            row[len(valid):] = rng.choice(available, size=row.size - len(valid), replace=False)
    return indices


def capture_and_measure(calls, arrays, rounds, replays, warmup):
    graphs, outputs, expected = {}, {}, {}
    times = {name: [] for name in calls}
    for name, call in calls.items():
        eager = call()
        if len(eager) not in (1, len(st.OUTPUTS)):
            raise ValueError(f"{name}: unexpected number of outputs: {len(eager)}")
        expected[name] = st.collect_outputs(torch, eager, arrays, st.OUTPUTS[:len(eager)])
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = call()
        graphs[name], outputs[name] = graph, result
        # A fresh replay must write the results even if capture populated the buffers.
        for tensor in result:
            tensor.fill_(float("nan"))
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        check_replay(name, result, arrays, expected[name])

    for _ in range(warmup):
        for graph in graphs.values():
            graph.replay()
    torch.npu.synchronize()
    orders = list(permutations(calls))
    for i in range(rounds):
        for name in orders[i % len(orders)]:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            replay = graphs[name].replay
            start.record()
            for _ in range(replays):
                replay()
            end.record()
            end.synchronize()
            times[name].append(1000.0 * start.elapsed_time(end) / replays)
    for name, result in outputs.items():
        check_replay(name, result, arrays, expected[name])
    torch.npu.synchronize()
    for graph in graphs.values():
        graph.reset()
    return {name: {"round_us": samples, "median_us": median(samples),
                   "min_us": min(samples), "max_us": max(samples),
                   "matches_eager_before_and_after": True} for name, samples in times.items()}


def check_replay(name, result, arrays, expected):
    actual = st.collect_outputs(torch, result, arrays, tuple(expected))
    for key, value in actual.items():
        if not np.array_equal(value.view(np.uint8), expected[key].view(np.uint8)):
            raise ValueError(f"{name}/{key}: graph replay differs from eager")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--cann-ops-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--replays", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if min(args.rounds, args.replays, args.warmup) < 1:
        parser.error("rounds, replays and warmup must be positive")

    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    import_module("vllm_ascend.vllm_ascend_C")
    vllm = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
    v2 = st.load_cann_v2(torch_npu, args.cann_ops_source)
    manifest, packed = st.open_fixtures(args.fixtures)
    cache = torch.from_numpy(packed).view(torch.float8_e4m3fn).to(device)
    attrs = manifest["attrs"]
    v1_attrs = {k: v for k, v in attrs.items() if k != "return_softmax_lse"}

    report = {
        "device": device, "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "rounds": args.rounds, "replays_per_round": args.replays, "warmup_replays": args.warmup,
        "backend_orders": list(permutations(("vllm", "cann_v1", "cann_v2"))),
        "versions": {k: metadata.version(k) for k in ("vllm-ascend", "torch-npu", "torch", "vllm")},
        "fixture_sha256": manifest["sha256"], "attrs": attrs, "cases": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in st.CASES:
        arrays = st.load_case(args.fixtures, case)
        inputs = {key: torch.from_numpy(arrays[key]).to(device) for key in st.INPUTS[1:]
                  if key != "sparse_indices"}
        inputs.update(key=cache, value=cache,
                      query=torch.from_numpy(arrays["query"].view(np.int16)).view(torch.bfloat16).to(device))
        seed = manifest["cases"][case]["seed"]
        report["cases"][case] = {}
        for distribution, indices in (("fixture", arrays["sparse_indices"]),
                                      ("full2048", fill_sparse_indices(arrays, seed))):
            st.fixture_checks(case, {**arrays, "sparse_indices": indices})
            inputs["sparse_indices"] = torch.from_numpy(indices).to(device)
            calls = {
                "vllm": lambda: vllm(**inputs, **attrs),
                "cann_v1": lambda: (torch_npu.npu_kv_quant_sparse_flash_attention(**inputs, **v1_attrs),),
                "cann_v2": lambda: v2.run(*(inputs[k] for k in st.NPU_INPUTS), *(attrs[k] for k in st.ATTRS)),
            }
            measured = capture_and_measure(calls, arrays, args.rounds, args.replays, args.warmup)
            counts, rows = np.unique((indices >= 0).sum(axis=-1), return_counts=True)
            report["cases"][case][distribution] = {
                "valid_candidates_to_rows": dict(zip(map(str, counts), map(int, rows), strict=True)),
                "backends": measured,
            }
            print(case, distribution, {k: round(v["median_us"], 3) for k, v in measured.items()}, flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
