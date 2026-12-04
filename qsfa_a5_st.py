"""Generate, verify, run and compare the two profiled A5 QSFA tensor signatures."""

import argparse
import hashlib
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np


CASES = {"t120_b30": (120, 30, 336), "t128_b32": (128, 32, 288)}
SEED = 20261203
HEADS = 96
NOPE = 512
ROPE = 64
TILE = 128
PAGES = 5904
PAGE_SIZE = 128
TABLE_WIDTH = 144
TOPK = 2048
ROW_BYTES = NOPE + 2 * ROPE + 4 * (NOPE // TILE)
KV_SHAPE = (PAGES, PAGE_SIZE, 1, ROW_BYTES)
KV_FILE = "kv_packed.npy"
ATTRS = {
    "scale_value": (NOPE + ROPE) ** -0.5,
    "key_quant_mode": 2,
    "value_quant_mode": 2,
    "sparse_block_size": 1,
    "layout_query": "TND",
    "layout_kv": "PA_BSND",
    "sparse_mode": 0,
    "attention_mode": 2,
    "quant_scale_repo_mode": 1,
    "tile_size": TILE,
    "rope_head_dim": ROPE,
    "return_softmax_lse": True,
}
INPUTS = ("query", "sparse_indices", "block_table", "actual_seq_lengths_query", "actual_seq_lengths_kv")
OUTPUTS = ("attention_out", "softmax_max", "softmax_sum")
NPU_INPUTS = ("query", "key", "value", *INPUTS[1:])
TOLERANCES = {
    "attention_out": (1e-3, 1e-2),
    "softmax_max": (1e-4, 1e-4),
    "softmax_sum": (2e-3, 1e-4),
    "softmax_lse": (1e-4, 1e-4),
}
TENSOR_DTYPES = {
    "query": "bfloat16",
    "key": "float8_e4m3fn",
    "value": "float8_e4m3fn",
    "sparse_indices": "int32",
    "block_table": "int32",
    "actual_seq_lengths_query": "int32",
    "actual_seq_lengths_kv": "int32",
    "attention_out": "bfloat16",
    "softmax_max": "float32",
    "softmax_sum": "float32",
}
VALID_COUNTS = (2048, 1793, 1537, 1025)
FP8_CODES = np.array(
    [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8], dtype=np.uint8
)


def bf16_bits(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_float(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def fp8_float(x):
    exponent = (x >> 3) & 0x0F
    mantissa = (x & 0x07).astype(np.float32) / 8
    magnitude = np.ldexp(mantissa + (exponent != 0), np.maximum(exponent, 1).astype(np.int32) - 7)
    signed = np.where((x & 0x80) != 0, -magnitude, magnitude)
    return np.where((x & 0x7F) == 0x7F, np.float32(np.nan), signed)


def build_cache(path):
    rng = np.random.Generator(np.random.PCG64(SEED))
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=KV_SHAPE)
    for start in range(0, PAGES, 64):
        rows = cache[start : start + 64].reshape(-1, ROW_BYTES)
        count = len(rows)
        code_indices = rng.integers(len(FP8_CODES), size=(count, NOPE), dtype=np.uint8)
        rows[:, :NOPE] = FP8_CODES[code_indices]
        rope = rng.standard_normal((count, ROPE), dtype=np.float32) * 0.5
        rows[:, NOPE : NOPE + 2 * ROPE] = bf16_bits(rope).view(np.uint8)
        scales = rng.uniform(0.05, 0.15, size=(count, NOPE // TILE)).astype(np.float32)
        rows[:, NOPE + 2 * ROPE :] = scales.view(np.uint8)
    cache.flush()
    return cache


def build_inputs(tokens, batch, block_order):
    rng = np.random.Generator(np.random.PCG64(SEED + tokens))
    tokens_per_request = tokens // batch
    query = rng.standard_normal((tokens, HEADS, NOPE + ROPE), dtype=np.float32) * 0.75
    kv_lengths = 18049 + (37 * np.arange(batch, dtype=np.int32)) % 336
    indices = np.full((tokens, 1, TOPK), -1, dtype=np.int32)
    for row in range(tokens):
        request, query_pos = divmod(row, tokens_per_request)
        count = VALID_COUNTS[(request + query_pos) % len(VALID_COUNTS)]
        indices[row, 0, :count] = rng.choice(kv_lengths[request], size=count, replace=False)
    return {
        "query": bf16_bits(query),
        "sparse_indices": indices,
        "block_table": block_order[: batch * TABLE_WIDTH].reshape(batch, TABLE_WIDTH),
        "actual_seq_lengths_query": np.arange(1, batch + 1, dtype=np.int32) * tokens_per_request,
        "actual_seq_lengths_kv": kv_lengths,
    }


def describe_case(name):
    tokens, batch, count = CASES[name]
    return {
        "profile_records": count,
        "seed": SEED + tokens,
        "query": [tokens, HEADS, NOPE + ROPE],
        "sparse_indices": [tokens, 1, TOPK],
        "block_table": [batch, TABLE_WIDTH],
        "actual_seq_lengths_query": [batch],
        "actual_seq_lengths_kv": [batch],
        "attention_out": [tokens, HEADS, NOPE],
        "softmax_max": [1, tokens, HEADS],
        "softmax_sum": [1, tokens, HEADS],
    }


def fixture_checks(name, arrays):
    spec = describe_case(name)
    for key, array in arrays.items():
        dtype = TENSOR_DTYPES[key]
        expected = np.uint16 if dtype == "bfloat16" else np.dtype(dtype)
        if list(array.shape) != spec[key] or array.dtype != expected:
            raise ValueError(f"{name}/{key}: unexpected shape or dtype: {array.shape}, {array.dtype}")
    table = arrays["block_table"]
    if table.min() < 0 or table.max() >= PAGES or np.unique(table).size != table.size:
        raise ValueError(f"{name}: invalid physical block IDs")
    q_ends = arrays["actual_seq_lengths_query"]
    lengths = arrays["actual_seq_lengths_kv"]
    if not np.all(np.diff(q_ends, prepend=0) == 4) or q_ends[-1] != spec["query"][0]:
        raise ValueError(f"{name}: invalid TND cumulative query lengths")
    if lengths.min() < TOPK or lengths.max() > TABLE_WIDTH * PAGE_SIZE:
        raise ValueError(f"{name}: KV lengths exceed the block table capacity")
    lengths_per_row = np.repeat(lengths, np.diff(q_ends, prepend=0))
    indices = arrays["sparse_indices"][:, 0]
    for row, kv_length in zip(indices, lengths_per_row, strict=True):
        count = np.count_nonzero(row != -1)
        if count not in VALID_COUNTS or not np.all(row[count:] == -1):
            raise ValueError(f"{name}: invalid sparse count or padding")
        if row[:count].min() < 0 or row[:count].max() >= kv_length or np.unique(row[:count]).size != count:
            raise ValueError(f"{name}: invalid logical KV indices")


def golden(inputs, cache, scale_value):
    query = bf16_float(inputs["query"])
    indices = inputs["sparse_indices"][:, 0]
    block_table = inputs["block_table"]
    q_ends = inputs["actual_seq_lengths_query"]
    request_ids = np.repeat(np.arange(len(q_ends)), np.diff(q_ends, prepend=0))
    attention = np.empty((len(query), HEADS, NOPE), dtype=np.uint16)
    max_values = np.empty((1, len(query), HEADS), dtype=np.float32)
    sums = np.empty_like(max_values)
    for row, request in enumerate(request_ids):
        tokens = indices[row, indices[row] != -1]
        pages = block_table[request, tokens // PAGE_SIZE]
        packed = cache[pages, tokens % PAGE_SIZE, 0]
        nope = fp8_float(packed[:, :NOPE])
        rope = bf16_float(packed[:, NOPE : NOPE + 2 * ROPE].copy().view(np.uint16))
        scales = packed[:, NOPE + 2 * ROPE :].copy().view(np.float32)
        value = bf16_float(bf16_bits(nope * np.repeat(scales, TILE, axis=-1)))
        key = np.concatenate((value, rope), axis=-1)
        logits = (query[row] @ key.T) * np.float32(scale_value)
        maximum = logits.max(axis=-1, keepdims=True)
        weights = np.exp(logits - maximum)
        total = weights.sum(axis=-1, keepdims=True)
        attention[row] = bf16_bits((weights / total) @ value)
        max_values[0, row] = maximum[:, 0]
        sums[0, row] = total[:, 0]
    return dict(zip(OUTPUTS, (attention, max_values, sums), strict=True))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def generate(directory):
    directory.mkdir(parents=True)
    cache = build_cache(directory / KV_FILE)
    page_seed = SEED + 1
    rng = np.random.Generator(np.random.PCG64(page_seed))
    block_order = rng.permutation(PAGES).astype(np.int32)
    files = [KV_FILE]
    for name, (tokens, batch, _) in CASES.items():
        inputs = build_inputs(tokens, batch, block_order)
        fixture_checks(name, inputs)
        outputs = golden(inputs, cache, ATTRS["scale_value"])
        filename = f"{name}.npz"
        np.savez_compressed(directory / filename, **inputs, **outputs)
        files.append(filename)
        print(f"{name}: generated input tensors and three golden outputs", flush=True)
    manifest = {
        "operator": "KvQuantSparseFlashAttentionVllm",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "rng": "NumPy PCG64",
        "cache_seed": SEED,
        "page_seed": page_seed,
        "attrs": ATTRS,
        "cases": {name: describe_case(name) for name in CASES},
        "kv": {"shape": KV_SHAPE, "dtype": "float8_e4m3fn", "storage_dtype": "uint8", "file": KV_FILE},
        "tensor_dtypes": TENSOR_DTYPES,
        "key_and_value_share_kv": True,
        "key_dequant_scale": None,
        "value_dequant_scale": None,
        "bf16_storage_dtype": "uint16",
        "sha256": {name: sha256(directory / name) for name in files},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_case(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as fixture:
        arrays = {key: fixture[key] for key in (*INPUTS, *OUTPUTS)}
    fixture_checks(name, arrays)
    return arrays


def open_fixtures(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    attrs = manifest["attrs"]
    if attrs != ATTRS:
        raise ValueError("fixture attributes differ from the tested QSFA configuration")
    cache = np.load(directory / KV_FILE, mmap_mode="c", allow_pickle=False)
    if cache.shape != KV_SHAPE or cache.dtype != np.uint8:
        raise ValueError(f"invalid packed KV: {cache.shape}, {cache.dtype}")
    return manifest, cache


def verify(directory):
    manifest, cache = open_fixtures(directory)
    for filename in (KV_FILE, *(f"{name}.npz" for name in CASES)):
        if sha256(directory / filename) != manifest["sha256"][filename]:
            raise ValueError(f"SHA-256 mismatch: {filename}")
    for name in CASES:
        arrays = load_case(directory, name)
        expected = golden(arrays, cache, manifest["attrs"]["scale_value"])
        np.testing.assert_allclose(
            bf16_float(expected["attention_out"]), bf16_float(arrays["attention_out"]), atol=3e-4, rtol=0
        )
        for key in ("softmax_max", "softmax_sum"):
            np.testing.assert_allclose(expected[key], arrays[key], atol=2e-6, rtol=2e-6)
        print(f"{name}: tensor signatures, fixture hashes and CPU golden verified", flush=True)


def load_cann_v2(torch_npu, source_root):
    from torch.utils.cpp_extension import load

    common = source_root / "torch_extension" / "cann_ops_transformer" / "common"
    if not (common / "aclnn_common.h").is_file():
        raise FileNotFoundError(f"Set --cann-ops-source to the ops-transformer 9.3.0 checkout: {common}")
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    if not ascend_home:
        raise RuntimeError("Source the CANN environment to set ASCEND_HOME_PATH before comparing V2.")
    toolkit = Path(ascend_home).resolve()
    npu_package = Path(torch_npu.__file__).resolve().parent
    npu_inc = npu_package / "include"
    sources = Path(__file__).resolve().with_name("cann_qsfa_v2_no_sink.cpp")
    return load(
        name="qsfa_a5_compare_cann_v2_no_sink",
        sources=[str(sources)],
        extra_include_paths=[
            str(toolkit / "include"),
            str(toolkit / "include" / "aclnnop"),
            str(npu_inc),
            str(npu_inc / "third_party" / "hccl" / "inc"),
            str(npu_inc / "third_party" / "acl" / "inc"),
            str(npu_inc / "third_party" / "op-plugin"),
            str(common),
        ],
        extra_ldflags=[f"-L{toolkit / 'lib64'}", "-lascendcl", f"-L{npu_package / 'lib'}", "-ltorch_npu", "-ldl"],
    )


def collect_outputs(torch, result, arrays, output_names):
    actual = {}
    for key, output in zip(output_names, result, strict=True):
        dtype = torch.bfloat16 if key == "attention_out" else torch.float32
        if output.dtype != dtype or tuple(output.shape) != arrays[key].shape:
            raise ValueError(f"{key}: unexpected shape or dtype: {output.shape}, {output.dtype}")
        cpu = output.cpu().contiguous()
        actual[key] = cpu.view(torch.int16).numpy().view(np.uint16) if key == "attention_out" else cpu.numpy()
    return actual


def compare_outputs(label, actual, reference, full_rows):
    got = dict(actual)
    expected = {key: reference[key] for key in got}
    got["attention_out"] = bf16_float(got["attention_out"])
    expected["attention_out"] = bf16_float(expected["attention_out"])
    if "softmax_sum" in got:
        with np.errstate(divide="ignore", invalid="ignore"):
            for outputs in (got, expected):
                outputs["softmax_lse"] = outputs["softmax_max"] + np.log(outputs["softmax_sum"])

    passed = True
    for key, output in got.items():
        atol, rtol = TOLERANCES[key]
        bad = ~np.isclose(output, expected[key], atol=atol, rtol=rtol)
        row_bad = np.moveaxis(bad, 0 if key == "attention_out" else 1, 0).reshape(len(full_rows), -1).any(axis=1)
        passed &= not row_bad.any()
        status = "FAIL" if row_bad.any() else "PASS"
        with np.errstate(invalid="ignore"):
            max_error = np.max(np.abs(output - expected[key]))
        detail = f"failed_rows(full/padded)={np.count_nonzero(row_bad & full_rows)}/{np.count_nonzero(row_bad & ~full_rows)}"
        print(f"{label}/{key}: {status}, max_abs_err={max_error:.6g}, {detail}", flush=True)
    return passed


def run_npu(directory, names, device_id, actual_dir, cann_backend=None, cann_ops_source=None):
    import torch
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env

    device = f"npu:{device_id}"
    bootstrap_custom_op_env()
    torch.npu.set_device(device)
    import_module("vllm_ascend.vllm_ascend_C")
    op = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
    manifest, packed = open_fixtures(directory)
    attrs = manifest["attrs"]
    cache = torch.from_numpy(packed).view(torch.float8_e4m3fn).to(device)
    cann_v2 = load_cann_v2(torch_npu, cann_ops_source) if cann_backend == "v2" else None
    passed = True

    with torch.inference_mode():
        for name in names:
            arrays = load_case(directory, name)
            inputs = {key: torch.from_numpy(arrays[key]).to(device) for key in INPUTS if key != "query"}
            inputs["query"] = torch.from_numpy(arrays["query"].view(np.int16)).view(torch.bfloat16).to(device)
            inputs["key"] = inputs["value"] = cache
            full_rows = np.all(arrays["sparse_indices"][:, 0] >= 0, axis=1)
            result = op(**inputs, **attrs)
            torch.npu.synchronize()
            actual = collect_outputs(torch, result, arrays, OUTPUTS)
            if actual_dir:
                actual_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(actual_dir / f"{name}_actual.npz", **actual)
            passed &= compare_outputs(f"{name}/vllm_vs_cpu", actual, arrays, full_rows)
            if cann_backend is None:
                continue

            print(f"{name}/cann_{cann_backend}: running with the same NPU input tensors", flush=True)
            if cann_v2 is not None:
                result = cann_v2.run(*(inputs[key] for key in NPU_INPUTS), *(attrs[key] for key in ATTRS))
                output_names = OUTPUTS
            else:
                v1_attrs = {key: value for key, value in attrs.items() if key != "return_softmax_lse"}
                result = (torch_npu.npu_kv_quant_sparse_flash_attention(**inputs, **v1_attrs),)
                output_names = OUTPUTS[:1]
            torch.npu.synchronize()
            cann_actual = collect_outputs(torch, result, arrays, output_names)
            if actual_dir:
                np.savez_compressed(actual_dir / f"{name}_cann_{cann_backend}_actual.npz", **cann_actual)
            passed &= compare_outputs(f"{name}/cann_{cann_backend}_vs_cpu", cann_actual, arrays, full_rows)
            passed &= compare_outputs(f"{name}/cann_{cann_backend}_vs_vllm", cann_actual, actual, full_rows)

    if not passed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify", "run", "compare"))
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parent / "fixtures")
    parser.add_argument("--case", choices=CASES, help="select one case for run or compare")
    parser.add_argument("--device", type=int, default=0, help="visible NPU device index")
    parser.add_argument("--save-actual", type=Path, help="directory for measured NPU outputs")
    parser.add_argument("--cann", choices=("v1", "v2"), default="v2", help="CANN variant for compare")
    parser.add_argument(
        "--cann-ops-source",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "ops-transformer",
        help="ops-transformer 9.3.0 source root for the V2 ACLNN bridge",
    )
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.fixtures)
    elif args.action == "verify":
        verify(args.fixtures)
    else:
        run_npu(
            args.fixtures,
            (args.case,) if args.case else CASES,
            args.device,
            args.save_actual,
            cann_backend=args.cann if args.action == "compare" else None,
            cann_ops_source=args.cann_ops_source.resolve(),
        )


if __name__ == "__main__":
    main()
