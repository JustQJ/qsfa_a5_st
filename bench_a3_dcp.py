"""Compare a selected vLLM Ascend QSFA build with CANN V1/V2 on A3."""

import argparse
import os
from importlib import import_module
from pathlib import Path

import numpy as np

import qsfa_a5_st as st


BATCH, QUERY_PER_REQUEST, HEADS = 8, 4, 96
PAGES, PAGE_SIZE, TABLE_WIDTH, TOPK = 3396, 128, 102, 2048
NOPE, ROPE, TILE = 512, 64, 128
ROW_BYTES = NOPE + 2 * ROPE + 4 * (NOPE // TILE)
SEED = 20261207
VALID_COUNTS = (128, 256, 512, 1024, TOPK)


def make_fixture(torch):
    generator = torch.Generator().manual_seed(SEED)
    packed = torch.empty((PAGES, PAGE_SIZE, 1, ROW_BYTES), dtype=torch.int8)
    for start in range(0, PAGES, 64):
        chunk = packed[start:start + 64]
        shape = chunk.shape[:-1]
        chunk[..., :NOPE] = torch.randint(-8, 9, (*shape, NOPE), generator=generator, dtype=torch.int8)
        rope = (torch.randn((*shape, ROPE), generator=generator) * 0.5).to(torch.bfloat16)
        scales = torch.rand((*shape, NOPE // TILE), generator=generator) * 0.07 + 0.03
        chunk[..., NOPE:NOPE + 2 * ROPE] = rope.view(torch.int8)
        chunk[..., NOPE + 2 * ROPE:] = scales.view(torch.int8)

    rng = np.random.default_rng(SEED + QUERY_PER_REQUEST)
    tokens = BATCH * QUERY_PER_REQUEST
    lengths = (12821 + (37 * np.arange(BATCH)) % 205).astype(np.int32)
    table = rng.permutation(PAGES)[:BATCH * TABLE_WIDTH].astype(np.int32).reshape(BATCH, TABLE_WIDTH)
    query = st.bf16_bits(rng.standard_normal((tokens, HEADS, NOPE + ROPE), dtype=np.float32) * 0.75)
    candidates = np.empty((tokens, 1, TOPK), dtype=np.int32)
    for row in range(tokens):
        candidates[row, 0] = rng.choice(lengths[row // QUERY_PER_REQUEST], TOPK, replace=False)
    q_lengths = np.arange(1, BATCH + 1, dtype=np.int32) * QUERY_PER_REQUEST
    return packed, query, table, q_lengths, lengths, candidates


def golden(cache, query_bits, table, candidates):
    query = st.bf16_float(query_bits)
    attention = np.empty((len(query), HEADS, NOPE), dtype=np.uint16)
    maxima = np.empty((1, len(query), HEADS), dtype=np.float32)
    sums = np.empty_like(maxima)
    for row, ids in enumerate(candidates[:, 0]):
        blocks = table[row // QUERY_PER_REQUEST, ids // PAGE_SIZE]
        packed = cache[blocks, ids % PAGE_SIZE, 0]
        rope = st.bf16_float(packed[:, NOPE:NOPE + 2 * ROPE].copy().view(np.uint16))
        scales = packed[:, NOPE + 2 * ROPE:].copy().view(np.float32)
        value = st.bf16_float(st.bf16_bits(packed[:, :NOPE] * np.repeat(scales, TILE, axis=-1)))
        key = np.concatenate((value, rope), axis=-1)
        logits = (query[row] @ key.T) * np.float32(st.ATTRS["scale_value"])
        maximum = logits.max(axis=-1, keepdims=True)
        weights = np.exp(logits - maximum)
        total = weights.sum(axis=-1, keepdims=True)
        attention[row] = st.bf16_bits((weights / total) @ value)
        maxima[0, row] = maximum[:, 0]
        sums[0, row] = total[:, 0]
    return dict(zip(st.OUTPUTS, (attention, maxima, sums), strict=True))


def check_precision(torch, calls, expected):
    for name, call in calls.items():
        result = call()
        keys = st.OUTPUTS[:1] if name in ("vllm_attn", "cann_v1") else st.OUTPUTS
        for key, actual in st.collect_outputs(torch, result, expected, keys).items():
            reference = expected[key]
            if key == "attention_out":
                actual, reference = st.bf16_float(actual), st.bf16_float(reference)
            atol, rtol = st.TOLERANCES[key]
            np.testing.assert_allclose(
                actual, reference, atol=atol, rtol=rtol, equal_nan=False, err_msg=f"{name}/{key}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path, help="vendor directory of the new vLLM Ascend A3 QSFA package")
    parser.add_argument(
        "--cann-ops-source", type=Path, default=Path(__file__).resolve().parent.parent / "ops-transformer",
        help="ops-transformer checkout for the V2 bridge, defaults to the sibling directory",
    )
    args = parser.parse_args()
    vendor = args.vendor.resolve()
    opapi = (vendor / "op_api/lib/libcust_opapi.so").resolve(strict=True)
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)

    import torch
    import torch_npu
    from bench_aclgraph import capture_and_measure

    if torch.npu.device_count() != 1:
        raise RuntimeError("Select one free A3 device with ASCEND_RT_VISIBLE_DEVICES.")
    torch.npu.set_device(0)
    import_module("vllm_ascend.vllm_ascend_C")
    vllm = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
    cann_v1 = torch_npu.npu_kv_quant_sparse_flash_attention
    attrs = st.ATTRS
    no_stats = {**attrs, "return_softmax_lse": False}
    v1_attrs = {key: value for key, value in attrs.items() if key != "return_softmax_lse"}

    with torch.inference_mode():
        cache, query, table, q_lengths, kv_lengths, full = make_fixture(torch)
        # key 和 value 共用同一份 INT8 分页 KV，形状均为 [3396, 128, 1, 656]。
        kv = cache.npu()
        inputs = dict(
            # BF16 Query 为 [32, 96, 576]，对应 8 个请求，每个请求 4 个 Query token。
            query=torch.from_numpy(query.view(np.int16)).view(torch.bfloat16).npu(),
            key=kv,
            value=kv,
            # INT32 页表为 [8, 102]，Query 累计长度和 KV 实际长度均为 INT32 [8]。
            block_table=torch.from_numpy(table).npu(),
            actual_seq_lengths_query=torch.from_numpy(q_lengths).npu(),
            # 8 个请求的本地 KV 长度依次为 [12821, 12858, 12895, 12932, 12969, 13006, 12838, 12875] 个 token。
            actual_seq_lengths_kv=torch.from_numpy(kv_lengths).npu(),
        )
        # 先用满 2048 个候选的输入触发 vLLM 算子库加载。
        inputs["sparse_indices"] = torch.from_numpy(full).npu()
        vllm(**inputs, **attrs)
        torch.npu.synchronize()
        if str(opapi) not in Path("/proc/self/maps").read_text():
            raise RuntimeError(f"The selected vLLM op API library was not loaded: {opapi}")
        cann_v2 = st.load_cann_v2(torch_npu, args.cann_ops_source.resolve())
        print(f"{torch.npu.get_device_name(0)} | vLLM vendor: {vendor}", flush=True)
        for valid in VALID_COUNTS:
            # 五组用例的 INT32 sparse_indices 均为 [32, 1, 2048]。
            # 每行保留前 valid 个候选，尾部 2048 - valid 个位置填 -1。
            indices = full.copy()
            indices[..., valid:] = -1
            inputs["sparse_indices"] = torch.from_numpy(indices).npu()
            # CPU golden 只取有效前缀 [32, 1, valid] 计算参考值。
            expected = golden(cache.numpy(), query, table, full[..., :valid])
            # attention_out 为 BF16 [32, 96, 512]，两路 softmax 统计各为 FP32 [1, 32, 96]。
            calls = {
                # vLLM 关闭统计输出，取 attention_out 放在单元素元组中。
                "vllm_attn": lambda: vllm(**inputs, **no_stats)[:1],
                # CANN V1 只返回 attention_out，包成单元素元组后与 vllm_attn 配对。
                "cann_v1": lambda: (cann_v1(**inputs, **v1_attrs),),
                # vLLM 开启统计输出，返回 attention_out、softmax_max 和 softmax_sum。
                "vllm_stats": lambda: vllm(**inputs, **attrs),
                # CANN V2 通过空 sink 桥接层返回同样的三路输出，与 vllm_stats 配对。
                "cann_v2": lambda: cann_v2.run(*(inputs[key] for key in st.NPU_INPUTS), *(attrs[key] for key in st.ATTRS)),
            }
            check_precision(torch, calls, expected)
            times = {}
            for pair in (("vllm_attn", "cann_v1"), ("vllm_stats", "cann_v2")):
                pair_calls = {name: calls[name] for name in pair}
                times.update(capture_and_measure(pair_calls, expected, rounds=8, replays=64, warmup=15))
            medians = " | ".join(f"{name}={result['median_us']:.2f} us" for name, result in times.items())
            print(f"valid={valid:4d} width={indices.shape[-1]:4d} | {medians} | PASS", flush=True)


if __name__ == "__main__":
    main()
