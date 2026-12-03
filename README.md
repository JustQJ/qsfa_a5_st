# KvQuantSparseFlashAttentionVllm 单算子测试

用例形状来自 2026-11-17 的 A5 rank 0 `128k_bs128_1792_tpot30` profiling。脚本直接调用 vLLM Ascend 的 `torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm`。

| 用例 | Profiling 条数 | `query` | `block_table` | `attention_out` | `softmax_max` 与 `softmax_sum` |
| --- | ---: | --- | --- | --- | --- |
| `t120_b30` | 336 | `[120,96,576]` | `[30,144]` | `[120,96,512]` | `[1,120,96]` |
| `t128_b32` | 288 | `[128,96,576]` | `[32,144]` | `[128,96,512]` | `[1,128,96]` |

两个用例共用 `[5904,128,1,656]` 的分页 KV。`key` 和 `value` 传入同一张量。每行由 512 字节 E4M3FN、64 个 BF16 尾部元素和 4 个 FP32 scale 组成，独立的 `key_dequant_scale` 和 `value_dequant_scale` 使用 `None`。

CSV 提供形状和类型。用例以固定种子生成数值和分页映射，给每条请求分配 4 个 Query token，使用 18049 至 18382 的合成 KV 长度。每行 `sparse_indices` 的物理宽度为 2048，有效索引数在 1025、1537、1793、2048 之间轮换，尾部填 `-1`。`scale_value = 1 / sqrt(576)`，采用 DCP 本地候选调用的 `sparse_mode=0` 和 `return_softmax_lse=True`。

## 文件

| 文件 | 内容 |
| --- | --- |
| `fixtures/kv_packed.npy` | 完整 KV 字节，约 473 MiB，加载后按位解释为 `float8_e4m3fn` |
| `fixtures/t120_b30.npz`、`fixtures/t128_b32.npz` | Query、索引、页表、两组长度和三路 CPU golden |
| `fixtures/manifest.json` | 固定种子、运行属性、张量规格和文件 SHA-256 |

NPZ 中 `query` 和 `attention_out` 的 `uint16` 保存 BF16 位模式，`softmax_max` 和 `softmax_sum` 保存 FP32 数值。CPU golden 按索引和页表从 KV 字节解包，将反量化的 NoPE 转为 BF16 后做 QK，使用稳定 softmax 计算三路输出。

## 运行

在本目录执行 CPU 校验，需要 Python 3.11+ 和 NumPy。

```bash
OPENBLAS_NUM_THREADS=2 python qsfa_a5_st.py verify
```

在装有 Torch、torch_npu 和支持该 FP8 自定义算子的 vLLM Ascend A5 环境执行。

```bash
python qsfa_a5_st.py run --device 0 --save-actual actual
```

传 `--case t120_b30` 或 `--case t128_b32` 可执行单个用例。runner 核对三路输出的形状、类型和精度，并额外比较 `softmax_max + log(softmax_sum)`。`actual` 目录保存设备输出。

## 与 CANN 同输入对比

`compare` 在同一进程中先调用 vLLM 算子，再调用 CANN。两个调用共享同一批 NPU 张量，包括 Query、packed KV、稀疏索引、页表和实际长度。测试保留 96 个 Query 头和用例的 `-1` 尾部，并分别报告满 2048 个候选的行和带填充的行出现误差的数量。

V2 对比 `attention_out`、`softmax_max`、`softmax_sum` 和由统计计算的 LSE，同时把两边结果与 CPU golden 对照。`cann_qsfa_v2_no_sink.cpp` 使用 CANN 原生 `aclnnKvQuantSparseFlashAttentionV2`，通过未设置的可选张量传入空 sink。

```bash
python qsfa_a5_st.py compare --cann v2 --device 0 --save-actual actual_v2
```

V2 需要 A5 环境已加载带该算子的 CANN 库，并通过 CANN 环境脚本设置 `ASCEND_HOME_PATH`。首次运行使用 C++ 编译器和 Ninja 编译桥接层。`ops-transformer` 默认取测试目录的同级目录，也可用 `--cann-ops-source /path/to/ops-transformer` 指向 `9.3.0` checkout。

V1 使用当前环境中 `torch_npu.npu_kv_quant_sparse_flash_attention` 暴露的 CANN 实现，对比 `attention_out`。

```bash
python qsfa_a5_st.py compare --cann v1 --device 0 --save-actual actual_v1
```

`--case` 可选择单组。比较超差时返回退出码 1，设备输出分别保存为 `<case>_actual.npz` 和 `<case>_cann_<version>_actual.npz`。

## 重新生成

Git 仓库保留生成脚本和夹具清单。从 GitHub 克隆后，在新目录生成实际张量，再用同一目录运行校验或对比。

```bash
OPENBLAS_NUM_THREADS=2 python qsfa_a5_st.py generate --fixtures fixtures_regenerated
python qsfa_a5_st.py verify --fixtures fixtures_regenerated
python qsfa_a5_st.py compare --fixtures fixtures_regenerated --cann v2 --device 0
```
