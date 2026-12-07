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

## DCP 尾部 `-1` 在 A5 和 A2/A3 上的差异

在保留本地 KV 的 DCP 路径中，每个 rank 只计算属于自己的候选。每行的有效索引排在前面，其余位置填 `-1`。本测试的物理宽度固定为 2048，CPU golden 只用有效前缀计算 attention 和 softmax 分母。

| 平台和实现 | 如何确定计算长度 | 验证范围 |
| --- | --- | --- |
| A5，CANN 原生 V1 / V2（arch35） | 两个版本共用 A5 内核。`sparse_mode=0` 时，KV 搬运遇到 `-1` 停止，但 S2 主循环仍按 `min(实际 KV 长度, 索引宽度)` 调度。在本例中，128 个有效候选仍按 16 个 128-token 块计算。 | Ascend 950DT 卡 3，CANN `9.3.0.P257`，FP8 KV。尾部填充同时影响精度和时延。 |
| A5，vLLM Ascend 自定义算子 | 找到每行第一个 `-1`，Cube 和 Vector 都按有效长度计算。128 个有效候选只调度 1 个块。 | 同卡同输入，vLLM Ascend `0.19.1rc2.dev4147+g50d1866ba`。两组用例的六档有效数均通过 CPU golden。 |
| A2 / A3，CANN 原生 V1 / V2（arch22） | INT8 路径在满足单个完整 query 行、`sparse_block_size=1`、单 KV head 等条件时，根据有效前缀裁剪 S2。全有效行可直接返回，有填充时二分查找首个 `-1`，全空行单独处理。 | 已核对上游源码和 DCP 空行、尾部填充回归用例。本仓库的实机数据来自 A5。 |

对 `t120_b30` 和 `t128_b32` 分别设置 128、256、512、1024、1536、2048 个有效候选。保留宽度 2048 时，**10 个带填充的组合中，全部 1,240 个 query 行在 CANN V1 和 V2 上都出现 attention 超差**。满 2048 的两组均通过。保持 Q、KV、页表和有效索引相同，只裁掉尾部 `-1`，两个版本在 12 组中均通过各自输出的精度校验。

把 Q 置零后，每个有效候选对分母的贡献都是 `exp(0)=1`。128 个有效候选、尾部填至 2048 时，无 sink 的 CANN V2 返回 `softmax_sum=2048`，裁到相同的 128 个索引后返回 `128`。V1 的精度校验使用其唯一输出 attention。

在 `t120_b30` 上，128 个有效候选时 vLLM、CANN V1、CANN V2 的 ACLGraph 单算子时延分别为 78.26、341.77、343.77 µs。满 2048 时分别为 416.03、414.64、413.16 µs。计时仅覆盖算子回放。

上游源码核对版本为 `15f69c575`。[A5 的 S2 上界](https://atomgit.com/cann/ops-transformer/blob/15f69c575d8827b60fd1b7181f1476c077c84546/attention/kv_quant_sparse_flash_attention/op_kernel/arch35/kv_quant_sparse_flash_attention_kvcache.h#L245) · [A2/A3 的有效长度裁剪](https://atomgit.com/cann/ops-transformer/blob/15f69c575d8827b60fd1b7181f1476c077c84546/attention/kv_quant_sparse_flash_attention/op_kernel/arch22/kv_quant_sparse_flash_attention_kernel_mla.h#L457) · [A2/A3 的 DCP 回归用例](https://atomgit.com/cann/ops-transformer/blob/15f69c575d8827b60fd1b7181f1476c077c84546/attention/kv_quant_sparse_flash_attention_v2/tests/pytest/test_kv_quant_sparse_flash_attention_v2_dcp.py#L230)

使用前面的 `compare` 命令可复现原始夹具中满行与填充行的精度差异。生成夹具后，可以运行以下命令，分别测量原始混合有效数和每行补满 2048 两种输入分布的 ACLGraph 时延。

```bash
python bench_aclgraph.py --fixtures fixtures_regenerated --device 0 \
  --cann-ops-source ../ops-transformer --output actual/aclgraph.json
```

## A3 INT8 同输入对比

`bench_a3_dcp.py` 按 `128k_bs32-a3` 的 rank 0 `kernel_details.csv` 中 578 条 QSFA 记录的统一输入规格构造张量。BF16 Query 为 `[32,96,576]`，INT8 key 和 value 均为 `[3396,128,1,656]`。INT32 页表为 `[8,102]`，两个实际长度张量均为 `[8]`，两个独立的反量化 scale 输入留空。

五组用例的 INT32 `sparse_indices` 均为 `[32,1,2048]`。每行分别保留 128、256、512、1024 或 2048 个有效候选，尾部位置填 `-1`。候选索引及长度值由脚本合成。脚本校验 CPU golden，并输出 ACLGraph 回放中位数。CANN V1 与 vLLM 的仅 attention 调用配对，CANN V2 与 vLLM 的带统计调用配对。

在 A3 环境从本目录执行，`vendor` 路径指向最新 vLLM Ascend 自定义包中带 `op_api/lib/libcust_opapi.so` 的目录。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python bench_a3_dcp.py /path/to/vendor
```

脚本默认从同级 `ops-transformer` 目录编译 CANN V2 的空 sink 桥接层。如果源码在其他目录，用 `--cann-ops-source` 指定。

## 重新生成

Git 仓库保留生成脚本和夹具清单。从 GitHub 克隆后，在新目录生成实际张量，再用同一目录运行校验或对比。

```bash
OPENBLAS_NUM_THREADS=2 python qsfa_a5_st.py generate --fixtures fixtures_regenerated
python qsfa_a5_st.py verify --fixtures fixtures_regenerated
python qsfa_a5_st.py compare --fixtures fixtures_regenerated --cann v2 --device 0
```
