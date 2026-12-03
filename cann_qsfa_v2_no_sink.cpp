#include <limits>
#include <optional>
#include <string>
#include <tuple>

#include <torch/extension.h>

#include "aclnn_common.h"

namespace {

std::tuple<at::Tensor, at::Tensor, at::Tensor> run_qsfa_v2(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& sparse_indices, const at::Tensor& block_table,
    const at::Tensor& query_lengths, const at::Tensor& kv_lengths,
    double scale_value, int64_t key_quant_mode, int64_t value_quant_mode,
    int64_t sparse_block_size, const std::string& layout_query, const std::string& layout_kv,
    int64_t sparse_mode, int64_t attention_mode, int64_t quant_scale_repo_mode,
    int64_t tile_size, int64_t rope_head_dim, bool return_softmax_lse)
{
    TORCH_CHECK(layout_query == "TND" && layout_kv == "PA_BSND",
                "This comparison uses TND query and PA_BSND KV.");
    TORCH_CHECK(return_softmax_lse, "This comparison requires both softmax statistics.");
    const int64_t kv_heads = key.size(2);
    const int64_t heads_per_group = query.size(1) / kv_heads;
    const auto fp32_options = query.options().dtype(at::kFloat);
    const auto out = at::empty({query.size(0), query.size(1), query.size(2) - rope_head_dim}, query.options());
    const auto max = at::full({kv_heads, query.size(0), heads_per_group},
                              -std::numeric_limits<float>::infinity(), fp32_options);
    const auto sum = at::zeros({kv_heads, query.size(0), heads_per_group}, fp32_options);

    // The CANN helper converts this optional tensor to a null aclTensor pointer.
    const c10::optional<at::Tensor> unset;
    constexpr auto no_window = std::numeric_limits<int64_t>::max();
    ACLNN_CMD(aclnnKvQuantSparseFlashAttentionV2,
              query, key, value, sparse_indices, unset, unset, block_table, query_lengths, kv_lengths,
              unset, scale_value, key_quant_mode, value_quant_mode, sparse_block_size, layout_query.c_str(),
              layout_kv.c_str(), sparse_mode, no_window, no_window, attention_mode, quant_scale_repo_mode,
              tile_size, rope_head_dim, return_softmax_lse, out, max, sum);
    return {out, max, sum};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("run", &run_qsfa_v2, "Call CANN QSFA V2 with a null sink");
}
