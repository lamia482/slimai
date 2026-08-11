# Hierarchical MIL Explain ONNX Export

## 制品

| 文件 | 输入 | 输出 |
|------|------|------|
| `patch_encoder.onnx` | `[N,3,H,W]` | `[N,K]` |
| `slide_encoder.onnx` | `[N,K]` | 14 bag 输出（hier_v3） |
| `slide_encoder_explain.onnx` | `[N,K]` | patch 级概率与 saliency |

## explain 输出

- `attention_weights` `[N]`
- `patch_primary_softmax` `[N,4]`
- `patch_marginal_softmax` `[N,G]`
- `patch_conditional_softmax` `[N,G]`
- `patch_marginal_saliency` `[N,G]`
- `patch_conditional_saliency` `[N,G]`

## 校验

- V2: slide_encoder PT vs ORT
- V2b: slide_encoder_explain PT vs ORT

## 部署

生产链：`patch_encoder` → `slide_encoder` + `slide_encoder_explain`（双 ORT，共享 embedding）。
