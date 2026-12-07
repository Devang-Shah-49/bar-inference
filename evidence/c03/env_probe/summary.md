# C03 vLLM environment probe

| Item | Value |
|---|---|
| GPU | Tesla T4 (cc 7.5) |
| vLLM / torch / transformers | 0.34.0 / 2.14.0+cu130 / 5.22.2 |
| Python / platform | 3.13.16 / Linux-6.6.159+-x86_64-with-glibc2.39 |
| Tolerance | 0.0001 absolute on the last hidden state |

## Installed vLLM options

- Backend names (vllm.platforms.interface.AttentionBackendEnum): ['FLASH_ATTN', 'FLASH_ATTN_DIFFKV', 'TRITON_ATTN', 'TRITON_ATTN_DIFFKV', 'TRITON_FLASH_ATTN', 'ROCM_ATTN', 'ROCM_SEGMENTED_ATTN', 'ROCM_AITER_MLA', 'ROCM_AITER_TRITON_MLA', 'ROCM_AITER_FA', 'ROCM_AITER_MLA_SPARSE', 'XPU_MLA_SPARSE', 'TORCH_SDPA', 'FLASHINFER', 'FLASHINFER_TS', 'TRITON_FLASHINFER', 'FLASHINFER_MLA', 'TOKENSPEED_MLA', 'FLASHINFER_MLA_SPARSE', 'FLASHINFER_MLA_SPARSE_SM120', 'FLASHINFER_MLA_SPARSE_SM90', 'TRITON_MLA', 'CUTLASS_MLA', 'FLASHMLA', 'FLASHMLA_SPARSE', 'FLASHMLA_SPARSE_DSV4', 'FLASHINFER_MLA_SPARSE_DSV4', 'ROCM_FLASHMLA_SPARSE_DSV4', 'FLASHMLA_SPARSE_DSV41', 'FLASHINFER_MLA_SPARSE_DSV41', 'ROCM_FLASHMLA_SPARSE_DSV41', 'FLASHMLA_MEGA_ATTN_DSV41', 'B12X', 'FLASH_ATTN_MLA', 'FLASH_ATTN_MLA_SPARSE', 'FLASH_ATTN_MLA_SPARSE_FA4', 'MINIMAX_M3_SPARSE', 'CUTLASS_MSA', 'TRITON_MSA', 'STEP5_DSA', 'KIMI_K3_KV_BALANCED_MLA', 'NO_ATTENTION', 'FLEX_ATTENTION', 'HPC_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'CPU_ATTN', 'CPU_MLA', 'AMX_MLA', 'TURBOQUANT', 'ROCM_OCTAVE', 'ULTRAQUANT', 'CUSTOM']
- Engine args present: {'enable_prompt_embeds': True, 'logprobs_mode': True, 'skip_tokenizer_init': True, 'max_logprobs': True, 'enable_prefix_caching': True, 'attention_backend': True, 'attention_config': True, 'override_pooler_config': False, 'pooler_config': True, 'runner': True, 'task': False}
- ModelRegistry.register_model: True
- `v1/attention/backends/flex_attention.py`: 116 mask-related lines

## FlexAttention, B04 timestep-window mask (PyTorch only)

- eager: 4.76837158203125e-07 (passed=True)
- compiled: 1.7881393432617188e-07 (passed=True)

## vLLM runs

| Run | Status | Backend in log | Startup s | Max diff | Passed | Error |
|---|---|---|---:|---:|---|---|
| b04_fp32/default | ok | (EngineCore pid=4857) INFO 12-07 04:36:45 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.7 | 1.67e-06 | True |  |
| b04_fp32/FLEX_ATTENTION | ok | (EngineCore pid=5092) INFO 12-07 04:37:23 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.13 | 1.67e-06 | True |  |
| b04_fp32/TRITON_ATTN | ok | (EngineCore pid=5326) INFO 12-07 04:38:01 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 16.63 | 1.67e-06 | True |  |
| b04_fp32/TORCH_SDPA | ok | (EngineCore pid=5558) INFO 12-07 04:38:38 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.14 | 1.67e-06 | True |  |
| b04_fp32/XFORMERS | ok | (EngineCore pid=5801) INFO 12-07 04:39:17 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.68 | 1.67e-06 | True |  |
| b04_fp32/FLASH_ATTN | ok | (EngineCore pid=6040) INFO 12-07 04:39:56 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.21 | 1.67e-06 | True |  |
| hd64_fp32/default | ok | (EngineCore pid=6280) INFO 12-07 04:40:35 [cuda.py:549] Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN', 'FLEX_ATTENTION']. | 32.82 | 2.15e-06 | True |  |
| b04_fp16/default | ok | (EngineCore pid=6600) INFO 12-07 04:41:29 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 26.25 | 2.65e-03 | False |  |
| b04_fp32/default+prefix_cache | ok | (EngineCore pid=6901) INFO 12-07 04:42:22 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 17.15 | 7.15e-07 | True |  |
| b04_fp32/default+cudagraph | ok | (EngineCore pid=7135) INFO 12-07 04:42:59 [cuda.py:549] Using FLEX_ATTENTION attention backend out of potential backends: ['FLEX_ATTENTION']. | 54.9 | 1.67e-06 | True |  |

Logs and full results: `logs/`, `results.json`.
