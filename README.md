# kv-cache-ja

How much KV-cache memory does Japanese text cost, and does LLM-jp's tokenizer change the picture?

This repository holds the first measurement for a planned study of **training-free KV-cache compression on Japanese long-context tasks with LLM-jp-4**, evaluated on NII's [llm-jp-longbench](https://huggingface.co/llm-jp).

## Pilot result (December 2026)

| Model | Japanese tokens ÷ English tokens (same content) | Japanese chars/token on long documents | KV cache per token (bf16) | KV cache per 100k Japanese chars |
|---|---|---|---|---|
| **LLM-jp-4 8B** (tokenizer v4) | **0.93×** | **1.82** | 128 KiB | **6.7 GiB** |
| LLM-jp-4 32B-A3B (tokenizer v4) | 0.93× | 1.82 | 64 KiB | 3.4 GiB |
| LLM-jp-3 1.8B (tokenizer v3) | 0.98× | 1.88 | 192 KiB | 9.8 GiB |
| Qwen3-1.7B | 1.45× | 1.35 | 112 KiB | 7.9 GiB |
| Llama-3.1-Swallow-8B (Llama-3 tokenizer) | 1.52× | 1.43 | 128 KiB | 8.5 GiB |
| gpt-oss-20b | 1.70× | 1.36 | 24 KiB* | 1.7 GiB* |

\* gpt-oss-20b uses sliding-window attention in 12 of its 24 layers; only the 12 full-attention layers are counted, because the sliding-window layers' cache stays bounded.

**Findings**

1. **LLM-jp's tokenizers remove the Japanese "token tax".** For the same news content, LLM-jp-4 needs 0.93× as many tokens for Japanese as for English. Qwen3, Llama-3 and gpt-oss need 45–70% more.
2. **The memory cost remains, and it comes from the architecture.** LLM-jp-4 8B still needs about 6.7 GiB of bf16 KV cache for a 100,000-character Japanese document. That is 2× the 32B-A3B MoE model (4 KV heads) and about 4× gpt-oss-20b. This makes LLM-jp-4 8B a clear target for KV-cache compression.

Full numbers: [`results/token_tax.csv`](results/token_tax.csv).

## Method

- **Parallel text:** NTREX-128 test set ([mteb/NTREX](https://huggingface.co/datasets/mteb/NTREX)), 1,997 English–Japanese sentence pairs. Token tax = Japanese tokens ÷ English tokens.
- **Long Japanese documents:** 100 contexts sampled (seed 0) from llm-jp-longbench JEMHop ([llm-jp/llm-jp-longbench-JEMHop](https://huggingface.co/datasets/llm-jp/llm-jp-longbench-JEMHop)).
- **KV bytes per token** from each model's `config.json`: 2 (K and V) × growing attention layers × KV heads × head dimension × 2 bytes (bf16).
- Tokens are counted without special tokens. Only tokenizers and configs are downloaded, not model weights, so this runs on a CPU.

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe token_tax.py          # full run, a few minutes
.venv\Scripts\python.exe token_tax.py --quick  # smoke test
```

LLM-jp-4 ships its own tokenizer class, so it is loaded with `trust_remote_code=True` from the official `llm-jp` repositories.

## Limitations

- NTREX is translated news. Other domains may tokenize differently.
- These are cache sizes from model configs, not measured GPU memory, and they exclude framework overhead.
- No compression has been run yet. That is the next step.

## Next

Evaluate training-free KV-cache compression (for example StreamingLLM, SnapKV, Expected Attention and KV quantization, via NVIDIA kvpress) on LLM-jp-4 with llm-jp-longbench at 8K–64K context.

Author: Rahul Narendra Sharma
