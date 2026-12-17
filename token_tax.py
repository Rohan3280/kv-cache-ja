"""
Token-tax pilot: how much KV-cache memory does Japanese text cost, model by model?

Runs on CPU only. No GPU and no Hugging Face login needed.
It downloads tokenizers, the models' config.json files (not their weights) and about 120 MB of text.

What it measures
  1. Characters per token, English vs Japanese, on the SAME content: NTREX-128, 1,997 parallel news sentences.
     token tax = Japanese tokens / English tokens for the same meaning (1.0 = no tax).
  2. Characters per token on LONG Japanese documents: the contexts of NII's own llm-jp-longbench (JEMHop).
  3. KV-cache bytes per token for each model, from its config.json:
        2 (K and V) x attention layers x KV heads x head_dim x 2 bytes (bf16)
  4. Steps 2 and 3 combined: KV-cache memory per 1,000 Japanese characters, and for a 100,000-character document.

Run from this folder:
    .venv\\Scripts\\python.exe token_tax.py           full run (a few minutes)
    .venv\\Scripts\\python.exe token_tax.py --quick   smoke test (1 model, a few texts)

Output: results/token_tax.csv plus a table printed at the end.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # hide "sequence longer than max length" warnings: we only count tokens

# (label, Hugging Face repo, needs trust_remote_code)
# trust_remote_code: LLM-jp-4 ships its own tokenizer class (llmjp4_tokenizer.py) in its official repo.
MODELS = [
    ("LLM-jp-4 8B (tokenizer v4)", "llm-jp/llm-jp-4-8b-instruct", True),
    ("LLM-jp-4 32B-A3B (tokenizer v4)", "llm-jp/llm-jp-4-32b-a3b-thinking", True),
    ("LLM-jp-3 1.8B (tokenizer v3)", "llm-jp/llm-jp-3-1.8b", False),
    ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", False),
    ("Llama-3.1-Swallow-8B (Llama-3 tokenizer)", "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5", False),
    ("gpt-oss-20b", "openai/gpt-oss-20b", False),
]

N_LONG_DOCS = 100  # how many llm-jp-longbench contexts to sample
SEED = 0


def load_parallel(quick):
    """NTREX-128 test set: the same 1,997 news sentences in English and Japanese."""
    path = hf_hub_download("mteb/NTREX", "test.parquet", repo_type="dataset")
    df = pd.read_parquet(path, columns=["eng_Latn", "jpn_Jpan"])
    if quick:
        df = df.head(20)
    return df["eng_Latn"].tolist(), df["jpn_Jpan"].tolist()


def load_long_japanese(quick):
    """Long Japanese contexts from NII's llm-jp-longbench (JEMHop), sampled with a fixed seed."""
    path = hf_hub_download("llm-jp/llm-jp-longbench-JEMHop", "jemhop_with_context.csv", repo_type="dataset")
    contexts = pd.read_csv(path, usecols=["context"])["context"].dropna().drop_duplicates().tolist()
    random.Random(SEED).shuffle(contexts)
    return contexts[: 2 if quick else N_LONG_DOCS]


def kv_bytes_per_token(repo):
    """KV-cache bytes added per token at long context, bf16, read from config.json."""
    cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text(encoding="utf-8"))
    cfg = cfg.get("text_config", cfg)
    layers = cfg["num_hidden_layers"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads") or q_heads
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // q_heads
    # Sliding-window layers keep a fixed-size cache, so only full-attention layers grow with context.
    layer_types = cfg.get("layer_types")
    growing = sum(t == "full_attention" for t in layer_types) if layer_types else layers
    note = f"{growing}/{layers} layers full attention" if growing != layers else ""
    return 2 * growing * kv_heads * head_dim * 2, note


def count(tok, texts):
    """Total characters and total tokens over a list of texts (no special tokens added)."""
    chars = sum(len(t) for t in texts)
    tokens = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return chars, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 model, a few texts")
    args = ap.parse_args()

    print("Loading text ...")
    en, ja = load_parallel(args.quick)
    long_ja = load_long_japanese(args.quick)
    print(f"  NTREX: {len(en)} parallel sentences | llm-jp-longbench: {len(long_ja)} long Japanese contexts")

    rows = []
    for label, repo, remote in MODELS[:1] if args.quick else MODELS:
        print(f"{label} ...")
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=remote)
        en_c, en_t = count(tok, en)
        ja_c, ja_t = count(tok, ja)
        lj_c, lj_t = count(tok, long_ja)
        kv, note = kv_bytes_per_token(repo)
        long_cpt = lj_c / lj_t
        rows.append({
            "model": label,
            "repo": repo,
            "vocab_size": len(tok),
            "en_chars_per_token": round(en_c / en_t, 3),
            "ja_chars_per_token": round(ja_c / ja_t, 3),
            "token_tax_ja_over_en": round(ja_t / en_t, 3),
            "longbench_ja_chars_per_token": round(long_cpt, 3),
            "kv_kib_per_token_bf16": round(kv / 1024, 1),
            "kv_kib_per_1k_ja_chars": round(1000 / long_cpt * kv / 1024, 1),
            "kv_mib_per_100k_ja_chars": round(100_000 / long_cpt * kv / 2**20, 1),
            "kv_kib_per_1k_en_chars": round(1000 / (en_c / en_t) * kv / 1024, 1),
            "note": note,
        })

    out = Path("results")
    out.mkdir(exist_ok=True)
    name = "token_tax_quick.csv" if args.quick else "token_tax.csv"
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["model", "en_chars_per_token", "ja_chars_per_token", "token_tax_ja_over_en",
            "longbench_ja_chars_per_token", "kv_kib_per_token_bf16", "kv_kib_per_1k_ja_chars",
            "kv_mib_per_100k_ja_chars", "note"]
    print()
    print(pd.DataFrame(rows)[cols].to_string(index=False))
    print(f"\nSaved results/{name}")


if __name__ == "__main__":
    main()
