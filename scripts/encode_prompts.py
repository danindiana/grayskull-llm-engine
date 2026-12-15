#!/usr/bin/env python3
"""
Pure-Python Qwen2.5 BPE prompt encoder using tokenizer.json (zero external deps).
Writes exact Qwen2.5-Instruct chat token IDs to data/prompt_ids.txt.
"""
import json
import os
import re

def gpt2_bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

def encode_qwen25(tokenizer_json_path: str, text: str):
    with open(tokenizer_json_path, encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]
    rank = {}
    for idx, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        rank[(a, b)] = idx

    added = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    b2u = gpt2_bytes_to_unicode()

    def bpe(word_chars):
        word = list(word_chars)
        while len(word) >= 2:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: rank.get(p, 10**12))
            if best not in rank:
                break
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best[0] and word[i + 1] == best[1]:
                    new_word.append(best[0] + best[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    # Split on special tokens first
    special_pat = "(" + "|".join(re.escape(k) for k in sorted(added.keys(), key=len, reverse=True)) + ")"
    parts = re.split(special_pat, text)
    # Standard GPT-4/Qwen pre-tokenizer rough regex (ASCII-clean for English prompts)
    pre_pat = re.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\w]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")

    ids = []
    for p in parts:
        if not p:
            continue
        if p in added:
            ids.append(added[p])
            continue
        for chunk in pre_pat.findall(p):
            u_chunk = "".join(b2u[b] for b in chunk.encode("utf-8"))
            for sym in bpe(u_chunk):
                ids.append(vocab[sym])
    return ids

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    prompt_base = (
        "<|im_start|>system\n"
        "You are a concise computer architecture expert.<|im_end|>\n"
        "<|im_start|>user\n"
        "Explain in two sentences why DRAM bandwidth limits LLM token generation.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    # Non-thinking direct-answer chat template for Qwen3 / Qwen3.5 hybrid thinking models
    prompt_nothink = prompt_base + "<think>\n\n</think>\n\n"

    targets = [
        ("weights/qwen2.5-0.5b/tokenizer.json", prompt_base,    "data/prompt_ids.txt"),
        ("weights/qwen3-4b/tokenizer.json",     prompt_nothink, "data/prompt_ids_qwen3.txt"),
        ("weights/qwen3.5-4b/tokenizer.json",   prompt_nothink, "data/prompt_ids_qwen35.txt"),
    ]
    for tok_path, text, out_file in targets:
        if not os.path.exists(tok_path):
            continue
        ids = encode_qwen25(tok_path, text)
        with open(out_file, "w") as f:
            f.write(" ".join(str(i) for i in ids) + "\n")
        print(f"Encoded {len(ids)} tokens -> {out_file}")
        print("  IDs:", ids)
