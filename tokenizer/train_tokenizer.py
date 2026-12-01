"""Train the byte-level BPE tokenizer on a corpus text file.

Usage: python -m tokenizer.train_tokenizer --corpus corpus/data/pretrain.txt
       --out tokenizer/tokenizer.json --vocab-size 4096
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe import ByteBPE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="tokenizer/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=4096)
    args = ap.parse_args()
    with open(args.corpus, encoding="utf-8", errors="replace") as f:
        text = f.read()
    tok = ByteBPE().train(text, vocab_size=args.vocab_size)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok.save(args.out)
    sample = "Alice was beginning to get very tired."
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "round-trip failed"
    print(f"tokenizer trained: vocab_size={tok.vocab_size} merges={len(tok.merges)} "
          f"corpus_chars={len(text)} sample_ids={len(ids)} roundtrip=OK -> {args.out}")


if __name__ == "__main__":
    main()
