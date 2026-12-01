"""Original byte-level BPE tokenizer, written from first principles.

Approach: start from the 256 byte values as the base vocabulary. Repeatedly
count adjacent symbol pairs over the training corpus (represented as tuples
of symbols), merge the most frequent pair into a new symbol, and record the
merge. Encoding replays the merges in learned order; decoding concatenates
the byte strings of the final symbols and decodes as UTF-8.

Special tokens are plain strings held outside the byte vocabulary:
  <pad> id 0, <bos> id 1, <eos> id 2, <unk> id 3 are reserved by offsetting
  every BPE id by NUM_SPECIAL. This keeps the implementation small and exact.
"""
import json
import re
from collections import Counter

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
NUM_SPECIAL = len(SPECIALS)
PAD, BOS, EOS, UNK = 0, 1, 2, 3


class ByteBPE:
    def __init__(self):
        self.merges = []          # list of (left_bytes, right_bytes) in learn order
        self.token_bytes = {}     # bpe_id (without special offset) -> bytes
        self.vocab_size = NUM_SPECIAL + 256

    # ---------- training ----------
    def train(self, text: str, vocab_size: int = 4096):
        if vocab_size <= NUM_SPECIAL + 256:
            raise ValueError("vocab_size must exceed 256 + specials")
        # Split on whitespace-ish boundaries so merges stay local and fast.
        words = Counter(re.findall(r"\S+|\s+", text))
        # Each word: tuple of single-byte symbols (bytes objects of length 1).
        seqs = {w: tuple(bytes([b]) for b in w.encode("utf-8")) for w in words}
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        next_id = 256
        target_merges = vocab_size - NUM_SPECIAL - 256
        for _ in range(target_merges):
            pairs = Counter()
            for w, seq in seqs.items():
                f = words[w]
                for a, b in zip(seq, seq[1:]):
                    pairs[(a, b)] += f
            if not pairs:
                break
            (a, b), _freq = pairs.most_common(1)[0]
            merged = a + b
            self.merges.append((a, b))
            self.token_bytes[next_id] = merged
            next_id += 1
            for w, seq in list(seqs.items()):
                out, i = [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(merged); i += 2
                    else:
                        out.append(seq[i]); i += 1
                seqs[w] = tuple(out)
        self.vocab_size = NUM_SPECIAL + next_id
        return self

    # ---------- encode / decode ----------
    def _encode_chunk(self, chunk: str):
        """Merge-replay over one short chunk (a word or a whitespace run).
        Chunks are short, so the greedy lowest-rank replay is cheap, and
        results are cached per chunk string."""
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        symbols = [bytes([b]) for b in chunk.encode("utf-8")]
        rank = self._rank
        while len(symbols) >= 2:
            best, best_rank = None, None
            for i in range(len(symbols) - 1):
                r = rank.get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            symbols[best:best + 2] = [symbols[best] + symbols[best + 1]]
        inv = self._inv
        ids = [inv[s] + NUM_SPECIAL for s in symbols]
        self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos=False, add_eos=False):
        if not hasattr(self, "_rank"):
            self._rank = {pair: i for i, pair in enumerate(self.merges)}
            self._inv = {v: k for k, v in self.token_bytes.items()}
            self._chunk_cache = {}
        ids = []
        for chunk in re.findall(r"\S+|\s+", text):
            ids.extend(self._encode_chunk(chunk))
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            if i < NUM_SPECIAL:
                if i == EOS:
                    break
                continue
            out += self.token_bytes.get(i - NUM_SPECIAL, b"")
        return bytes(out).decode("utf-8", errors="replace")

    # ---------- persistence ----------
    def save(self, path):
        data = {
            "vocab_size": self.vocab_size,
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
            "token_bytes": {str(k): v.hex() for k, v in self.token_bytes.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.vocab_size = data["vocab_size"]
        tok.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
        tok.token_bytes = {int(k): bytes.fromhex(v) for k, v in data["token_bytes"].items()}
        return tok
