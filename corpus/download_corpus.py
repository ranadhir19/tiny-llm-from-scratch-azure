"""Download a small set of named Project Gutenberg public-domain texts and
concatenate them into pretrain.txt with a manifest.

Only the download/concatenation logic lives here; no third-party text is
committed to this repository. Output goes to corpus/data/ (git-ignored).

Usage: python corpus/download_corpus.py [--out-dir corpus/data]
"""
import argparse
import hashlib
import json
import os
import urllib.request

# Named public-domain sources (Project Gutenberg plain-text editions).
SOURCES = [
    {"title": "Alice's Adventures in Wonderland", "author": "Lewis Carroll",
     "url": "https://www.gutenberg.org/files/11/11-0.txt"},
    {"title": "A Christmas Carol", "author": "Charles Dickens",
     "url": "https://www.gutenberg.org/files/46/46-0.txt"},
    {"title": "The Tale of Peter Rabbit", "author": "Beatrix Potter",
     "url": "https://www.gutenberg.org/files/14838/14838-0.txt"},
    {"title": "Grimms' Fairy Tales", "author": "Jacob and Wilhelm Grimm",
     "url": "https://www.gutenberg.org/files/2591/2591-0.txt"},
]


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the Gutenberg header/footer using its own marker lines."""
    start_markers = ("*** START OF THE PROJECT GUTENBERG", "*** START OF THIS PROJECT GUTENBERG")
    end_markers = ("*** END OF THE PROJECT GUTENBERG", "*** END OF THIS PROJECT GUTENBERG")
    lines = text.splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if any(ln.strip().startswith(m) for m in start_markers):
            start = i + 1
            break
    end = len(lines)
    for i in range(start, len(lines)):
        if any(lines[i].strip().startswith(m) for m in end_markers):
            end = i
            break
    return "\n".join(lines[start:end]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "data"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    manifest, parts = [], []
    for src in SOURCES:
        req = urllib.request.Request(src["url"], headers={"User-Agent": "tiny-llm-teaching/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode("utf-8", errors="replace")
        body = strip_gutenberg_boilerplate(raw)
        parts.append(body)
        manifest.append({**src, "bytes": len(body.encode("utf-8")),
                         "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()})
        print(f"downloaded {src['title']}: {len(body)} chars")
    joined = "\n\n".join(parts) + "\n"
    with open(os.path.join(args.out_dir, "pretrain.txt"), "w", encoding="utf-8") as f:
        f.write(joined)
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"sources": manifest, "total_bytes": len(joined.encode("utf-8"))}, f, indent=2)
    print(f"wrote pretrain.txt ({len(joined)} chars) + manifest.json to {args.out_dir}")


if __name__ == "__main__":
    main()
