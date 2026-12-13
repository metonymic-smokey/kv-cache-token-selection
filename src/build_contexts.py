"""Turn codebases into single-text contexts for the LLM.

Each context is the codebase's source files concatenated in sorted path order,
each preceded by a "# File: <path>" header, truncated to a token cap. A JSON
sidecar maps every file to its token span so retrieved tokens can be traced
back to file and line.

Usage: python src/build_contexts.py data/codebases.json
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CODE_EXTS = {".py", ".c", ".h", ".cpp", ".hpp", ".cu", ".java", ".go", ".rs", ".js", ".ts", ".sql", ".sh"}
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "site-packages", "third_party", "__pycache__", "build", "dist"}
MAX_FILE_BYTES = 200_000
PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "data" / "contexts"


def code_files(root: Path, include: list[str] | None):
    roots = [root / p for p in include] if include else [root]
    for r in roots:
        paths = [r] if r.is_file() else sorted(r.rglob("*"))
        for p in paths:
            if not p.is_file() or p.suffix not in CODE_EXTS:
                continue
            if any(part in SKIP_DIRS or part.startswith(".") for part in p.relative_to(root).parts[:-1]):
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            yield p


def build(entry: dict, tok) -> dict:
    root = PROJECT / entry["root"]          # relative to the project folder, e.g. codebases/faiss/faiss
    cap = entry.get("max_tokens", 32000)
    parts, spans, n_tok = [], [], 0
    for path in code_files(root, entry.get("include")):
        rel = path.relative_to(root).as_posix()
        text = f"# File: {rel}\n{path.read_text(errors='replace')}\n\n"
        t = len(tok(text, add_special_tokens=False).input_ids)
        if n_tok + t > cap:
            continue  # skip files that would overflow; keep filling with smaller ones
        parts.append(text)
        spans.append({"file": rel, "start": n_tok, "end": n_tok + t})
        n_tok += t
    text = "".join(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{entry['id']}.txt").write_text(text)
    meta = {"id": entry["id"], "split": entry["split"], "root": entry["root"],
            "approx_tokens": n_tok, "files": spans}
    (OUT / f"{entry['id']}.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    entries = json.loads(Path(sys.argv[1]).read_text())
    tok = AutoTokenizer.from_pretrained(MODEL)
    for e in entries:
        m = build(e, tok)
        print(f"{m['id']:<28} {m['split']:<5} {m['approx_tokens']:>6} tokens  {len(m['files'])} files")


if __name__ == "__main__":
    main()
