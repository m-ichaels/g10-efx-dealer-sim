"""Build the two-page note: its figure (scripts/note_figure.py), its text (note/text.tex, written by
scripts/build_docs.py with docs/results.md and docs/faq.md), then note/g10_note.pdf with pdflatex. Exits 1 unless the PDF is
exactly two pages (page 1 the first family, page 2 the second family and the back matter).

    python scripts/build_note.py                         # the note from results/full
    python scripts/build_note.py --holm X.json --out DIR  # a preview against another Holm file, built in DIR
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--holm", default=None, help="a Holm file to use instead of results/full/holm.json (preview)")
    ap.add_argument("--out", default=None, help="build directory for a preview (default: note/)")
    a = ap.parse_args(argv)
    fig, docs = module("note_figure"), module("build_docs")
    if a.holm:
        holm = json.loads(Path(a.holm).read_text())
        fig_load, docs_load = fig.load, docs.load
        fig.load = lambda rel: holm if rel == "holm.json" else fig_load(rel)
        docs.load = lambda rel: holm if rel == "results/full/holm.json" else docs_load(rel)
    out = Path(a.out) if a.out else ROOT / "note"
    note_dir, fig_dir = (out / "note", out / "results" / "note") if a.out else (out, ROOT / "results" / "note")
    note_dir.mkdir(parents=True, exist_ok=True)
    fig.OUT = fig_dir
    fig.main()
    files = docs.render()
    if a.out:
        shutil.copy(ROOT / "note" / "g10_note.tex", note_dir / "g10_note.tex")
        (note_dir / "text.tex").write_text(files["note/text.tex"], encoding="utf-8")
    else:
        for rel, text in files.items():
            (ROOT / rel).write_text(text, encoding="utf-8")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "g10_note.tex"], cwd=note_dir, capture_output=True)
    log = (note_dir / "g10_note.log").read_text(errors="ignore")
    m = re.search(r"Output written on g10_note\.pdf \((\d+) page", log)
    pages = int(m.group(1)) if m else None
    overfull = len(re.findall(r"Overfull \\hbox", log))
    print(f"{note_dir / 'g10_note.pdf'}: {pages} page(s), {overfull} overfull boxes")
    return 0 if pages == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
