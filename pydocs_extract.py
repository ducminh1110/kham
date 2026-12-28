"""Python 3.15 documentation (PSF licence) → tile source files: every indented code block that parses and defines a
top-level function becomes a module; docstring = the prose paragraph just before the block + page path."""
import ast, hashlib, re, sys, textwrap
from pathlib import Path
src_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); n = 0
for p in src_dir.rglob("*.txt"):
    lines = p.read_text(errors="replace").split("\n"); i = 0
    while i < len(lines):
        if lines[i].strip() and lines[i].startswith("   ") and (i == 0 or not lines[i - 1].strip()):
            j = i
            while j < len(lines) and (not lines[j].strip() or lines[j].startswith("   ")):
                j += 1
            block = textwrap.dedent("\n".join(lines[i:j])).strip("\n")
            k = i - 2; para = []
            while k >= 0 and lines[k].strip() and not lines[k].startswith("   "):
                para.insert(0, lines[k].strip()); k -= 1
            try:
                tree = ast.parse(block)
            except Exception:
                tree = None
            if tree:
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                        code = ast.get_source_segment(block, node)
                        desc = " ".join(para)[:400].replace('"""', "'''").replace("\\", "/")
                        h = hashlib.sha1(code.encode()).hexdigest()[:12]
                        (out / f"{node.name}_{h}.py").write_text(f'"""{desc}\n\nSource: Python docs {p.relative_to(src_dir)} (PSF licence)"""\n\n{code}\n')
                        n += 1
            i = j
        else:
            i += 1
print({"functions": n})
