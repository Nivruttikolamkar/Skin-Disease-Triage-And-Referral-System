import re
import pathlib

pattern = re.compile(
    r'''(?i)(secret|password|passwd|api[_-]?key|token|workspace|workflow|key)\w*["']?\s*[=:]\s*["'][^"']{3,}["']'''
)

for f in pathlib.Path(".").rglob("*.py"):
    if "venv" in f.parts or "__pycache__" in f.parts or f.name == "find_secrets.py":
        continue
    lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, line in enumerate(lines, 1):
        if pattern.search(line):
            print(f"{f}:{i}  ->  {line.strip()}")