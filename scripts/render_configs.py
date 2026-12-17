import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "configs"
DST = SRC / "local"
VAR = re.compile(r"\$\{([A-Z0-9_]+)\}")


def main():
    missing = set()
    n = 0
    for src in sorted(SRC.rglob("*.yaml")):
        if DST in src.parents:
            continue
        text = src.read_text()
        for name in VAR.findall(text):
            if name not in os.environ:
                missing.add(name)
        if missing:
            continue
        out = DST / src.relative_to(SRC)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(VAR.sub(lambda m: os.environ[m.group(1)], text))
        n += 1
    if missing:
        sys.exit(f"set these variables first (source env.sh): {', '.join(sorted(missing))}")
    print(f"wrote {n} configs to {DST}")


if __name__ == "__main__":
    main()
