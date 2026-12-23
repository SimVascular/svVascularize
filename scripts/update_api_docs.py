"""Refresh the static API reference from the checkout before publishing it."""

import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import svv


FIELD = re.compile(r'(data-svv="([\w.]+)"[^>]*>)[^<]*')


def api_value(key):
    if key == "__version__":
        return f"v{svv.__version__}"
    raise ValueError(f"Unknown API field: {key}")


def main():
    for path in (ROOT / "docs/api").glob("*.html"):
        source = path.read_text(encoding="utf-8")
        rendered = FIELD.sub(lambda m: m[1] + escape(api_value(m[2])), source)
        if rendered != source:
            path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
