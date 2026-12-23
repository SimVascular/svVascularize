"""Refresh the static API reference from the checkout before publishing it."""

import ast
import re
import sys
from functools import cache
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import svv


FIELD = re.compile(r'(data-svv="([\w.]+)"[^>]*>)[^<]*')


@cache
def constructor(name):
    """Read the public constructor without importing its numerical dependencies."""
    module, class_name = svv._LAZY_EXPORTS[name]
    path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")

    # Show the call signature. The parameter table already lists the types.
    args = init.args
    (args.posonlyargs or args.args).pop(0)
    for arg in ast.walk(args):
        if isinstance(arg, ast.arg):
            arg.annotation = None

    # Positional defaults only cover trailing arguments. Keyword-only defaults
    # already use None for required arguments and ast.Constant(None) for =None.
    positional = args.posonlyargs + args.args
    required = len(positional) - len(args.defaults)
    values = [None] * required + args.defaults + args.kw_defaults
    defaults = {arg.arg: value for arg, value in zip(positional + args.kwonlyargs, values)}

    # Forest declares its options with kwargs.get(name, default).
    if args.kwarg:
        getter = f"{args.kwarg.arg}.get"
        for stmt in init.body:
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                continue
            call = stmt.value
            if ast.unparse(call.func) == getter and len(call.args) == 2:
                defaults[ast.literal_eval(call.args[0])] = call.args[1]

    return f"{name}({ast.unparse(args)})", defaults


def api_value(key):
    if key == "__version__":
        return f"v{svv.__version__}"

    name, _, parameter = key.partition(".")
    signature, defaults = constructor(name)
    if not parameter:
        return signature
    default = defaults[parameter]
    if default is None:
        return "required"
    if isinstance(default, ast.Constant) and type(default.value) is int:
        return f"{default.value:,}"
    return ast.unparse(default)


def main():
    for path in (ROOT / "docs/api").glob("*.html"):
        source = path.read_text(encoding="utf-8")
        rendered = FIELD.sub(lambda m: m[1] + escape(api_value(m[2])), source)
        if rendered != source:
            path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
