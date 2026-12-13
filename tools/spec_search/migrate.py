"""Convert historical assignment arguments to a typed experiment file on stdout.

This script does not inspect the shell environment or launch a solver.
"""
import argparse
import json
from pathlib import Path


def scalar(kind, value):
    if kind in ("bool", "invert"):
        if value not in ("0", "1"):
            raise ValueError("expected 0 or 1")
        return (value == "1") != (kind == "invert")
    if kind == "support":
        if value != "plain":
            raise ValueError("only ANY_EMBED_OPT=plain has a non-default meaning")
        return False
    if kind == "dim":
        return [int(x) for x in value.split("x")]
    if kind in ("list", "numbers"):
        items = [v.strip() for v in value.split(",") if v.strip()]
        return list(map(int, items)) if kind == "numbers" else items
    if kind == "retired":
        raise ValueError("checker selection is fixed to the project's Lean binaries")
    return {"str": str, "int": int, "float": float}[kind](value)


def translate(assignments):
    mapping = Path(__file__).with_name("legacy.tsv").read_text().splitlines()
    names = {k: (path, t) for k, path, t in (line.split() for line in mapping)}
    result = {}
    for pair in assignments:
        key, sep, value = pair.partition("=")
        if not sep or key not in names:
            raise ValueError(f"unknown assignment {key}")
        paths, kind = names[key]
        converted = scalar(kind, value)
        for path in paths.split(","):
            group, field = path.split(".")
            section = result.setdefault(group, {})
            if field in section and section[field] != converted:
                raise ValueError(f"conflicting assignments for {path}")
            section[field] = converted
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignments", nargs="+", metavar="NAME=VALUE")
    try:
        print(json.dumps(translate(parser.parse_args().assignments), indent=2, allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))
