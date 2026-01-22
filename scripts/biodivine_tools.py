import argparse
import itertools
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

from project.generator import (
    BooleanFunctionPoint,
    GeneratedBooleanNetwork,
    GeneratedBooleanNode,
)

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[()!&|]|0|1")
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def find_model_dirs(models_dir: Path) -> List[Path]:
    return sorted(
        [
            p
            for p in models_dir.iterdir()
            if p.is_dir() and (p / "metadata.json").exists()
        ]
    )


def load_metadata(model_dir: Path) -> Dict:
    with open(model_dir / "metadata.json", "r") as f:
        return json.load(f)


def parse_bnet(bnet_path: Path) -> Dict[str, str]:
    exprs: Dict[str, str] = {}
    with open(bnet_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("targets"):
                continue
            target, expr = line.split(",", 1)
            exprs[target.strip()] = expr.strip()
    return exprs


def tokenize(expr: str) -> List[str]:
    tokens = TOKEN_RE.findall(expr.replace(" ", ""))
    compact = "".join(tokens)
    if compact != expr.replace(" ", ""):
        raise ValueError(f"Unsupported tokens in expression: {expr}")
    return tokens


def to_python_expr(expr: str) -> str:
    tokens = tokenize(expr)
    parts = []
    for token in tokens:
        if token == "!":
            parts.append("not")
        elif token == "&":
            parts.append("and")
        elif token == "|":
            parts.append("or")
        elif token == "0":
            parts.append("False")
        elif token == "1":
            parts.append("True")
        elif token in ("(", ")"):
            parts.append(token)
        else:
            parts.append(f'values["{token}"]')
    return " ".join(parts)


def extract_identifiers(expr: str) -> List[str]:
    return IDENT_RE.findall(expr)


def ordered_parents(all_vars: List[str], identifiers: Iterable[str]) -> List[str]:
    ident_set = set(identifiers)
    return [v for v in all_vars if v in ident_set]


def build_nodes(
    all_vars: List[str],
    exprs: Dict[str, str],
    input_policy: str,
) -> List[GeneratedBooleanNode]:
    nodes: List[GeneratedBooleanNode] = []

    for idx, var_name in enumerate(all_vars):
        expr = exprs.get(var_name)
        if expr is None:
            if input_policy == "self":
                expr = var_name
            elif input_policy == "true":
                expr = "1"
            elif input_policy == "false":
                expr = "0"
            else:
                raise ValueError(f"Unknown input policy: {input_policy}")

        identifiers = extract_identifiers(expr)
        parents = ordered_parents(all_vars, identifiers)
        parent_indices = [all_vars.index(p) for p in parents]

        python_expr = to_python_expr(expr)
        boolean_function = []
        for input_values in itertools.product([False, True], repeat=len(parents)):
            values = dict(zip(parents, input_values))
            output = eval(python_expr, {"__builtins__": {}}, {"values": values})
            boolean_function.append(
                BooleanFunctionPoint(input=tuple(input_values), output=bool(output))
            )

        nodes.append(
            GeneratedBooleanNode(
                index=idx,
                parent_indices=parent_indices,
                boolean_function=boolean_function,
            )
        )

    return nodes


def list_models(models_dir: Path, max_vars: int | None) -> None:
    model_dirs = find_model_dirs(models_dir)
    print("id\tvars\tinputs\ttotal\tname\tpath")
    for model_dir in model_dirs:
        meta = load_metadata(model_dir)
        variables = meta.get("variables")
        inputs = meta.get("inputs")
        if variables is None or inputs is None:
            continue
        total = variables + inputs
        if max_vars is not None and total > max_vars:
            continue
        print(
            f"{meta.get('id')}\t{variables}\t{inputs}\t{total}\t"
            f"{meta.get('name')}\t{model_dir}"
        )


def convert_model(
    model_dir: Path,
    output_path: Path,
    input_policy: str,
    max_vars: int | None,
) -> None:
    meta = load_metadata(model_dir)
    exprs = parse_bnet(model_dir / "model.bnet")

    variable_names = meta.get("variable-names") or list(exprs.keys())
    input_names = meta.get("input-names") or []

    all_vars = list(variable_names)
    for name in input_names:
        if name not in all_vars:
            all_vars.append(name)

    if max_vars is not None and len(all_vars) > max_vars:
        raise ValueError(f"Model has {len(all_vars)} variables (limit {max_vars})")

    nodes = build_nodes(all_vars, exprs, input_policy)
    network = GeneratedBooleanNetwork(nodes=nodes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(network.model_dump_json(indent=2))

    print(f"Saved: {output_path}")
    print(f"Nodes: {len(all_vars)} (inputs: {len(input_names)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tools for biodivine models.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List models in a directory.")
    list_parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("biodivine-boolean-models/models"),
    )
    list_parser.add_argument("--max-vars", type=int, default=None)

    convert_parser = subparsers.add_parser(
        "convert", help="Convert a model to project JSON format."
    )
    convert_parser.add_argument("--model-dir", type=Path, required=True)
    convert_parser.add_argument("--output", type=Path, required=True)
    convert_parser.add_argument(
        "--input-policy",
        choices=["self", "true", "false"],
        default="self",
        help="How to handle inputs missing update functions.",
    )
    convert_parser.add_argument("--max-vars", type=int, default=16)

    args = parser.parse_args()
    if args.command == "list":
        list_models(args.models_dir, args.max_vars)
    elif args.command == "convert":
        convert_model(args.model_dir, args.output, args.input_policy, args.max_vars)


if __name__ == "__main__":
    main()
