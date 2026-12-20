#!/usr/bin/env python3
"""
G0-IR PyTorch CLI Exporter Tool
Usage:
  python3 plugins/pytorch/export.py --builtin tinymodel -o tinymodel.g0-ir.json
  python3 plugins/pytorch/export.py --model-script path/to/model.py -o output.g0-ir.json
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

# Prevent duplicate libomp crash on macOS
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add parent directory to sys.path to allow importing torch_to_g0_ir
sys.path.insert(0, str(Path(__file__).parent))
from torch_to_g0_ir import DEFAULT_EXTERNAL_THRESHOLD, export_model


def load_module_from_file(file_path: Path):
    spec = importlib.util.spec_from_file_location("user_model_module", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_builtin_model(name: str):
    import torch
    import torch.nn as nn

    if name == "tinymodel":
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(100, 200)
                self.activation = nn.ReLU()
                self.linear2 = nn.Linear(200, 10)
                self.softmax = nn.Softmax(dim=-1)

            def forward(self, x):
                return self.softmax(self.linear2(self.activation(self.linear1(x))))

        torch.manual_seed(42)
        model = TinyModel().eval()
        example_inputs = (torch.randn(1, 100),)
        return model, example_inputs, "tinymodel"

    elif name == "simple_mlp":
        class SimpleMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(784, 128)
                self.act = nn.ReLU()
                self.fc2 = nn.Linear(128, 10)
                self.sm = nn.Softmax(dim=-1)

            def forward(self, x):
                return self.sm(self.fc2(self.act(self.fc1(x))))

        torch.manual_seed(42)
        model = SimpleMLP().eval()
        example_inputs = (torch.randn(1, 784),)
        return model, example_inputs, "simple_mlp"

    else:
        raise ValueError(f"Unknown builtin model: {name}. Available: tinymodel, simple_mlp")


def main():
    parser = argparse.ArgumentParser(description="Export PyTorch models to G0-IR JSON.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--builtin",
        choices=["tinymodel", "simple_mlp"],
        help="Export a predefined sample PyTorch model.",
    )
    group.add_argument(
        "--model-script",
        type=Path,
        help="Python file defining `model` (nn.Module) and `example_inputs` (tuple).",
    )

    plugin_mode = os.environ.get("G0_IR_PLUGIN_PROTOCOL") == "1"
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="-" if plugin_mode else None,
        required=not plugin_mode,
        help="Target .g0-ir.json file path, or '-' for stdout.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Weight package path (default: <output stem>.girw next to the JSON, or <name>.girw on stdout). "
        "Only written when a tensor is large enough to be stored externally.",
    )
    parser.add_argument(
        "--inline-weights",
        action="store_true",
        help="Keep all FP32 weights inline in the JSON instead of using a .girw package.",
    )
    parser.add_argument(
        "--external-threshold",
        type=int,
        default=DEFAULT_EXTERNAL_THRESHOLD,
        help="Minimum element count for storing a tensor in the weight package "
        f"(default: {DEFAULT_EXTERNAL_THRESHOLD}).",
    )
    parser.add_argument(
        "--dynamic-dim",
        action="append",
        default=[],
        metavar="NAME=INPUT:AXIS[,INPUT:AXIS...]",
        help="Make axis AXIS of example input INPUT the symbolic dimension NAME; the output is then "
        "a template, bound later with `g0-ir ... --dim NAME=<size>`. Repeatable. A model script "
        "may define DYNAMIC_DIMS = {\"N\": [(0, 0)]} instead.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom graph name in G0-IR JSON.",
    )

    args = parser.parse_args()
    to_stdout = args.output == "-" or args.output is None
    output_path = None if to_stdout else Path(args.output)

    if args.builtin:
        model, example_inputs, default_name = get_builtin_model(args.builtin)
        graph_name = args.name or default_name
    else:
        module = load_module_from_file(args.model_script)
        if hasattr(module, "get_model"):
            model, example_inputs = module.get_model()
        elif hasattr(module, "model") and hasattr(module, "example_inputs"):
            model = module.model
            example_inputs = module.example_inputs
        else:
            raise AttributeError(
                f"{args.model_script} must define (`model` and `example_inputs`) or `get_model()` function."
            )
        graph_name = args.name or getattr(module, "GRAPH_NAME", args.model_script.stem)

    dynamic_dims = {} if args.builtin else dict(getattr(module, "DYNAMIC_DIMS", {}))
    for spec in args.dynamic_dim:
        name, _, places = spec.partition("=")
        try:
            parsed = [tuple(int(part) for part in place.split(":")) for place in places.split(",")]
        except ValueError:
            parsed = []
        if not name or not parsed or any(len(place) != 2 for place in parsed):
            parser.error(f"--dynamic-dim `{spec}` must have the form NAME=INPUT:AXIS[,INPUT:AXIS...]")
        dynamic_dims[name] = parsed

    weights_path = None
    if not args.inline_weights:
        if args.weights is not None:
            weights_path = args.weights
        elif output_path is not None:
            weights_path = output_path.with_name(
                output_path.name.removesuffix(".json").removesuffix(".g0-ir") + ".girw"
            )
        else:
            weights_path = Path(f"{graph_name}.girw")

    ir_dict = export_model(
        model=model,
        example_inputs=example_inputs,
        graph_name=graph_name,
        output_path=output_path,
        weights_path=weights_path,
        external_threshold=args.external_threshold,
        dynamic_dims=dynamic_dims or None,
    )

    if to_stdout:
        json.dump(ir_dict, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"Successfully exported PyTorch model '{graph_name}' -> {output_path}")
        print(
            f"G0-IR Statistics: opset {ir_dict['opset_version']}, "
            f"{len(ir_dict['values'])} values, {len(ir_dict['nodes'])} nodes."
        )
        if ir_dict.get("dimensions"):
            print(f"Template dimensions: {', '.join(ir_dict['dimensions'])} (bind with --dim NAME=<size>)")
        if any((v["data"] or {}).get("kind") == "external" for v in ir_dict["values"]):
            print(f"Weights -> {weights_path} (use g0-ir ... --weights {weights_path.parent})")


if __name__ == "__main__":
    main()
