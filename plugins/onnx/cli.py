"""Protocol 1 entry points for the optional ONNX plugin."""
import argparse
import json
from pathlib import Path
import sys


def export_main():
    parser = argparse.ArgumentParser(prog="g0-ir-onnx")
    parser.add_argument("--capabilities", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--no-optimize", action="store_true")
    parser.add_argument("--external", action="store_true", help="write external ONNX weights")
    args = parser.parse_args([a for a in sys.argv[1:] if a != "--"])
    try:
        from export_model import capabilities, export_graph
        from model_files import write_checked_model
        if args.capabilities:
            print(json.dumps(capabilities()))
            return 0
        if args.out is None:
            raise ValueError("--out is required for ONNX binary output")
        graph = json.load(sys.stdin)
        # The core applies optimization and resolves unsupported GIRW storage.
        write_checked_model(export_graph(graph), args.out, external=args.external)
        return 0
    except Exception as error:
        print(f"g0-ir-onnx: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(export_main())


def import_main():
    parser = argparse.ArgumentParser(prog="g0-ir-import-onnx")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        from import_model import import_graph
        from model_files import load_checked_model
        print(json.dumps(import_graph(load_checked_model(args.model)), allow_nan=False))
        return 0
    except Exception as error:
        print(f"g0-ir-import-onnx: {error}", file=sys.stderr)
        return 1
