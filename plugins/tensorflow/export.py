#!/usr/bin/env python3
"""Import a TensorFlow SavedModel or Python model into G0-IR."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorflow_to_g0_ir import DEFAULT_EXTERNAL_THRESHOLD, export_model, export_saved_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--saved-model", type=Path, help="directory containing saved_model.pb")
    source.add_argument("--model-script", type=Path, help="Python file with model and example_inputs or get_model()")
    source.add_argument("--builtin", choices=["tinymodel", "simple_mlp"])
    parser.add_argument("--signature", default="serving_default")
    parser.add_argument("--input-shape", action="append", default=[], metavar="NAME=DIM,DIM,...")
    parser.add_argument("--name")
    parser.add_argument("-o", "--output", default="-")
    weight = parser.add_mutually_exclusive_group()
    weight.add_argument("--weights", type=Path)
    weight.add_argument("--inline-weights", action="store_true")
    parser.add_argument("--external-threshold", type=int, default=DEFAULT_EXTERNAL_THRESHOLD)
    args = parser.parse_args()
    if not args.saved_model and (args.input_shape or args.signature != "serving_default"):
        parser.error("--input-shape and --signature require --saved-model")
    output = None if args.output == "-" else Path(args.output)
    try:
        # Keep user prints and progress reports out of the plugin JSON channel.
        with contextlib.redirect_stdout(sys.stderr):
            if args.saved_model:
                name = args.saved_model.resolve().name
            elif args.model_script:
                module = runpy.run_path(str(args.model_script))
                name = module.get("GRAPH_NAME", args.model_script.stem)
                if "get_model" in module:
                    model, inputs = module["get_model"]()
                elif "model" in module and "example_inputs" in module:
                    model, inputs = module["model"], module["example_inputs"]
                else:
                    parser.error("model script must define model and example_inputs or get_model()")
            else:
                import tensorflow as tf
                name = args.builtin
                width, hidden = (100, 200) if name == "tinymodel" else (784, 128)
                tf.keras.utils.set_random_seed(42)
                inputs = (tf.zeros([1, width]),)
                model = tf.keras.Sequential([tf.keras.layers.Dense(hidden, activation="relu"),
                                             tf.keras.layers.Dense(10, activation="softmax")])
            name = args.name or name
            weights = args.weights
            if not args.inline_weights and weights is None:
                if output:
                    weights = output.with_name(output.name.removesuffix(".json").removesuffix(".g0-ir") + ".girw")
                else:
                    weights = Path(Path(name).name + ".girw")
            options = dict(graph_name=name, output_path=output, weights_path=weights,
                           external_threshold=args.external_threshold)
            if args.saved_model:
                shapes = {}
                for override in args.input_shape:
                    key, sep, dims = override.partition("=")
                    if not sep or not key or key in shapes:
                        parser.error("expected a unique --input-shape NAME=DIM,DIM,...")
                    shapes[key] = [int(d) for d in dims.split(",")]
                graph = export_saved_model(args.saved_model, signature=args.signature, input_shapes=shapes, **options)
            else:
                graph = export_model(model, inputs, **options)
    except (ValueError, TypeError, OSError, NotImplementedError) as error:
        parser.error(str(error))
    if output is None or os.environ.get("G0_IR_PLUGIN_PROTOCOL") == "1":
        json.dump(graph, sys.stdout, allow_nan=False)
        print()


if __name__ == "__main__":
    main()
