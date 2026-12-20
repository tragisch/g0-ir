"""Run a G0-IR-generated `.aimodel` on JSON inputs and print the output.

usage: run_graph.py MODEL ENTRYPOINT INPUTS.json

INPUTS.json maps each input name to {"shape": [...], "data": [...]} with an
optional numpy "dtype" (default "float32"). The single output is printed as a
flat JSON list.
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from coreai.runtime import AIModel, NDArray


async def run(model_path: Path, entrypoint: str, inputs: dict) -> list:
    model = await AIModel.load(model_path)
    function = model.load_function(entrypoint)
    arguments = {
        name: NDArray(
            np.array(spec["data"], dtype=spec.get("dtype", "float32")).reshape(spec["shape"])
        )
        for name, spec in inputs.items()
    }
    outputs = await function(arguments)
    (output,) = outputs.values()
    array = output.numpy()
    if "--shape" in sys.argv[4:]:
        print(*array.shape)
    return array.flatten().tolist()


def main() -> None:
    model, entrypoint, inputs = sys.argv[1:4]
    result = asyncio.run(run(Path(model), entrypoint, json.loads(Path(inputs).read_text())))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
