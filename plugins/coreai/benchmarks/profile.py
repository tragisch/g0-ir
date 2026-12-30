"""Collect Core AI runtime call labels in an independent diagnostic run."""

import asyncio
import json
from pathlib import Path
import sys

import numpy as np
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, Profiler, SpecializationOptions


async def main():
    model_path, entrypoint, input_path, policy = sys.argv[1:]
    options = {
        "auto": SpecializationOptions.default,
        "cpu": SpecializationOptions.cpu_only,
        "gpu": lambda: SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu()),
        "ane": lambda: SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()),
    }[policy]()
    model = await AIModel.load(model_path, options)

    def event(value):
        print(value.event_id, value.phase, value.data, value.metadata, flush=True)

    def begin(value):
        event(value)
        return 0

    def end(value, _interval):
        event(value)

    profiler = Profiler(on_log_event=event, on_log_event_begin=begin, on_log_event_end=end)
    function = model.load_function(entrypoint, profiler=profiler)
    inputs = {
        name: NDArray(np.asarray(tensor["data"], dtype=np.float32).reshape(tensor["shape"]))
        for name, tensor in json.loads(Path(input_path).read_text()).items()
    }
    for _ in range(2):
        outputs = await function(inputs)
        print({name: value.numpy().shape for name, value in outputs.items()})


if __name__ == "__main__":
    asyncio.run(main())
