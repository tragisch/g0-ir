"""Measure the existing Python runtime with host input and host output."""

import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions


async def main():
    model_path, entrypoint, input_path, expected_path, policy = sys.argv[1:]
    inputs = {
        name: np.asarray(tensor["data"], dtype=np.float32).reshape(tensor["shape"])
        for name, tensor in json.loads(Path(input_path).read_text()).items()
    }
    expected = np.asarray(json.loads(Path(expected_path).read_text())["data"], dtype=np.float32)
    start = perf_counter_ns()
    options = SpecializationOptions.cpu_only() if policy == "cpu" else None
    model = await AIModel.load(model_path, options)
    function = model.load_function(entrypoint)
    setup = perf_counter_ns() - start
    for i in range(111):
        start = perf_counter_ns()
        result, = (await function({name: NDArray(value) for name, value in inputs.items()})).values()
        values = result.numpy().copy().reshape(-1)
        elapsed = perf_counter_ns() - start
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, expected, rtol=1e-4, atol=1e-4)
        print(i, elapsed, float(np.max(np.abs(values - expected))), setup)


if __name__ == "__main__":
    asyncio.run(main())
