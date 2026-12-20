"""Run G0-IR's checked-in FP32 MLP Golden Values through Core AI."""

import argparse
import asyncio
from pathlib import Path

import numpy as np
from coreai.runtime import AIModel, NDArray


EXPECTED = np.array([[0.8859476, 0.1140524]], dtype=np.float32)


async def verify(model_path: Path) -> None:
    model = await AIModel.load(model_path)
    function = model.load_function("execution_mlp")
    outputs = await function(
        {"input": NDArray(np.array([[1.0, 2.0]], dtype=np.float32))}
    )
    actual = outputs["output"].numpy()
    np.testing.assert_allclose(actual, EXPECTED, rtol=1e-5, atol=1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    asyncio.run(verify(args.model))
    print("Core AI execution_mlp Golden Values: ok")


if __name__ == "__main__":
    main()
