"""ONNX model-file boundaries shared by the planned converters."""
from pathlib import Path
import tempfile

import onnx


def load_checked_model(path: Path) -> onnx.ModelProto:
    """Check external references before resolving any tensor bytes."""
    onnx.checker.check_model(path)
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    return model


def write_checked_model(model: onnx.ModelProto, output: Path, *, external: bool = False) -> Path:
    """Stage and validate a model bundle, publishing the model file last.

    Callers own the output directory and must serialize writes to it.
    """
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "model.onnx"
    data = output / "model.data"
    if destination.exists() or destination.is_symlink() or data.exists() or data.is_symlink():
        raise FileExistsError(f"ONNX model bundle already exists in {output}")
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        path = staging / destination.name
        # save_model can mutate external-data metadata in its input.
        copy = onnx.ModelProto()
        copy.CopyFrom(model)
        onnx.save_model(copy, path, save_as_external_data=external,
                        location=data.name, size_threshold=0)
        load_checked_model(path)
        staged_data = staging / data.name
        published_data = False
        try:
            if staged_data.exists():
                staged_data.rename(data)
                published_data = True
            path.rename(destination)
        except OSError:
            if published_data:
                data.unlink()
            raise
    return destination
