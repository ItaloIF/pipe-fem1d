from __future__ import annotations

import os
from pathlib import Path

DIR_LIST = ("data", "img", "video")
OUT_DIR = Path(os.environ.get("PIPELINE_OUTPUT_DIR", "out"))


def set_model(
    model_name: str,
    output_root: str | os.PathLike[str] | None = None,
    *,
    create_dirs: bool = True,
) -> dict[str, str]:
    model = {"name": model_name}
    root = Path(output_root) if output_root is not None else OUT_DIR
    model_path = root / model_name
    if create_dirs:
        model_path.mkdir(parents=True, exist_ok=True)
    model["root"] = str(model_path)

    for dir_name in DIR_LIST:
        dir_path = model_path / dir_name
        if create_dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        model[dir_name] = str(dir_path)

    return model
