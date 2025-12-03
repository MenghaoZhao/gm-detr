"""Convert Paddle PPHGNetV2 checkpoints to PyTorch format."""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
import types
from typing import Dict

import paddle
import torch


def _build_stubbed_modules() -> None:
    """Register lightweight stubs so hgnet module can be loaded in isolation."""

    if "src" in sys.modules:
        return

    src = types.ModuleType("src")
    sys.modules["src"] = src

    src.core = types.ModuleType("src.core")
    sys.modules["src.core"] = src.core

    def register(cls=None, **kwargs):  # type: ignore[override]
        def decorator(obj):
            return obj

        return decorator(cls) if cls else decorator

    src.core.register = register  # type: ignore[attr-defined]

    src.nn = types.ModuleType("src.nn")
    sys.modules["src.nn"] = src.nn

    src.nn.backbone = types.ModuleType("src.nn.backbone")
    sys.modules["src.nn.backbone"] = src.nn.backbone

    src.nn.backbone.common = types.ModuleType("src.nn.backbone.common")
    sys.modules["src.nn.backbone.common"] = src.nn.backbone.common

    class FrozenBatchNorm2d(torch.nn.BatchNorm2d):
        pass

    src.nn.backbone.common.FrozenBatchNorm2d = FrozenBatchNorm2d  # type: ignore[attr-defined]


def _load_torch_hgnet(repo_root: pathlib.Path):
    """Import PPHGNetV2X6 without triggering the whole training stack."""

    _build_stubbed_modules()
    module_path = repo_root / "src" / "zoo" / "hgnet_v2_x.py"
    spec = importlib.util.spec_from_file_location("hgnet_v2_x", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to locate hgnet_v2_x module")
    module = importlib.util.module_from_spec(spec)
    sys.modules["hgnet_v2_x"] = module
    spec.loader.exec_module(module)
    return module.PPHGNetV2X6()


def _to_torch_tensor(value, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    else:
        if hasattr(value, "numpy"):
            value = value.numpy()
        tensor = torch.as_tensor(value)
    return tensor.to(dtype=reference.dtype)


def _map_key(torch_key: str) -> str | None:
    if torch_key.endswith("running_mean"):
        return torch_key.replace("running_mean", "bn._mean")
    if torch_key.endswith("running_var"):
        return torch_key.replace("running_var", "bn._variance")
    if torch_key.endswith("num_batches_tracked"):
        return None
    return torch_key


def convert(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]

    print(f"Loading Paddle checkpoint: {src_path}")
    paddle_state: Dict[str, object] = paddle.load(str(src_path))
    print(f"Loaded {len(paddle_state)} entries from Paddle checkpoint")

    model = _load_torch_hgnet(repo_root)
    torch_state = model.state_dict()

    converted = {}
    missing, unexpected = [], []

    for key, value in torch_state.items():
        paddle_key = _map_key(key)
        if paddle_key is None:
            converted[key] = value
            continue
        if paddle_key not in paddle_state:
            missing.append(paddle_key)
            converted[key] = value
            continue
        converted[key] = _to_torch_tensor(paddle_state[paddle_key], value)

    for paddle_key in paddle_state.keys():
        target_mean = paddle_key.replace("bn._mean", "running_mean")
        target_var = paddle_key.replace("bn._variance", "running_var")
        if paddle_key.endswith("bn._mean") and target_mean in torch_state:
            continue
        if paddle_key.endswith("bn._variance") and target_var in torch_state:
            continue
        if paddle_key not in torch_state:
            unexpected.append(paddle_key)

    model.load_state_dict(converted, strict=False)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': converted}, dst_path)
    print(f"Saved Torch checkpoint to: {dst_path} (key='model')")
    if missing:
        print(f"Warning: {len(missing)} Paddle keys were missing, kept Torch defaults for them.")
    if unexpected:
        print(f"Warning: {len(unexpected)} Paddle keys unused (e.g., optimizer entries).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Paddle PPHGNetV2 checkpoints to Torch format")
    parser.add_argument("--src", required=True, type=pathlib.Path, help="Path to .pdparams file")
    parser.add_argument("--dst", required=True, type=pathlib.Path, help="Output .pth file path")
    args = parser.parse_args()

    convert(args.src, args.dst)
