"""Portable Cahokia-weight format and minimal MLX loader."""

import hashlib
import json
from pathlib import Path

import mlx.core as mx

from cahokia.config import DEPTHS, PARAMETERS, ModelConfig
from cahokia.data.chat import CHAT_TEMPLATE, CHAT_TEMPLATE_SHA256
from cahokia.data.tokenizer import load_tokenizer
from cahokia.model import Cahokia

FORMAT = "cahokia-mlx-1"
RUNTIME_FILES = frozenset({
    "cahokia/__init__.py", "cahokia/config.py",
    "cahokia/data/__init__.py", "cahokia/data/tokenizer.py", "cahokia/data/chat.py",
    "cahokia/model/__init__.py", "cahokia/model/bundle.py",
    "cahokia/model/inference.py", "cahokia/model/bundle_cli.py",
    "cahokia/compute/__init__.py", "cahokia/compute/arithmetic.wasm",
})
PAYLOAD = RUNTIME_FILES | {"weights.safetensors", "tokenizer.json", "chat-template.txt", "requirements.txt"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["format"] != FORMAT or manifest["dtype"] != "bfloat16"
            or manifest["trainable_parameters"] != PARAMETERS or manifest["depth_options"] != list(DEPTHS)
            or manifest["chat_template_sha256"] != CHAT_TEMPLATE_SHA256
            or set(manifest["files"]) != PAYLOAD):
        raise ValueError("unsupported Cahokia model bundle")
    if not set(manifest["observed_training_depths"]) <= set(DEPTHS):
        raise ValueError("unknown recurrent depth in model bundle")
    if manifest["files"]["tokenizer.json"] != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer identity differs from bundle payload")
    for name in sorted(PAYLOAD):
        path = directory / name
        if path.is_symlink() or digest(path) != manifest["files"][name]:
            raise ValueError(f"invalid bundle payload: {name}")
    if (directory / "chat-template.txt").read_text() != CHAT_TEMPLATE:
        raise ValueError("exported chat template differs")
    return manifest


def load_bundle(directory):
    directory = Path(directory)
    manifest = read_manifest(directory)
    if not mx.metal.is_available():
        raise RuntimeError("Cahokia bundle inference requires Metal")
    mx.set_default_device(mx.gpu)
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    model = Cahokia(ModelConfig(**manifest["model"]))
    weights = mx.load(str(directory / "weights.safetensors"))
    shapes = model.parameter_inventory()
    if {key: value.shape for key, value in weights.items()} != shapes:
        raise ValueError("bundle tensor schema differs from the Cahokia inventory")
    if any(value.dtype != mx.bfloat16 for value in weights.values()):
        raise ValueError("bundle contains a non-BF16 tensor")
    model.load_weights(list(weights.items()))
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer, manifest
