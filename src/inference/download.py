"""Verified local inference files. No raw checkpoint fallback."""
import json
from pinned import local


def download(ckpt_name):
    if not ckpt_name or not ckpt_name.endswith(".ckpt"):
        raise ValueError("A reviewed inference checkpoint is required")
    return str(local(ckpt_name))


def opt_config(options):
    from transformers import OPTConfig
    if options.pop("pretrained_model_name_or_path") != "facebook/opt-350m":
        raise ValueError("Unexpected configuration")
    values = json.loads(local("config.json").read_text())
    values.update(options)
    values.pop("n_positions", None)
    values.pop("torch_dtype", None)
    values["_attn_implementation"] = "sdpa"
    return OPTConfig.from_dict(values)
