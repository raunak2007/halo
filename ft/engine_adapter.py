#!/usr/bin/env python
"""A saved attention LoRA adapter of Inkling-2-Mini as the directory vLLM loads (hub module names, scaling folded into
B), through the same Halo functions ``halo run export-engine-adapter`` uses. That tool refuses Mini by family, since no
Halo run has served Mini's adapters; this path still checks every adapted module's hub name against the base
checkpoint's keys, and the eval of the served adapter is the check that the engine applies it.

    python /ftcode/ft/engine_adapter.py --adapter /ft/runs/<run>/final --out /ft/runs/<run>/engine-adapter
"""

import argparse
import logging
from pathlib import Path

from halo.checkpoint.adapters import (
    find_adapter_weight_file,
    is_expert_lora_key,
    read_adapter_config,
    read_adapter_file,
)
from halo.checkpoint.reading import checkpoint_module_paths
from halo.checkpoint.tools.adapter_merge import load_base_for_adapter
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
from halo.trainers.grpo.rollout.adapter_sync import (
    build_adapter_serving,
    build_engine_adapter,
    hub_spellings_absent_from_checkpoint,
)
from halo.weight_sync.adapter_directory import publish_adapter_directory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("engine_adapter")


def export(adapter_dir: str, output_dir: str) -> Path:
    config = read_adapter_config(adapter_dir)
    base_path, revision = config["base_model_name_or_path"], config.get("revision")

    def build_base(path: str, *, excuse_task_head: bool):
        build_config = resolve_build_config(path, revision=revision, trust_remote_code=False)
        return instantiate_on_meta(
            path,
            resolve_auto_model_class(build_config, text_only=False),
            build_config,
            trust_remote_code=False,
            config_only=True,
            revision=revision,
        )

    base = load_base_for_adapter(adapter_dir, base_path, build_base, excuse_task_head=True, log=logger.info).model
    weight_file = find_adapter_weight_file(adapter_dir)
    if weight_file is None:
        raise FileNotFoundError(f"{adapter_dir} holds no adapter weight file")
    state = read_adapter_file(weight_file)
    if unserved := sorted(key for key in state if is_expert_lora_key(key) or ".lora_" not in key):
        raise ValueError(
            f"{adapter_dir} holds tensors besides attention LoRA ({', '.join(unserved[:3])}): this path converts "
            f"attention adapters only; train with the recipe's attention targets."
        )
    module_names = sorted({key.rpartition(".lora_")[0] for key in state})
    stored = checkpoint_module_paths(base_path, revision=revision)
    if stored is None:
        raise RuntimeError(f"cannot read {base_path}'s checkpoint keys to check the adapter's hub names against")
    if unheld := hub_spellings_absent_from_checkpoint(base, module_names, stored):
        name, path = next(iter(unheld.items()))
        raise ValueError(
            f"{len(unheld)} adapted module(s) have no tensor in {base_path} under their hub name ({name} -> {path})"
        )
    wire, engine_config = build_engine_adapter(base, build_adapter_serving(config, module_names), state, {})
    output = Path(output_dir).absolute()
    published = publish_adapter_directory(output.parent, output.name, wire, engine_config)
    logger.info(f"wrote {len(wire)} tensors to {published}: {engine_config}")
    return published


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    export(args.adapter, args.out)


if __name__ == "__main__":
    main()
