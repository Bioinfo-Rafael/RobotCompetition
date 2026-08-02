from __future__ import annotations

import argparse
import contextlib
import gc
import io
import shutil
import sys
from pathlib import Path

from config_utils import ConfigError, get, load_yaml_config, resolve_project_path


PROCESSOR_PATTERNS = [
    "policy_preprocessor.json",
    "policy_preprocessor*.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor*.safetensors",
]
VLM_ASSET_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge a LeRobot v0.6.0 SmolVLA LoRA checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--base-model")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config, _ = load_yaml_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    steps = get(config, "training.steps")
    training_dir = resolve_project_path(get(config, "output.training_dir"))
    checkpoint = resolve_project_path(
        args.checkpoint or training_dir / "checkpoints" / f"{steps:06d}" / "pretrained_model"
    )
    output = resolve_project_path(args.output or get(config, "output.merged_model_dir"))
    base_model = Path(args.base_model).expanduser().resolve() if args.base_model else None
    print(f"checkpoint={checkpoint}")
    print(f"base_model={base_model or '<pinned model snapshot resolved at runtime>'}")
    print(f"output={output}")
    if args.dry_run:
        print("DRY RUN OK: no checkpoint was loaded or written.")
        return 0
    if not (checkpoint / "adapter_model.safetensors").is_file():
        print(f"LoRA adapter not found: {checkpoint / 'adapter_model.safetensors'}", file=sys.stderr)
        return 2
    if base_model is None or not (base_model / "model.safetensors").is_file():
        print("--base-model must point to the pinned base-model snapshot", file=sys.stderr)
        return 2
    if output.exists():
        print(f"Refusing to overwrite existing output: {output}", file=sys.stderr)
        return 2

    try:
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from safetensors import safe_open
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as exc:
        print(f"LeRobot/PEFT export dependencies are missing: {exc}", file=sys.stderr)
        return 2

    merge_config = PreTrainedConfig.from_pretrained(checkpoint)
    merge_config.device = "cpu"
    merge_config.pretrained_path = str(base_model)
    merge_config.use_peft = False
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        base_policy = SmolVLAPolicy.from_pretrained(base_model, config=merge_config, strict=False)
        peft_policy = PeftModel.from_pretrained(
            base_policy,
            checkpoint,
            is_trainable=False,
            torch_device="cpu",
        )
        merged_policy = peft_policy.merge_and_unload(safe_merge=True)

    output.mkdir(parents=True)
    merged_policy.config.use_peft = False
    merged_policy.config.pretrained_path = None
    merged_policy.config.push_to_hub = False
    merged_policy.config.repo_id = None
    merged_policy.config.device = None
    merged_policy.config.load_vlm_weights = False
    merged_policy.config.vlm_model_name = get(config, "model.vlm_repo_id")
    merged_policy.save_pretrained(output)
    for pattern in PROCESSOR_PATTERNS:
        for source in checkpoint.glob(pattern):
            shutil.copy2(source, output / source.name)

    # SmolVLA still constructs AutoConfig/AutoProcessor/AutoTokenizer when
    # load_vlm_weights=False. Bundle only their small, pinned assets—not the VLM
    # weight files—so a clean-cache submission can start offline.
    vlm_snapshot = Path(
        snapshot_download(
            repo_id=get(config, "model.vlm_repo_id"),
            revision=get(config, "model.vlm_revision"),
            allow_patterns=VLM_ASSET_FILES,
        )
    )
    vlm_assets = output / "vlm_assets"
    vlm_assets.mkdir()
    missing_vlm_assets = []
    for name in VLM_ASSET_FILES:
        source = vlm_snapshot / name
        if source.is_file():
            shutil.copy2(source, vlm_assets / name)
        else:
            missing_vlm_assets.append(name)
    if missing_vlm_assets:
        raise RuntimeError(f"Pinned VLM snapshot is missing: {', '.join(missing_vlm_assets)}")

    weights = output / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as handle:
        if any("lora_" in key.lower() for key in handle.keys()):
            raise RuntimeError("LoRA parameters remain after merge")
    del peft_policy, base_policy, merged_policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Merged model saved: {output}")
    print(f"Bundled offline VLM assets: {vlm_assets}")
    print("TODO before submission: verify clean-cache startup and LeRobot/Python compatibility on the remote GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
