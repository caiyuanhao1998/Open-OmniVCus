import argparse
from collections import defaultdict
from hashlib import file_digest
from itertools import islice
import math
from pathlib import Path
import time

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler

from diffsynth.core import UnifiedDataset
from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.utils.wan_14b import _move_tensor, require_sharding_devices
from diffsynth.utils.wan_vace_fast import (
    DTYPE, MODEL_DIRECTORY, VACE_PREFIXES, WAN21_FAST, WAN22_BOUNDARY, WAN22_FAST,
    ShardedWanVACEPipeline, load_wan21_fast, load_wan22_fast, place_transformer,
)
from diffsynth.utils.wan_vace_fast_checkpoint import load_snapshot, save_safetensors, write_snapshot
from diffsynth.utils.wan_vace_fast_validation import build_validation_tasks, evaluate_checkpoint


BASE_MODEL = "Wan-AI/Wan2.1-VACE-14B-diffusers"
BASE_REVISION = "db79b90c60bbb45ceec9e41b9d5a4df934538ac4"
PHANTOM_REPO = "vrgamedevgirl84/Wan14BT2VFusioniX"
PHANTOM_REVISION = "b9793a1f84727f2f69bdffecc2f50f0abfa746a6"
PHANTOM_WEIGHT = "FusionX_LoRa/Phantom_Wan_14B_FusionX_LoRA.safetensors"
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 8
DATA_KEYS = ("video", "vace_video", "vace_reference_image")


def load_base_pipeline(model_path):
    revision = {"revision": BASE_REVISION} if model_path == BASE_MODEL else {}
    vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32, **revision)
    pipe = ShardedWanVACEPipeline.from_pretrained(model_path, vae=vae, torch_dtype=DTYPE, **revision)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=2.0)
    return pipe


def load_fast_pipeline(model_path, phantom_lora):
    pipe = load_base_pipeline(model_path)
    if phantom_lora is None:
        pipe.load_lora_weights(
            PHANTOM_REPO, weight_name=PHANTOM_WEIGHT, revision=PHANTOM_REVISION, adapter_name="phantom",
        )
    else:
        pipe.load_lora_weights(str(phantom_lora), adapter_name="phantom")
    adapter_layers = sum("phantom" in getattr(layer, "lora_A", {}) for layer in pipe.transformer.modules())
    if adapter_layers == 0:
        raise ValueError("The Phantom adapter did not match any transformer layers.")
    print(f"Loaded Phantom adapter on {adapter_layers} layers.", flush=True)
    return pipe


def place_fast_pipeline(pipe, *, dtype=None):
    require_sharding_devices(8)
    devices = [torch.device("cuda", index) for index in range(8)]
    root = devices[0]
    torch.cuda.set_device(root)
    pipe.vae.to(root)
    pipe.text_encoder.to(devices[7])

    place_transformer(pipe.transformer, root, devices[1:4], devices[4:7], dtype=dtype)
    return root


def make_dataset(args):
    dataset = UnifiedDataset(
        base_path=str(args.dataset_base_path),
        metadata_path=str(args.dataset_metadata_path),
        data_file_keys=DATA_KEYS,
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=str(args.dataset_base_path),
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
    )
    for index, row in enumerate(dataset.data, start=2):
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"Missing prompt on CSV line {index}.")
        for key in DATA_KEYS:
            value = row.get(key)
            awaiting_labels = getattr(args, "label_ready_dir", None) is not None and key != "video"
            if not isinstance(value, str) or (not awaiting_labels and not (args.dataset_base_path / value).is_file()):
                raise FileNotFoundError(f"Missing {key} file on CSV line {index}: {value}")
    return dataset


def wait_for_part(ready_dir, part):
    marker = ready_dir / f"{part}.json"
    failure = ready_dir / "failed.json"
    if not marker.is_file():
        print(f"Waiting for verified labels for {part}.", flush=True)
    while not marker.is_file():
        if failure.is_file():
            raise RuntimeError(f"Label preparation failed: {failure.read_text()}")
        time.sleep(5)


def training_samples(args, dataset, offset):
    ready_dir = getattr(args, "label_ready_dir", None)
    groups = defaultdict(list)
    if ready_dir is None:
        groups[None] = list(range(len(dataset)))
    else:
        for index, row in enumerate(dataset.data):
            video, image = (Path(row[name]).parts for name in DATA_KEYS[1:])
            if (
                video[:2] != ("T2V_data", "label")
                or len(video) < 4
                or image[:3] != video[:3]
                or not video[2].startswith("part_")
            ):
                raise ValueError(f"Invalid published label paths on row {index + 2}.")
            groups[video[2]].append(index)

    order = torch.Generator().manual_seed(args.seed)
    workers = torch.Generator().manual_seed(args.seed)
    for _ in range(args.num_epochs):
        for part in sorted(groups):
            indices = groups[part]
            permutation = torch.randperm(len(indices), generator=order).tolist()
            if offset >= len(indices):
                offset -= len(indices)
                continue
            if part is not None:
                wait_for_part(ready_dir, part)
            subset = torch.utils.data.Subset(dataset, [indices[index] for index in permutation[offset:]])
            loader = torch.utils.data.DataLoader(
                subset, batch_size=None, num_workers=args.dataset_num_workers, generator=workers,
                collate_fn=lambda sample: sample,
            )
            yield from loader
            offset = 0


@torch.no_grad()
def prepare_training_sample(pipe, sample, args, device):
    available = min(len(sample["video"]), len(sample["vace_video"]))
    if not available:
        raise ValueError("The training pair contains an empty video.")
    frames = available - (available - 1) % 4

    embeddings, _ = pipe.encode_prompt(
        prompt=sample["prompt"], do_classifier_free_guidance=False, device=pipe.text_encoder.device,
        max_sequence_length=512 if getattr(args, "expert", None) else 226,
    )
    embeddings = _move_tensor(embeddings, device).to(dtype=DTYPE)
    video, mask, references = pipe.preprocess_conditions(
        video=sample["vace_video"][:frames], reference_images=sample["vace_reference_image"],
        height=args.height, width=args.width, num_frames=frames, dtype=pipe.vae.dtype, device=device,
    )
    video_condition = pipe.prepare_video_latents(video, mask, references, device=device)
    control_latents = torch.cat((video_condition, pipe.prepare_masks(mask, references)), dim=1).to(dtype=DTYPE)

    target_video = pipe.video_processor.preprocess_video(sample["video"][:frames], args.height, args.width)
    target_video = target_video.to(device=device, dtype=pipe.vae.dtype)
    target = pipe.vae.encode(target_video).latent_dist.mode().float()
    shape = (1, pipe.vae.config.z_dim, 1, 1, 1)
    mean = target.new_tensor(pipe.vae.config.latents_mean).view(shape)
    std = target.new_tensor(pipe.vae.config.latents_std).view(shape)
    target = (target - mean) / std
    reference_count = len(references[0])
    reference_latents = video_condition[:, :target.shape[1], :reference_count]
    target = torch.cat((reference_latents, target), dim=2)
    return target, control_latents, embeddings


def training_loss(pipe, schedule, sample, args, device, *, timesteps=None):
    target, control, embeddings = prepare_training_sample(pipe, sample, args, device)
    timesteps = schedule.timesteps if timesteps is None else timesteps
    timestep = timesteps[torch.randint(len(timesteps), (1,))]
    noise = torch.randn_like(target)
    input_latents = schedule.add_noise(target, noise, timestep)
    target_velocity = schedule.training_target(target, noise, timestep)
    with torch.autograd.graph.save_on_cpu(), torch.autocast("cuda", dtype=DTYPE):
        prediction = pipe.transformer(
            hidden_states=input_latents.to(dtype=DTYPE),
            timestep=timestep.to(device),
            encoder_hidden_states=embeddings,
            control_hidden_states=control,
            return_dict=False,
        )[0]
        weight = schedule.training_weight(timestep).to(device)
        return torch.nn.functional.mse_loss(prediction.float(), target_velocity) * weight


def save_vace_checkpoint(parameters, output_path, step, accumulation_steps, *, args=None):
    checkpoint = output_path / f"vace-step-{step:06d}.safetensors"
    state = {name: param.detach().cpu().contiguous() for name, param in parameters.items()}
    metadata = {
        "gradient_accumulation_steps": str(accumulation_steps),
        "optimizer_steps": str(step),
    }
    if args is not None and getattr(args, "merged_model", False):
        metadata.update(base_model=str(args.model_path), expert=args.expert or "single")
    else:
        metadata.update(base_model=BASE_MODEL, phantom_adapter=f"{PHANTOM_REPO}/{PHANTOM_WEIGHT}")
    save_safetensors(checkpoint, state, metadata)
    print(f"Saved {checkpoint}", flush=True)


def run_checkpoint_validation(args, pipe, device, samples):
    test_dir = getattr(args, "validation_test_dir", None)
    if test_dir is None:
        return
    baseline = Path(__file__).with_name("validate_full") / "Wan2.1-VACE-14B_tensor_parallel_all.py"
    path = args.output_path / "validation" / f"samples-{samples:06d}"
    tasks = build_validation_tasks(baseline, test_dir, path)
    with torch.random.fork_rng(devices=range(8)):
        evaluate_checkpoint(pipe, device, tasks, path, samples)


def checkpoint_configuration(args):
    keys = (
        "model_path", "phantom_lora", "dataset_base_path", "label_ready_dir",
        "height", "width", "num_frames", "seed", "learning_rate", "num_epochs", "save_steps",
        "validation_test_dir",
    )
    configuration = {key: str(getattr(args, key)) for key in keys}
    with args.dataset_metadata_path.open("rb") as stream:
        configuration["dataset_sha256"] = file_digest(stream, "sha256").hexdigest()
    configuration["accumulation"] = args.gradient_accumulation_steps
    if getattr(args, "merged_model", False):
        configuration["merged_model"] = True
        configuration["expert"] = args.expert
        if args.expert:
            configuration["common_model_path"] = str(args.common_model_path)
    if args.fp32_master_weights:
        configuration["fp32_master_weights"] = True
    return configuration


def train(args, dataset, update_count):
    accumulation = args.gradient_accumulation_steps
    expert = getattr(args, "expert", None)
    torch.manual_seed(args.seed)
    if expert:
        pipe = load_wan22_fast(args.model_path, args.common_model_path)
    elif getattr(args, "merged_model", False):
        pipe = load_wan21_fast(args.model_path)
    else:
        pipe = load_fast_pipeline(args.model_path, args.phantom_lora)
    pipe.vae.requires_grad_(False).eval()
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(False).train()
    device = place_fast_pipeline(pipe, dtype=DTYPE if expert else None)
    parameters = {
        name: param for name, param in pipe.transformer.named_parameters()
        if name.startswith(VACE_PREFIXES) and ".lora_" not in name
    }
    for param in parameters.values():
        param.requires_grad_(True)
    pipe.transformer.enable_gradient_checkpointing()

    schedule = FlowMatchScheduler("Wan")
    schedule.set_timesteps(schedule.num_train_timesteps, training=True)
    timesteps = schedule.timesteps
    if expert:
        high = timesteps >= WAN22_BOUNDARY * schedule.num_train_timesteps
        timesteps = timesteps[high if expert == "high" else ~high]
        print(
            f"Training the {expert}-noise expert on timesteps "
            f"{timesteps.min().item():.2f}–{timesteps.max().item():.2f}.",
            flush=True,
        )
    master_weights = None
    optimizer_parameters = parameters
    if args.fp32_master_weights:
        master_weights = {
            name: torch.nn.Parameter(param.detach().to(device="cpu", dtype=torch.float32, copy=True))
            for name, param in parameters.items()
        }
        optimizer_parameters = master_weights
    optimizer = torch.optim.AdamW(
        optimizer_parameters.values(), lr=args.learning_rate, foreach=False, fused=args.fp32_master_weights,
    )
    archive = None
    offset = 0
    if getattr(args, "checkpoint_deltas", False):
        archive = args.output_path / "checkpoints"
        archive.mkdir(exist_ok=True)
        base = archive / "base-vace.safetensors"
        configuration = checkpoint_configuration(args)
        if args.resume:
            step, offset = load_snapshot(
                archive, base, parameters, optimizer, configuration, master_weights=master_weights,
            )
            if offset != step * accumulation:
                raise ValueError("The saved sample count does not match the optimizer step.")
            print(f"Loaded training state at optimizer step {step}, {offset} samples.", flush=True)
            run_checkpoint_validation(args, pipe, device, offset)
        else:
            initial = {name: param.detach().cpu().contiguous() for name, param in parameters.items()}
            save_safetensors(base, initial)
            del initial

    samples = training_samples(args, dataset, offset)
    micro_batch_count = update_count * accumulation
    if offset > micro_batch_count:
        raise ValueError("The saved sample count exceeds the requested training length.")
    print(
        f"Training {len(parameters)} VACE tensors on {micro_batch_count} microbatches "
        f"with accumulation {accumulation}. Starting after {offset} samples.",
        flush=True,
    )

    optimizer.zero_grad(set_to_none=True)
    accumulated_loss = 0.0
    for micro_step, sample in enumerate(islice(samples, micro_batch_count - offset), start=offset + 1):
        loss = training_loss(pipe, schedule, sample, args, device, timesteps=timesteps)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss on microbatch {micro_step}: {value}")
        (loss / accumulation).backward()
        accumulated_loss += value
        print(f"Microbatch {micro_step}/{micro_batch_count}, loss {value:.8g}", flush=True)
        if micro_step % accumulation:
            continue

        for name, param in parameters.items():
            if param.grad is None or not torch.isfinite(param.grad).all().item():
                raise FloatingPointError(f"Missing or non-finite accumulated gradient for {name}")
        if master_weights is not None:
            for name, param in parameters.items():
                master_weights[name].grad = param.grad.to(device="cpu", dtype=torch.float32)
                param.grad = None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if master_weights is not None:
            with torch.no_grad():
                for name, param in parameters.items():
                    param.copy_(master_weights[name])
        step = micro_step // accumulation
        mean_loss = accumulated_loss / accumulation
        print(f"Optimizer step {step}/{update_count}, mean loss {mean_loss:.8g}", flush=True)
        accumulated_loss = 0.0
        if step == update_count or (args.save_steps and step % args.save_steps == 0):
            if archive is None:
                save_vace_checkpoint(parameters, args.output_path, step, accumulation, args=args)
            else:
                snapshot = write_snapshot(
                    archive, step, micro_step, base, parameters, optimizer, configuration,
                    master_weights=master_weights,
                )
                print(f"Saved {snapshot} at {micro_step} samples.", flush=True)
            run_checkpoint_validation(args, pipe, device, micro_step)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the VACE layers of a Wan Fast 14B model on OmniVCus pairs.")
    parser.add_argument("--model_path", help="Diffusers model repository or local model directory.")
    parser.add_argument("--phantom_lora", type=Path, help="Local copy of the Space's Phantom LoRA.")
    parser.add_argument("--merged_model", action="store_true", help="Load the published Fast weights with LoRA already fused.")
    parser.add_argument("--expert", choices=("high", "low"), help="Train the specified Wan2.2 Fast expert.")
    parser.add_argument("--common_model_path", type=Path, default=MODEL_DIRECTORY / WAN21_FAST,
                        help="Local tokenizer, text encoder and VAE for Wan2.2.")
    parser.add_argument("--shard_model", action="store_true", help="Use one process with eight visible CUDA devices.")
    parser.add_argument("--dataset_base_path", type=Path, required=True)
    parser.add_argument("--dataset_metadata_path", type=Path, required=True, help="OmniVCus pairing CSV.")
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=17)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=DEFAULT_GRADIENT_ACCUMULATION_STEPS,
        help="Number of input pairs per optimizer update. Set to 1 to update after each pair.",
    )
    parser.add_argument("--max_steps", type=int, help="Maximum number of optimizer updates.")
    parser.add_argument("--save_steps", type=int, default=0, help="Interval between checkpoints in optimizer updates.")
    parser.add_argument("--checkpoint_deltas", action="store_true", help="Archive lossless VACE deltas and save resumable optimizer state.")
    parser.add_argument(
        "--fp32_master_weights", action="store_true",
        help="Update FP32 weights and AdamW state on the CPU, keeping BF16 weights on the GPUs.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in the output directory.")
    parser.add_argument("--label_ready_dir", type=Path, help="Wait for prepared parts of the published pairing CSV.")
    parser.add_argument("--validation_test_dir", type=Path, help="Validate Wan2.1 on the Depth and Mask test set after each save.")
    parser.add_argument("--dataset_num_workers", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.merged_model = args.merged_model or args.expert is not None
    if args.model_path is None:
        if args.expert:
            args.model_path = str(MODEL_DIRECTORY / f"{WAN22_FAST}-{args.expert}")
        else:
            args.model_path = str(MODEL_DIRECTORY / WAN21_FAST) if args.merged_model else BASE_MODEL
    if args.merged_model and args.phantom_lora is not None:
        parser.error("--phantom_lora is only used with the original, unfused Wan2.1 model.")
    if min(args.height, args.width) < 16 or args.height % 16 or args.width % 16:
        parser.error("Height and width must be positive multiples of 16.")
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        parser.error("The frame count must have the form 4k+1.")
    if args.num_epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Epochs and maximum optimizer steps must be positive.")
    if args.gradient_accumulation_steps < 1:
        parser.error("Gradient accumulation steps must be positive.")
    if args.learning_rate <= 0 or args.save_steps < 0 or args.dataset_num_workers < 0:
        parser.error("Use a positive learning rate and nonnegative save interval and worker count.")
    if args.resume and not args.checkpoint_deltas:
        parser.error("--resume requires --checkpoint_deltas.")
    if args.label_ready_dir is not None and not args.label_ready_dir.is_dir():
        parser.error("--label_ready_dir must be an existing directory.")
    if args.validation_test_dir is not None and not args.validation_test_dir.is_dir():
        parser.error("--validation_test_dir must be an existing directory.")
    if args.expert and args.validation_test_dir is not None:
        parser.error("Use test_2.2_fast_14B.sh with the trained expert checkpoint and its companion for validation.")
    try:
        require_sharding_devices(8)
    except ValueError as error:
        parser.error(str(error))

    dataset = make_dataset(args)
    micro_batch_count = len(dataset) * args.num_epochs
    accumulation = args.gradient_accumulation_steps
    update_count = micro_batch_count // accumulation
    if args.max_steps is not None:
        update_count = min(update_count, args.max_steps)
    if not update_count:
        parser.error(f"Provide at least {accumulation} microbatches across the requested epochs.")
    skipped = micro_batch_count - update_count * accumulation
    if skipped:
        print(f"Using {update_count} full accumulation windows, skipping {skipped} remaining microbatches.", flush=True)
    args.output_path.mkdir(parents=True, exist_ok=True)
    if not args.resume and (
        any(args.output_path.glob("vace-step-*.safetensors")) or (args.output_path / "checkpoints").exists()
    ):
        parser.error("Choose a fresh output directory for this training run.")
    train(args, dataset, update_count)


if __name__ == "__main__":
    main()
