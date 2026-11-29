import os
from pathlib import Path

import torch
from torch.utils._pytree import tree_map_only


def require_sharding_devices(count):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("--shard_model uses one process. Run the shell script with --shard_model or launch Python directly.")
    visible = torch.cuda.device_count()
    if visible < count:
        raise ValueError(f"--shard_model needs {count} visible CUDA devices for this run, found {visible}.")


def _move_tensor(value, device):
    if not isinstance(value, torch.Tensor) or value.device == device:
        return value
    if value.is_cuda and device.type == "cuda":
        # Use host staging to avoid relying on GPU peer-to-peer transfers.
        # Both copies participate in autograd when training.
        value = value.cpu()
    return value.to(device)


def _place_module(module, device, output_device=None):
    module.to(device)

    def move_inputs(_module, args, kwargs):
        return tree_map_only(torch.Tensor, lambda value: _move_tensor(value, device), (args, kwargs))

    module.register_forward_pre_hook(move_inputs, with_kwargs=True)
    if output_device is not None:
        def move_output(_module, _args, output):
            return tree_map_only(torch.Tensor, lambda value: _move_tensor(value, output_device), output)

        module.register_forward_hook(move_output)


def _place_branch(dit, vace, root_device, dit_devices, vace_devices):
    for name, module in dit.named_children():
        if name not in ("blocks", "head"):
            module.to(root_device)
    _place_module(dit.head, root_device)
    for index, block in enumerate(dit.blocks):
        device = dit_devices[index * len(dit_devices) // len(dit.blocks)]
        # Wan adds VACE residuals outside the DiT block, so those activations
        # must return to the device holding the residuals.
        output_device = root_device if index in vace.vace_layers_mapping else None
        _place_module(block, device, output_device)

    vace.vace_patch_embedding.to(root_device)
    for index, block in enumerate(vace.vace_blocks):
        device = vace_devices[index * len(vace_devices) // len(vace.vace_blocks)]
        output_device = root_device if index == len(vace.vace_blocks) - 1 else None
        _place_module(block, device, output_device)


def shard_wan_14b(pipe, *, training=False):
    """Place a CPU-loaded 14B VACE pipeline on GPUs within one process."""
    dual_denoisers = pipe.dit2 is not None
    count = 8 if training or dual_denoisers else 5
    require_sharding_devices(count)
    if pipe.dit is None or pipe.dit.dim != 5120 or pipe.vace is None or pipe.vram_management_enabled:
        raise ValueError("--shard_model requires a BF16 Wan 14B VACE pipeline without other offloading modes.")
    if dual_denoisers and (training or pipe.vace2 is None):
        raise ValueError("Train the Wan 2.2 high and low branches separately, and load both VACE branches for inference.")

    devices = [torch.device("cuda", index) for index in range(count)]
    root_device = devices[0]
    pipe.device = root_device
    pipe.device_type = "cuda"
    pipe.vae.to(root_device)
    _place_module(pipe.text_encoder, devices[-1], root_device)

    dit_devices = devices[1:4]
    vace_devices = devices[4:7] if training else dit_devices
    _place_branch(pipe.dit, pipe.vace, root_device, dit_devices, vace_devices)
    if dual_denoisers:
        low_devices = devices[4:7]
        _place_branch(pipe.dit2, pipe.vace2, root_device, low_devices, low_devices)


def _resolve_test_path(path):
    if not path:
        return path
    source = Path(path)
    if source.name in {"depth", "mask"} and (source / "single_subject").is_dir():
        return str(source / "single_subject")
    if not source.exists():
        for parent in source.parents:
            if parent.name in {"depth", "mask"}:
                alternative = parent / "single_subject" / source.relative_to(parent)
                if alternative.is_file():
                    return str(alternative)
                break
    return path


def resolve_test_paths(args):
    for name in ("ref_video", "ref_image", "input_txt", "test_dir"):
        if hasattr(args, name):
            setattr(args, name, _resolve_test_path(getattr(args, name)))
    return args


def parse_14b_inference_args(parser, *, sharding_devices):
    parser.add_argument("--shard_model", action="store_true", help="Run with one process and shard the Wan 14B pipeline across CUDA devices.")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    args = parser.parse_args()
    if args.num_inference_steps < 1:
        parser.error("--num_inference_steps must be positive.")
    if args.shard_model:
        try:
            require_sharding_devices(sharding_devices)
        except ValueError as error:
            parser.error(str(error))
    return resolve_test_paths(args)


def predict_sharded(model, dataloader):
    model.setup("predict")
    model.eval()
    for index, task in enumerate(dataloader):
        model.predict_step(task, index)
