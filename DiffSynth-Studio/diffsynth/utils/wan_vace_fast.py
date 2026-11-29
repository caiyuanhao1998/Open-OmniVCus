from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
from diffusers import (
    AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler,
    WanVACEPipeline, WanVACETransformer3DModel,
)
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, UMT5EncoderModel

from diffsynth.utils.data import VideoData
from diffsynth.utils.wan_14b import _move_tensor, _place_module, _resolve_test_path, require_sharding_devices


WAN21_FAST = "Wan2.1-OmniVCus-Fast-14B"
WAN22_FAST = "Wan2.2-OmniVCus-Fast-14B"
MODEL_DIRECTORY = Path("models/OmniVCus")
EXAMPLE_DIRECTORY = Path("data/examples/omnivcus")
EXAMPLES = {WAN21_FAST: {"depth": "33", "mask": "65"}, WAN22_FAST: {"depth": "11", "mask": "38"}}
STEPS = {WAN21_FAST: 6, WAN22_FAST: 4}
FPS = {WAN21_FAST: 15, WAN22_FAST: 16}
WAN22_BOUNDARY = 0.875
VACE_PREFIXES = ("vace_patch_embedding.", "vace_blocks.")
DTYPE = torch.bfloat16


class ShardedWanVACEPipeline(WanVACEPipeline):
    @property
    def _execution_device(self):
        return self.vae.device

    def _get_t5_prompt_embeds(self, *args, device=None, **kwargs):
        embeddings = super()._get_t5_prompt_embeds(*args, device=self.text_encoder.device, **kwargs)
        return _move_tensor(embeddings, device or self._execution_device)


class WanEuler(FlowMatchEulerDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        sigmas = torch.linspace(1, 0, num_inference_steps + 1)[:-1].tolist()
        super().set_timesteps(device=device, sigmas=sigmas)


def load_wan21_fast(model_path):
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.float32, local_files_only=True,
    )
    pipe = ShardedWanVACEPipeline.from_pretrained(
        model_path, vae=vae, torch_dtype=DTYPE, local_files_only=True, low_cpu_mem_usage=True,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=2.0)
    return pipe


def load_wan22_fast(model_path, common_model_path, model_path_low=None):
    common = Path(common_model_path)
    model = WanVACETransformer3DModel.from_pretrained(
        model_path, torch_dtype=DTYPE, local_files_only=True, low_cpu_mem_usage=True,
    )
    low = None
    if model_path_low is not None:
        low = WanVACETransformer3DModel.from_pretrained(
            model_path_low, torch_dtype=DTYPE, local_files_only=True, low_cpu_mem_usage=True,
        )
    return ShardedWanVACEPipeline(
        transformer=model, transformer_2=low, boundary_ratio=WAN22_BOUNDARY if low is not None else None,
        vae=AutoencoderKLWan.from_pretrained(common / "vae", torch_dtype=torch.float32, local_files_only=True),
        text_encoder=UMT5EncoderModel.from_pretrained(
            common / "text_encoder", torch_dtype=DTYPE, local_files_only=True,
        ).eval(),
        tokenizer=AutoTokenizer.from_pretrained(common / "tokenizer", local_files_only=True),
        scheduler=WanEuler(num_train_timesteps=1000, shift=5.0),
    )


def place_transformer(transformer, root, dit_devices, vace_devices, *, dtype=None):
    for name, layer in transformer.named_children():
        if name not in {"blocks", "vace_blocks"}:
            layer.to(device=root, dtype=dtype)
    table = transformer.scale_shift_table
    transformer.scale_shift_table = torch.nn.Parameter(
        table.detach().to(device=root, dtype=dtype), requires_grad=table.requires_grad,
    )
    for index, block in enumerate(transformer.blocks):
        needs_root = index in transformer.config.vace_layers or index == len(transformer.blocks) - 1
        device = dit_devices[index * len(dit_devices) // len(transformer.blocks)]
        _place_module(block.to(dtype=dtype), device, root if needs_root else None)
    for index, block in enumerate(transformer.vace_blocks):
        device = vace_devices[index * len(vace_devices) // len(transformer.vace_blocks)]
        _place_module(block.to(dtype=dtype), device, root)


@torch.no_grad()
def load_vace_checkpoint(transformer, checkpoint):
    expected = {name: param for name, param in transformer.named_parameters() if name.startswith(VACE_PREFIXES)}
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        if set(weights.keys()) != expected.keys():
            raise ValueError(f"VACE tensor names do not match {checkpoint}")
        for name, param in expected.items():
            if weights.get_slice(name).get_shape() != list(param.shape):
                raise ValueError(f"VACE tensor shape mismatch for {name} in {checkpoint}")
        for name, param in expected.items():
            param.copy_(weights.get_tensor(name))


def load_inference_pipeline(model_path, *, model_path_low=None, common_model_path=MODEL_DIRECTORY / WAN21_FAST,
                            ckpt=None, ckpt_low=None):
    require_sharding_devices(4)
    if ckpt_low is not None and model_path_low is None:
        raise ValueError("--ckpt_low requires a low-noise model.")
    dual = model_path_low is not None
    pipe = (
        load_wan22_fast(model_path, common_model_path, model_path_low)
        if dual else load_wan21_fast(model_path)
    )
    if ckpt is not None:
        load_vace_checkpoint(pipe.transformer, ckpt)
    if ckpt_low is not None:
        load_vace_checkpoint(pipe.transformer_2, ckpt_low)
    count = 8 if torch.cuda.device_count() >= 8 else 4
    devices = [torch.device("cuda", index) for index in range(count)]
    pipe.vae.to(devices[0])
    pipe.vae.enable_tiling()
    pipe.text_encoder.to(devices[-1])
    if count == 4:
        placement = [device for device, share in zip(devices, (5, 6, 6, 3)) for _ in range(share)]
        placements = (placement, placement)
    else:
        placements = (devices[1:4], devices[4:7])
    models = (pipe.transformer, pipe.transformer_2) if dual else (pipe.transformer,)
    for model, locations in zip(models, placements):
        model.eval().requires_grad_(False)
        place_transformer(model, devices[0], locations, locations, dtype=DTYPE if dual else None)
    return pipe


def example_directory(test_dir, kind):
    return Path(_resolve_test_path(Path(test_dir) / kind))


def example_files(case_directory):
    files = [file for file in case_directory.iterdir() if file.is_file()]
    result = []
    for extensions in ({".png", ".jpg", ".jpeg", ".webp"}, {".mp4"}, {".txt"}):
        matches = [file for file in files if file.suffix.lower() in extensions]
        if len(matches) != 1:
            raise ValueError(f"Expected one file of type {extensions} in {case_directory}")
        result.append(matches[0])
    return tuple(result)


def read_prompt(path):
    return Path(path).read_text(encoding="utf-8").replace("IMG1 ", "").strip()


@torch.inference_mode()
def generate_video(pipe, model, reference, control, prompt, output, *, width, height, frames, steps, seed,
                   progress=None):
    if not prompt.strip():
        raise ValueError("Enter a video prompt.")
    if progress is not None:
        progress(0.10, desc="Reading the inputs")
    with Image.open(reference) as image:
        reference = ImageOps.exif_transpose(image).convert("RGB").resize((width, height))
    source = VideoData(str(control), height=height, width=width)
    try:
        controls = [source[index] for index in range(frames)]
    except IndexError as error:
        raise ValueError(f"The control video must contain at least {frames} frames.") from error
    finally:
        del source

    dual = model == WAN22_FAST

    def report_step(_pipe, index, _timestep, tensors):
        if progress is not None:
            progress(
                0.20 + 0.70 * (index + 1) / steps,
                desc="Decoding video" if index + 1 == steps else f"Denoising · step {index + 1} of {steps}",
            )
        return tensors

    if progress is not None:
        progress(0.20, desc="Encoding the prompt and control video")
    video = pipe(
        prompt=prompt.strip(), video=controls, reference_images=reference, width=width, height=height,
        num_frames=frames, num_inference_steps=steps, guidance_scale=1.0,
        guidance_scale_2=1.0 if dual else None, max_sequence_length=512 if dual else 226,
        generator=torch.Generator(device="cpu" if dual else pipe.vae.device).manual_seed(seed),
        output_type="np", callback_on_step_end=report_step, callback_on_step_end_tensor_inputs=[],
    ).frames[0]
    if video.shape != (frames, height, width, 3) or not np.isfinite(video).all():
        raise ValueError("The model returned an invalid video.")
    if progress is not None:
        progress(0.98, desc="Saving MP4")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        export_to_video(video, str(partial), fps=FPS[model])
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return output
