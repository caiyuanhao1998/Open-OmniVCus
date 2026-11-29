import json
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile

from diffusers.utils import export_to_video
from imageio_ffmpeg import count_frames_and_secs
import numpy as np
from PIL import Image
import torch

from diffsynth.utils.data import VideoData
from diffsynth.utils.wan_14b import _move_tensor, _resolve_test_path


def build_validation_tasks(baseline_script, test_examples, output_path):
    build_tasks = runpy.run_path(str(baseline_script))["build_tasks_from_test_dir"]
    return [
        task
        for control in ("depth", "mask")
        for task in build_tasks(
            test_dir=_resolve_test_path(str(test_examples / control)),
            out_dir=str(output_path / control),
            negative_prompt="",
            seed=0,
            num_frames=49,
            height=480,
            width=832,
        )
    ]


@torch.inference_mode()
def evaluate_checkpoint(pipe, device, tasks, output_path, samples, on_video=None):
    marker = output_path / "complete.json"
    if marker.is_file():
        if all(Path(task.out_path).is_file() for task in tasks):
            return
        raise FileNotFoundError(f"Missing video after completed validation in {output_path}.")
    was_training = pipe.transformer.training
    was_tiled = pipe.vae.use_tiling
    pipe.transformer.eval()
    pipe.vae.enable_tiling()
    print(f"Validating checkpoint at {samples} samples on {len(tasks)} test examples.", flush=True)
    try:
        for index, task in enumerate(tasks, start=1):
            output = Path(task.out_path)
            if output.is_file():
                if on_video is not None:
                    on_video(output)
                continue
            video = VideoData(task.reference_video_path, height=task.height, width=task.width)
            frames = [video[i] for i in range(task.num_frames)]
            with Image.open(task.reference_image_path) as source:
                reference = source.convert("RGB").resize((task.width, task.height))
            embeddings, _ = pipe.encode_prompt(
                prompt=task.prompt, do_classifier_free_guidance=False, device=pipe.text_encoder.device,
            )
            result = pipe(
                video=frames,
                reference_images=reference,
                prompt_embeds=_move_tensor(embeddings, device),
                height=task.height,
                width=task.width,
                num_frames=task.num_frames,
                guidance_scale=1.0,
                num_inference_steps=6,
                generator=torch.Generator(device=device).manual_seed(task.seed),
                output_type="np",
            ).frames[0]
            if result.shape != (task.num_frames, task.height, task.width, 3) or not np.isfinite(result).all():
                raise ValueError(f"Invalid generated video for {task.reference_video_path}.")
            with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as file:
                temporary = Path(file.name)
            try:
                export_to_video(list(result), str(temporary), fps=15)
                decoded, _ = count_frames_and_secs(str(temporary))
                if decoded != task.num_frames:
                    raise ValueError(f"{temporary} decoded {decoded} frames, expected {task.num_frames}.")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Validation {index}/{len(tasks)} saved {output}", flush=True)
            if on_video is not None:
                on_video(output)
        pending = marker.with_suffix(".tmp")
        pending.write_text(json.dumps({"samples": samples, "videos": len(tasks)}) + "\n")
        pending.replace(marker)
        print(f"Validation complete for {samples} samples. Resuming training.", flush=True)
    finally:
        pipe.vae.use_tiling = was_tiled
        pipe.transformer.train(was_training)
