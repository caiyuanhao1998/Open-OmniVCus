import argparse
from pathlib import Path
from uuid import uuid4

import gradio as gr
import torch

from diffsynth.utils.wan_vace_fast import (
    EXAMPLE_DIRECTORY, EXAMPLES, MODEL_DIRECTORY, STEPS, WAN21_FAST, WAN22_FAST,
    example_directory, example_files, generate_video, load_inference_pipeline, read_prompt,
)


ROOT = Path(__file__).resolve().parent
RESOLUTIONS = {"832 × 480": (832, 480), "640 × 368": (640, 368), "512 × 288": (512, 288)}
DEFAULT_RESOLUTION = "832 × 480"
DEFAULT_FRAMES = 49


def create_demo(model_dir, test_dir, out_dir):
    def example(model, kind, *, required=True):
        number = EXAMPLES[model][kind]
        folder = example_directory(test_dir, kind) / number
        try:
            reference, control, prompt = example_files(folder)
            media = (str(reference), str(control), read_prompt(prompt))
        except (OSError, ValueError) as error:
            if required:
                raise gr.Error(f"Could not load {kind} {number} from {folder}.") from error
            media = (None, None, "")
        return (*media, DEFAULT_RESOLUTION, DEFAULT_FRAMES, STEPS[model], 0)

    def button_label(model, kind):
        return f"{kind.capitalize()} {EXAMPLES[model][kind]}"

    def select_model(model):
        return (
            *example(model, "depth", required=False),
            gr.update(value=button_label(model, "depth")), gr.update(value=button_label(model, "mask")), None,
        )

    active_model = None
    pipe = None

    def generate(reference, control, prompt, resolution, frames, steps, seed, model, progress=gr.Progress()):
        nonlocal active_model, pipe
        if not reference or not control or not (prompt or "").strip():
            raise gr.Error("Provide a reference image, a control video, and a prompt.")
        width, height = RESOLUTIONS[resolution]
        try:
            if active_model != model:
                active_model, pipe = None, None
                torch.cuda.empty_cache()
                progress(0, desc=f"Loading {model}")
                if model == WAN22_FAST:
                    pipe = load_inference_pipeline(
                        model_dir / f"{WAN22_FAST}-high", model_path_low=model_dir / f"{WAN22_FAST}-low",
                        common_model_path=model_dir / WAN21_FAST,
                    )
                else:
                    pipe = load_inference_pipeline(model_dir / WAN21_FAST)
                active_model = model
                pipe.set_progress_bar_config(disable=True)
            return str(generate_video(
                pipe, model, reference, control, prompt, out_dir / f"{uuid4().hex}.mp4",
                width=width, height=height, frames=int(frames), steps=int(steps), seed=int(seed), progress=progress,
            ))
        except (OSError, ValueError) as error:
            raise gr.Error(str(error)) from error

    start_reference, start_control, start_prompt, *_ = example(WAN21_FAST, "depth", required=False)
    with gr.Blocks(title="OmniVCus Fast", analytics_enabled=False) as demo:
        gr.Markdown("# OmniVCus Fast")
        selected = gr.Radio([WAN21_FAST, WAN22_FAST], value=WAN21_FAST, label="Model")
        with gr.Row():
            with gr.Column(min_width=280):
                with gr.Row():
                    depth = gr.Button(button_label(WAN21_FAST, "depth"), size="sm")
                    mask = gr.Button(button_label(WAN21_FAST, "mask"), size="sm")
                with gr.Row():
                    reference = gr.Image(start_reference, label="Reference image", type="filepath", height=196)
                    control = gr.Video(start_control, label="Depth or mask video", height=196)
                prompt = gr.Textbox(start_prompt, label="Prompt", lines=2)
            with gr.Column(min_width=280):
                generated = gr.Video(
                    label="Generated video", format="mp4", autoplay=True, interactive=False,
                    height=338, elem_id="generated-video",
                )
        with gr.Row():
            submit = gr.Button("Generate video 🎬", variant="primary", elem_id="generate-video")
            with gr.Accordion("Advanced settings", open=False):
                resolution = gr.Dropdown(list(RESOLUTIONS), value=DEFAULT_RESOLUTION, label="Resolution")
                frames = gr.Slider(9, DEFAULT_FRAMES, value=DEFAULT_FRAMES, step=4, label="Frames")
                steps = gr.Slider(1, 10, value=STEPS[WAN21_FAST], step=1, label="Denoising steps")
                seed = gr.Number(0, precision=0, minimum=0, maximum=2**32 - 1, label="Seed")

        inputs = [reference, control, prompt, resolution, frames, steps, seed]
        depth.click(lambda model: example(model, "depth"), selected, inputs, queue=False)
        mask.click(lambda model: example(model, "mask"), selected, inputs, queue=False)
        selected.input(select_model, selected, [*inputs, depth, mask, generated], queue=False)
        submit.click(generate, [*inputs, selected], generated, show_progress="full", show_progress_on=[generated])
    return demo.queue(default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description="Run the OmniVCus Fast Gradio demo locally.")
    parser.add_argument("--model_dir", type=Path, default=ROOT / MODEL_DIRECTORY)
    parser.add_argument("--test_dir", type=Path, default=ROOT / EXAMPLE_DIRECTORY)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results_video/OmniVCus/gradio_fast")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    create_demo(args.model_dir, args.test_dir, args.out_dir).launch(
        server_port=args.port, allowed_paths=[str(args.test_dir.resolve()), str(args.out_dir.resolve())],
    )


if __name__ == "__main__":
    main()
