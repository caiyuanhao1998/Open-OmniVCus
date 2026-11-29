import argparse
from pathlib import Path

from diffsynth.utils.wan_14b import require_sharding_devices
from diffsynth.utils.wan_vace_fast import (
    EXAMPLE_DIRECTORY, EXAMPLES, MODEL_DIRECTORY, STEPS, WAN21_FAST, WAN22_FAST,
    example_directory, example_files, generate_video, load_inference_pipeline, read_prompt,
)


def main():
    parser = argparse.ArgumentParser(description="Test the published OmniVCus Fast 14B weights.")
    parser.add_argument("--model_path", type=Path, default=MODEL_DIRECTORY / WAN21_FAST)
    parser.add_argument("--model_path_low", type=Path, help="The low-noise expert for Wan2.2 Fast.")
    parser.add_argument("--common_model_path", type=Path, default=MODEL_DIRECTORY / WAN21_FAST)
    parser.add_argument("--ckpt", "--ckpt_high", type=Path, help="Fine-tuned VACE weights for the primary expert.")
    parser.add_argument("--ckpt_low", type=Path, help="Fine-tuned Wan2.2 low-noise VACE weights.")
    parser.add_argument("--test_dir", type=Path, default=EXAMPLE_DIRECTORY)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="Generate all Depth and Mask examples.")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num_frames", type=int, default=49)
    parser.add_argument("--num_inference_steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard_model", action="store_true", help="Use one process with sharded CUDA weights.")
    args = parser.parse_args()
    model = WAN22_FAST if args.model_path_low is not None else WAN21_FAST
    steps = STEPS[model] if args.num_inference_steps is None else args.num_inference_steps
    if min(args.width, args.height) < 16 or args.width % 16 or args.height % 16:
        parser.error("Height and width must be positive multiples of 16.")
    if args.num_frames < 1 or (args.num_frames - 1) % 4 or steps < 1:
        parser.error("The frame count must have the form 4k+1 and the step count must be positive.")
    try:
        require_sharding_devices(4)
    except ValueError as error:
        parser.error(str(error))

    tasks = []
    for kind, case in EXAMPLES[model].items():
        directory = example_directory(args.test_dir, kind)
        cases = sorted(folder for folder in directory.iterdir() if folder.is_dir()) if args.all else [directory / case]
        if not cases:
            parser.error(f"No examples found in {directory}.")
        for folder in cases:
            reference, control, prompt = example_files(folder)
            tasks.append((reference, control, read_prompt(prompt), args.out_dir / kind / f"{folder.name}.mp4"))
    pipe = load_inference_pipeline(
        args.model_path, model_path_low=args.model_path_low, common_model_path=args.common_model_path,
        ckpt=args.ckpt, ckpt_low=args.ckpt_low,
    )
    for index, (reference, control, prompt, output) in enumerate(tasks, start=1):
        generate_video(
            pipe, model, reference, control, prompt, output, width=args.width, height=args.height,
            frames=args.num_frames, steps=steps, seed=args.seed,
        )
        print(f"{index}/{len(tasks)} saved {output}", flush=True)


if __name__ == "__main__":
    main()
