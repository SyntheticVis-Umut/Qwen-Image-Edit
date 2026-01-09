import argparse
import os

import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen-Image-Edit-2511")
    parser.add_argument("--input1", required=True, help="Path to first input image")
    parser.add_argument("--input2", required=True, help="Path to second input image")
    parser.add_argument("--prompt", required=True, help="Edit prompt")
    parser.add_argument(
        "--output",
        default="output_image_edit_2511.png",
        help="Output image path",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Number of inference steps",
    )
    parser.add_argument(
        "--true-cfg-scale",
        type=float,
        default=4.0,
        help="True CFG scale",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Guidance scale",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch_dtype,
    )
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=None)

    image1 = Image.open(args.input1)
    image2 = Image.open(args.input2)

    inputs = {
        "image": [image1, image2],
        "prompt": args.prompt,
        "generator": torch.manual_seed(args.seed),
        "true_cfg_scale": args.true_cfg_scale,
        "negative_prompt": " ",
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "num_images_per_prompt": 1,
    }
    with torch.inference_mode():
        output = pipeline(**inputs)

    output_image = output.images[0]
    output_image.save(args.output)
    print("image saved at", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
