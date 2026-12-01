import json
import sys
from pathlib import Path

import torch

from musubi_tuner import hidream_o1_generate_image as cli
from musubi_tuner.hidream_o1 import hidream_o1_utils
from musubi_tuner.hidream_o1.pipeline import generate_image


def main(path: str) -> None:
    batch = json.loads(Path(path).read_text(encoding="utf-8"))
    first = batch["requests"][0]
    sys.argv = [cli.__file__, *batch["argv"], "--prompt", first["prompt"], "--save_path", first["save_path"]]
    args = cli.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    processor = hidream_o1_utils.load_processor(model_type=args.model_type)
    model = hidream_o1_utils.load_model(args.dit, dtype=cli.str_to_dtype(args.dtype), device=device,
                                        model_type=args.model_type)
    cli.merge_lora_weights(model, args, device)
    height, width = args.image_size
    for request in batch["requests"]:
        steps, guidance, shift, timesteps, scheduler = hidream_o1_utils.select_inference_schedule(
            args.model_type, len(request["ref_images"]), args.infer_steps, args.guidance_scale, args.flow_shift,
            args.editing_scheduler,
        )
        image = generate_image(
            model=model,
            processor=processor,
            prompt=request["prompt"],
            ref_image_paths=request["ref_images"],
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            shift=shift,
            timesteps_list=timesteps,
            scheduler_name=scheduler,
            seed=request["seed"],
            keep_original_aspect=args.keep_original_aspect,
            layout_bboxes=args.layout_bboxes,
            use_flash_attn=args.flash_attn,
        )
        image.save(request["save_path"])


if __name__ == "__main__":
    main(sys.argv[1])
