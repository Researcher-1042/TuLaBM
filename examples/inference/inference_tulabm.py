import argparse
import logging
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import yaml
import cv2

from lbm.inference import evaluate, get_model_from_checkpoint

PATH = os.path.dirname(os.path.abspath(__file__))
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def resize_to_256(x):
    if x.shape[0] == 256 and x.shape[1] == 256:
        return x.astype(np.float32)

    return cv2.resize(
        x.astype(np.float32),
        (256, 256),
        interpolation=cv2.INTER_LINEAR
    )


def center_crop_240(x, target_size=240):
    h, w = x.shape
    sh = (h - target_size) // 2
    sw = (w - target_size) // 2
    return x[sh: sh + target_size, sw: sw + target_size]


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--ckpt_path", type=str, required=True)
parser.add_argument("--source_dir", required=True)
parser.add_argument("--target_dir", default=None)
parser.add_argument("--mask_dir", default=None)
parser.add_argument("--final_dir", required=True)
parser.add_argument("--num_inference_steps", type=int, default=1)
args = parser.parse_args()


def load_lbm_model_path(ckpt_path: str):
    ckpt_path = os.path.abspath(ckpt_path)

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    if not ckpt_path.endswith(".ckpt"):
        raise ValueError(f"Provided file is not a .ckpt file: {ckpt_path}")

    logger.info(f"Loading checkpoint: {ckpt_path}")

    model = get_model_from_checkpoint(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device="cuda"
    )

    model.eval()
    return model


@torch.no_grad()
def run_single_slice(
    model,
    img_path,
    target_dir,
    mask_dir,
    out_pred_dir,
    out_gt_dir,
    out_mask_dir,
):

    stem = img_path.stem.replace(".source", "")
    src_img = Image.open(img_path).convert("L")

    out_pred_dir.mkdir(parents=True, exist_ok=True)
    if out_gt_dir:
        out_gt_dir.mkdir(parents=True, exist_ok=True)
    if out_mask_dir:
        out_mask_dir.mkdir(parents=True, exist_ok=True)

    src_rgb = src_img.convert("RGB")
    out_img = evaluate(model, src_rgb, args.num_inference_steps)
    out_img = out_img.convert("L")
    out_np = np.array(out_img, dtype=np.float32) / 255.0

    out_256 = resize_to_256(out_np)

    Image.fromarray((out_256 * 255).astype(np.uint8)).save(
        out_pred_dir / f"{stem}.png"
    )

    if target_dir:
        tgt_name = f"{stem}.target.png"
        tgt_path = target_dir / tgt_name
        if tgt_path.exists():
            tgt_img = Image.open(tgt_path).convert("L")
            tgt_np = np.array(tgt_img, dtype=np.float32) / 255.0
            tgt_256 = resize_to_256(tgt_np)

            Image.fromarray((tgt_256 * 255).astype(np.uint8)).save(
                out_gt_dir / f"{stem}.png"
            )

    if mask_dir:
        mask_name = f"{stem}.mask.png"
        mask_path = mask_dir / mask_name
        if mask_path.exists():
            mask_img = Image.open(mask_path)
            mask_np = np.array(mask_img, dtype=np.uint8)

            if mask_np.shape[0] == 256 and mask_np.shape[1] == 256:
                mask_256 = mask_np
            else:
                mask_256 = cv2.resize(
                    mask_np,
                    (256, 256),
                    interpolation=cv2.INTER_NEAREST
                )

            Image.fromarray(mask_256.astype(np.uint8)).save(
                out_mask_dir / f"{stem}.png"
            )


def main():

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    for key, value in cfg.items():
        if hasattr(args, key):
            setattr(args, key, value)

    model = load_lbm_model_path(args.ckpt_path)

    src_dir = Path(args.source_dir)
    tgt_dir = Path(args.target_dir) if args.target_dir else None
    mask_dir = Path(args.mask_dir) if args.mask_dir else None

    out_root = Path(args.final_dir)
    pred_dir = out_root / "output"
    gt_dir = out_root / "target" if tgt_dir else None
    mask_out_dir = out_root / "mask" if mask_dir else None

    images = sorted(src_dir.glob("*.source.png"))
    print("Number of images:", len(images))

    total_time = 0.0

    for img_path in images:
        slice_time = run_single_slice(
            model,
            img_path,
            tgt_dir,
            mask_dir,
            pred_dir,
            gt_dir,
            mask_out_dir,
        )
        total_time += slice_time

    if len(images) > 0:
        avg_time = total_time / len(images)
        print("\n========== Inference Summary ==========")
        print(f"Total Images: {len(images)}")
        print(f"Total Time: {total_time:.4f} sec")
        print("=======================================\n")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()