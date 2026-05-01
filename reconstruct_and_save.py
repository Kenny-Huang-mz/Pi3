import argparse
import glob
import math
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from pi3.models.pi3x import Pi3X
from pi3.utils.geometry import depth_edge, recover_intrinsic_from_rays_d, se3_inverse


def list_images(image_folder: str):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]
    image_names = []
    for ext in exts:
        image_names.extend(glob.glob(os.path.join(image_folder, ext)))
    return sorted(image_names)


def reorder_images(image_names, refer=None, shuffle_seed=None):
    if len(image_names) <= 1:
        return image_names

    if refer is None:
        refer_idx = 0
    else:
        refer_idx = refer - 1
        if refer_idx < 0 or refer_idx >= len(image_names):
            raise ValueError(f"--refer out of range: {refer}, total images: {len(image_names)}")

    refer_image = image_names[refer_idx]
    remaining_images = image_names[:refer_idx] + image_names[refer_idx + 1 :]

    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(remaining_images)

    return [refer_image] + remaining_images


def compute_target_size(width, height, pixel_limit=255000):
    scale = math.sqrt(pixel_limit / (width * height)) if width * height > 0 else 1.0
    target_w, target_h = width * scale, height * scale
    k, m = round(target_w / 14), round(target_h / 14)
    while (k * 14) * (m * 14) > pixel_limit:
        if k / m > target_w / target_h:
            k -= 1
        else:
            m -= 1
    return max(1, k) * 14, max(1, m) * 14


def load_images_from_paths(image_names, device, pixel_limit=255000):
    if not image_names:
        raise ValueError("No images found.")

    pil_images = [Image.open(path).convert("RGB") for path in image_names]
    first_img = pil_images[0]
    target_w, target_h = compute_target_size(*first_img.size, pixel_limit=pixel_limit)
    to_tensor = transforms.ToTensor()

    tensor_list = []
    for img in pil_images:
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        tensor_list.append(to_tensor(resized))

    imgs = torch.stack(tensor_list, dim=0)[None].to(device)
    return imgs, (target_h, target_w)


def load_video_frames(video_path, interval, device, pixel_limit=255000):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video file: {video_path}")

    sources = []
    frame_names = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            sources.append(Image.fromarray(rgb_frame))
            frame_names.append(f"frame_{frame_idx:06d}.png")
        frame_idx += 1
    cap.release()

    if not sources:
        raise ValueError(f"No frames sampled from video: {video_path}")

    target_w, target_h = compute_target_size(*sources[0].size, pixel_limit=pixel_limit)
    to_tensor = transforms.ToTensor()
    tensor_list = []
    for img in sources:
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        tensor_list.append(to_tensor(resized))

    imgs = torch.stack(tensor_list, dim=0)[None].to(device)
    return imgs, frame_names, (target_h, target_w)


def load_inputs(data_path, device, interval, max_images=None, refer=None, shuffle_seed=None):
    if os.path.isdir(data_path):
        image_names = list_images(data_path)
        if max_images is not None:
            image_names = image_names[:max_images]
        if not image_names:
            raise ValueError(f"No images found in {data_path}")
        image_names = reorder_images(image_names, refer=refer, shuffle_seed=shuffle_seed)
        imgs, hw = load_images_from_paths(image_names, device=device)
        return imgs, image_names, hw

    if data_path.lower().endswith(".mp4"):
        if interval < 0:
            interval = 10
        imgs, frame_names, hw = load_video_frames(data_path, interval=interval, device=device)
        if max_images is not None:
            imgs = imgs[:, :max_images]
            frame_names = frame_names[:max_images]
        return imgs, frame_names, hw

    raise ValueError(f"Unsupported path: {data_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Pi3X reconstruction and save outputs to npz.")
    parser.add_argument(
        "--image_folder",
        type=str,
        default=None,
        help="Input image folder. Kept for VGGT-style compatibility.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Image folder or .mp4 video. If omitted, uses --image_folder.",
    )
    parser.add_argument("--out_path", type=str, required=True, help="Path to save result npz.")
    parser.add_argument("--max_images", type=int, default=None, help="Use only the first N inputs.")
    parser.add_argument(
        "--refer",
        type=int,
        default=None,
        help="Put the selected image first (1-based). Pi3 itself does not require a reference frame.",
    )
    parser.add_argument(
        "--shuffle_seed",
        type=int,
        default=None,
        help="Shuffle non-reference images with a fixed seed.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=-1,
        help="Frame sampling interval for videos. Default: 10 for video, ignored for image folders.",
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Optional local checkpoint path.")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device.")
    parser.add_argument(
        "--save_ply",
        type=str,
        default=None,
        help="Optional path to also save a filtered point cloud as .ply.",
    )
    args = parser.parse_args()

    data_path = args.data_path or args.image_folder
    if data_path is None:
        raise ValueError("You must provide --image_folder or --data_path.")

    device = torch.device(args.device)
    interval = args.interval
    if interval < 0 and data_path.lower().endswith(".mp4"):
        interval = 10

    print(f"Using device: {device}")
    imgs, image_names, (height, width) = load_inputs(
        data_path,
        device=device,
        interval=interval,
        max_images=args.max_images,
        refer=args.refer,
        shuffle_seed=args.shuffle_seed,
    )
    print(f"Loaded {len(image_names)} images")
    print(f"Tensor shape: {tuple(imgs.shape)}")

    print("Loading model...")
    if args.ckpt is not None:
        model = Pi3X(use_multimodal=False).eval()
        if args.ckpt.endswith(".safetensors"):
            from safetensors.torch import load_file

            weight = load_file(args.ckpt)
        else:
            weight = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(weight, strict=False)
        model.disable_multimodal()
    else:
        model = Pi3X.from_pretrained("yyfz233/Pi3X").eval()
        model.disable_multimodal()
    model = model.to(device)

    print("Running inference...")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        autocast_ctx = torch.amp.autocast("cuda", dtype=dtype)
    else:
        autocast_ctx = torch.amp.autocast("cpu", enabled=False)

    with torch.no_grad():
        with autocast_ctx:
            res = model(imgs=imgs)

    conf_prob = torch.sigmoid(res["conf"][..., 0])
    non_edge = ~depth_edge(res["local_points"][..., 2], rtol=0.03)
    default_mask = torch.logical_and(conf_prob > 0.1, non_edge)
    rays_d = torch.nn.functional.normalize(res["local_points"], dim=-1)
    intrinsics = recover_intrinsic_from_rays_d(rays_d, force_center_principal_point=True)
    depth = res["local_points"][..., 2:3]
    extrinsic = se3_inverse(res["camera_poses"])[..., :3, :]
    refer_frame_num = args.refer if args.refer is not None else 1

    print("Saving results...")
    save_dict = {
        "image_names": np.array(image_names),
        "refer_frame_num": np.array(refer_frame_num, dtype=np.int32),
        "images": imgs[0].detach().cpu().numpy(),
        "world_points": res["points"][0].detach().cpu().numpy(),
        "world_points_conf": conf_prob[0].detach().cpu().numpy(),
        "depth": depth[0].detach().cpu().numpy(),
        "depth_conf": conf_prob[0].detach().cpu().numpy(),
        "extrinsic": extrinsic[0].detach().cpu().numpy(),
        "intrinsic": intrinsics[0].detach().cpu().numpy(),
        "points": res["points"][0].detach().cpu().numpy(),
        "local_points": res["local_points"][0].detach().cpu().numpy(),
        "conf": res["conf"][0, ..., 0].detach().cpu().numpy(),
        "conf_prob": conf_prob[0].detach().cpu().numpy(),
        "default_mask": default_mask[0].detach().cpu().numpy(),
        "camera_poses": res["camera_poses"][0].detach().cpu().numpy(),
        "intrinsics": intrinsics[0].detach().cpu().numpy(),
        "height": np.array(height, dtype=np.int32),
        "width": np.array(width, dtype=np.int32),
    }

    out_dir = os.path.dirname(args.out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(args.out_path, **save_dict)
    print(f"Saved npz to: {args.out_path}")

    if args.save_ply is not None:
        from pi3.utils.basic import write_ply

        mask = default_mask[0]
        ply_dir = os.path.dirname(args.save_ply)
        if ply_dir:
            os.makedirs(ply_dir, exist_ok=True)
        write_ply(
            res["points"][0][mask].detach().cpu(),
            imgs[0].permute(0, 2, 3, 1)[mask].detach().cpu(),
            args.save_ply,
        )
        print(f"Saved filtered ply to: {args.save_ply}")


if __name__ == "__main__":
    main()
