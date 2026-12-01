import math
import torch
from torchvision.transforms.v2 import functional as TVF


class ResizeImageByTotalPixels:
    def __init__(self):
        self.NODE_NAME = "ResizeImageByTotalPixels"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "megapixels": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.2,
                        "max": 2.2,
                        "step": 0.01,
                    },
                ),
                "resolution_steps": (
                    ["8", "16", "32", "64"],
                    {"default": "32"},
                ),
                "keep_aspect": (
                    "BOOLEAN",
                    {"default": True},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("resized_image", "image_width", "image_height")
    FUNCTION = "resize"
    CATEGORY = "image/upscaling"

    def resize(self, image, megapixels, resolution_steps, keep_aspect=True):
        # image shape is [B, H, W, C]
        _, h, w, _ = image.shape
        target_pixels = megapixels * 1_000_000
        step = int(resolution_steps)

        # 1. 根据目标总像素与原始长宽比计算理想宽高
        aspect_ratio = w / h
        raw_w = math.sqrt(target_pixels * aspect_ratio)
        raw_h = math.sqrt(target_pixels / aspect_ratio)

        # 2. 对齐 resolution_steps 倍数
        final_w = max(step, int(round(raw_w / step) * step))
        final_h = max(step, int(round(raw_h / step) * step))

        # 转为 [B, C, H, W] 进行缩放
        img = image.permute(0, 3, 1, 2)

        if not keep_aspect:
            img = TVF.resize(
                img,
                size=[final_h, final_w],
                interpolation=TVF.InterpolationMode.LANCZOS,
                antialias=True,
            )
        else:
            # 严格保持长宽比：先缩放到完整覆盖 (final_w, final_h)，再居中裁剪
            crop_w = final_h * aspect_ratio
            if crop_w >= final_w:
                scaled_h = final_h
                scaled_w = max(final_w, int(round(crop_w)))
            else:
                scaled_w = final_w
                scaled_h = max(final_h, int(round(final_w / aspect_ratio)))

            img = TVF.resize(
                img,
                size=[scaled_h, scaled_w],
                interpolation=TVF.InterpolationMode.LANCZOS,
                antialias=True,
            )

            top = (scaled_h - final_h) // 2
            left = (scaled_w - final_w) // 2
            img = img[:, :, top : top + final_h, left : left + final_w]

        # 还原为 ComfyUI 的 [B, H, W, C]，并 clamp 防止 Lanczos 轻微过冲
        img = img.permute(0, 2, 3, 1).clamp(0.0, 1.0)

        return (img, final_w, final_h)