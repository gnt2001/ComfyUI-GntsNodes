import torch
import torch.nn.functional as F
import math
#from torchvision.transforms.v2 import functional as TVF

class ResizeImageByTotalPixels:
    def __init__(self):
        self.NODE_NAME = "ResizeImageByTotalPixels"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "total_pixels": ("INT", {"default": 614400, "min": 345600, "max": 2073600, "step": 1}),
                "padding": ("INT", {"default": 16, "min": 1, "max": 64, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("resized_image", "image_width", "image_height")
    FUNCTION = "resize"
    CATEGORY = "image/upscaling"

    def resize(self, image, total_pixels, padding):
        # image shape is [B, H, W, C]
        _, h, w, _ = image.shape
        
        # 1. 计算当前总像素和缩放比例
        # 设缩放系数为 s, 则 (w*s) * (h*s) = total_pixels
        # s^2 = total_pixels / (w*h)
        current_pixels = w * h
        scale = math.sqrt(total_pixels / current_pixels)
        
        # 2. 计算初步缩放后的尺寸
        new_w = w * scale
        new_h = h * scale
        
        # 3. 对齐 padding (向上取整到 padding 的倍数)
        final_w = int(round(new_w / padding) * padding)
        final_h = int(round(new_h / padding) * padding)
        
        # 4. 执行缩放 (PyTorch 期望 [B, C, H, W])
        img = image.permute(0, 3, 1, 2)
        img = F.interpolate(img, size=(final_h, final_w), mode='bicubic', align_corners=False, antialias=True)
        #img = TVF.resize(img, size=[final_h, final_w], interpolation=TVF.InterpolationMode.LANCZOS, antialias=True)
        img = img.permute(0, 2, 3, 1)
        
        return (img, final_w, final_h)
