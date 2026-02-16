from .ResizeImageByTotalPixels import ResizeImageByTotalPixels
from .RandomStringGenerator import RandomStringGenerator

# 合并所有的节点映射
NODE_CLASS_MAPPINGS = {
    "ResizeImageByTotalPixels": ResizeImageByTotalPixels,
    "RandomStringGenerator": RandomStringGenerator
}

# 合并所有的显示名称映射
NODE_DISPLAY_NAME_MAPPINGS = {
    "ResizeImageByTotalPixels": "Resize Image By Total Pixels",
    "RandomStringGenerator": "Random String Generator (8-bit+)"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]