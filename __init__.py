from .LoadDiffutionModelAndLoras import LoadDiffutionModelAndLoras
from .ResizeImageByTotalPixels import ResizeImageByTotalPixels

# 节点映射
NODE_CLASS_MAPPINGS = {
    "LoadDiffutionModelAndLoras": LoadDiffutionModelAndLoras,
    "ResizeImageByTotalPixels": ResizeImageByTotalPixels,
}

# 显示名称映射
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadDiffutionModelAndLoras": "Load Diffution Model And Loras",
    "ResizeImageByTotalPixels": "Resize Image By Total Pixels",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]