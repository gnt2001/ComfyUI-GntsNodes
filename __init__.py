from .LoadDiffutionModelAndLoras import LoadDiffutionModelAndLoras
from .ResizeImageByTotalPixels import ResizeImageByTotalPixels
from .MiniMaxH3TurboSampler import MiniMaxH3TurboSampler

# 节点映射
NODE_CLASS_MAPPINGS = {
    "LoadDiffutionModelAndLoras": LoadDiffutionModelAndLoras,
    "ResizeImageByTotalPixels": ResizeImageByTotalPixels,
    "MiniMaxH3TurboSampler": MiniMaxH3TurboSampler,
}

# 显示名称映射
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadDiffutionModelAndLoras": "Load Diffution Model And Loras",
    "ResizeImageByTotalPixels": "Resize Image By Total Pixels",
    "MiniMaxH3TurboSampler": "MiniMax-H3 Turbo Sampler (4-step)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]