from .ResizeImageByTotalPixels import ResizeImageByTotalPixels

# 节点映射
NODE_CLASS_MAPPINGS = {
    "ResizeImageByTotalPixels": ResizeImageByTotalPixels
}

# 显示名称映射
NODE_DISPLAY_NAME_MAPPINGS = {
    "ResizeImageByTotalPixels": "Resize Image By Total Pixels"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]