from .nodes import MiniMaxH3PromptEnhancerOllama
from .image_nodes import ResizeImageByLongestEdgeEven


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3PromptEnhancerOllama": MiniMaxH3PromptEnhancerOllama,
    "ResizeImageByLongestEdgeEven": ResizeImageByLongestEdgeEven,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3PromptEnhancerOllama": "MiniMax H3プロンプト強化（Ollama）",
    "ResizeImageByLongestEdgeEven": "画像を長辺に合わせてリサイズ（偶数）",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
