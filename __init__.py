from .image_nodes import ResizeImageByLongestEdgeEven
from .nodes import MiniMaxH3PromptEnhancerOllama
from .promptor_nodes import MiniMaxH3PromptorOllama, MiniMaxH3VisionAnalyzerOllama


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3PromptEnhancerOllama": MiniMaxH3PromptEnhancerOllama,
    "MiniMaxH3VisionAnalyzerOllama": MiniMaxH3VisionAnalyzerOllama,
    "MiniMaxH3PromptorOllama": MiniMaxH3PromptorOllama,
    "ResizeImageByLongestEdgeEven": ResizeImageByLongestEdgeEven,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3PromptEnhancerOllama": "MiniMax H3 Prompt Enhancer (Ollama)",
    "MiniMaxH3VisionAnalyzerOllama": "MiniMax H3 Vision Analyzer (Ollama)",
    "MiniMaxH3PromptorOllama": "MiniMax H3 Promptor (Ollama)",
    "ResizeImageByLongestEdgeEven": "Resize Image by Longest Edge (Even)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
