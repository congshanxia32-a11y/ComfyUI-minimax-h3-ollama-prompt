import torch
import torch.nn.functional as F


class ResizeImageByLongestEdgeEven:
    """Resize an IMAGE by its longest edge and align both dimensions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "longer_edge": (
                    "INT",
                    {"default": 720, "min": 64, "max": 8192, "step": 2},
                ),
                "multiple": (
                    "INT",
                    {
                        "default": 32,
                        "min": 2,
                        "max": 256,
                        "step": 2,
                        "tooltip": "MiniMax H3 requires width and height to be multiples of 32.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("images", "width", "height")
    FUNCTION = "resize_image"
    CATEGORY = "MiniMax H3/Preprocess"

    def resize_image(self, images, longer_edge=720, multiple=2):
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must be a ComfyUI IMAGE tensor with shape [B,H,W,C]")

        multiple = max(2, int(multiple))
        longer_edge = max(multiple, int(longer_edge))
        longer_edge = max(multiple, (longer_edge // multiple) * multiple)

        _, source_height, source_width, _ = images.shape
        source_longer_edge = max(source_height, source_width)
        scale = longer_edge / source_longer_edge

        target_width = max(multiple, int(round(source_width * scale)))
        target_height = max(multiple, int(round(source_height * scale)))

        # Keep the requested longest edge and align the short edge downward.
        if source_width >= source_height:
            target_width = longer_edge
            target_height = max(multiple, (target_height // multiple) * multiple)
        else:
            target_height = longer_edge
            target_width = max(multiple, (target_width // multiple) * multiple)

        if target_height == source_height and target_width == source_width:
            return images, target_width, target_height

        nchw = images.permute(0, 3, 1, 2)
        resized = F.interpolate(
            nchw,
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.permute(0, 2, 3, 1), target_width, target_height
