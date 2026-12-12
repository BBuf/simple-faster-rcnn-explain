"""Keep the standalone RPN import independent of VGG16 and CuPy on Python 3.7+."""

import sys

__all__ = ["FasterRCNNVGG16"]

if sys.version_info < (3, 7):
    # Legacy Python has no module-level __getattr__.
    from model.faster_rcnn_vgg16 import FasterRCNNVGG16
else:
    def __getattr__(name):
        if name == "FasterRCNNVGG16":
            from model.faster_rcnn_vgg16 import FasterRCNNVGG16
            return FasterRCNNVGG16
        raise AttributeError(name)
