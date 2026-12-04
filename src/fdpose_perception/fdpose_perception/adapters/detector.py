"""Select one target instance for live pose registration."""

import sys


class TargetDetector:
    """TensorRT pipe detector; boxes only, SAM2 supplies the mask."""

    def __init__(self, weights, class_id, class_name=None):
        from .pipe_yolo import PipeYoloDetector

        self.pipe_engine = PipeYoloDetector(weights, class_id, class_name)

    def set_reference_box(self, box):
        self.pipe_engine.set_reference_box(box)

    def select_class(self, class_id, class_name=None):
        self.pipe_engine.select_class(class_id, class_name)

    def predict(self, bgr, confidence=0.50):
        return self.pipe_engine.predict(bgr, confidence)


class Sam2Segmenter:
    """SAM2.1 box-prompted mask refinement; builds the predictor lazily on CUDA."""

    def __init__(self, checkpoint, sam2_root):
        sys.path.insert(0, str(sam2_root))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hiera_s.yaml", str(checkpoint),
            device="cuda", apply_postprocessing=False,
        ))

    def segment_box(self, image, box):
        import torch

        with torch.inference_mode():
            self.predictor.set_image(image)
            try:
                masks, scores, _ = self.predictor.predict(box=box, multimask_output=False)
            finally:
                self.predictor.reset_predictor()
        return masks[0].astype(bool), float(scores[0])
