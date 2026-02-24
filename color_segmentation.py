"""
Color-Based Segmentation for Object Detection
Author: huybq19
Description:
    Detect object based on color range in HSV space.
    Returns bounding box, mask, and runtime.
"""

import time
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional, List
import cv2
import numpy as np
from tqdm import tqdm

INPUT_DIR = Path("val2017")
OUTPUT_DIR = Path("output")


@dataclass
class DetectionResult:
    bounding_box: Optional[Tuple[int, int, int, int]]
    mask: np.ndarray
    runtime_ms: float


class ColorSegmenter:
    """
    Perform color-based object detection using HSV thresholding.
    """

    def __init__(
        self,
        lower_hsv: Tuple[int, int, int],
        upper_hsv: Tuple[int, int, int],
        kernel_size: int = 5,
    ) -> None:
        """
        Args:
            lower_hsv: Lower HSV bound.
            upper_hsv: Upper HSV bound.
            kernel_size: Morphological kernel size.
        """
        self.lower_hsv = np.array(lower_hsv, dtype=np.uint8)
        self.upper_hsv = np.array(upper_hsv, dtype=np.uint8)
        self.kernel = np.ones((kernel_size, kernel_size), np.uint8)

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Detect object in image.

        Args:
            image: Input BGR image.

        Returns:
            DetectionResult containing bounding box, mask and runtime.
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        start_time = time.perf_counter()

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)

        # Remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bounding_box = None

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)

            if cv2.contourArea(largest_contour) > 100:  # why: avoid tiny noise
                x, y, w, h = cv2.boundingRect(largest_contour)
                bounding_box = (x, y, w, h)

        end_time = time.perf_counter()
        runtime_ms = (end_time - start_time) * 1000

        return DetectionResult(
            bounding_box=bounding_box,
            mask=mask,
            runtime_ms=runtime_ms,
        )


def draw_detection(
    image: np.ndarray,
    detection: DetectionResult,
) -> np.ndarray:
    """
    Draw bounding box on image.
    """
    output = image.copy()

    if detection.bounding_box:
        x, y, w, h = detection.bounding_box
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return output


def get_image_paths(directory: Path) -> List[Path]:
    """
    List all jpg image paths
    """
    return sorted(list(directory.glob("*.jpg")))


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # HSV range for detecting red color.
    # In OpenCV, Hue ∈ [0,179], and red lies near both ends of the hue circle.
    # Here we use the lower red range (0–10) to capture bright red tones.
    # S >= 120 removes low-saturation colors (e.g., gray/white noise).
    # V >= 70 removes very dark regions (shadow areas).
    # Note: For more robust red detection, an additional range (170–179) should be combined.
    lower_red = (0, 120, 70)
    upper_red = (10, 255, 255)

    segmenter = ColorSegmenter(lower_red, upper_red)

    image_paths = get_image_paths(INPUT_DIR)

    if not image_paths:
        raise ValueError("No images found in input directory.")

    total_runtime = 0.0
    successful_detections = 0
    processed_images = 0

    global_start = time.perf_counter()

    for img_path in tqdm(image_paths, desc="Processing images", unit="img"):
        image = cv2.imread(str(img_path))

        if image is None:
            continue  # why: skip unreadable image

        processed_images += 1

        detection = segmenter.detect(image)
        total_runtime += detection.runtime_ms

        if detection.bounding_box is not None:
            successful_detections += 1

        stem = img_path.stem

        mask_path = OUTPUT_DIR / f"{stem}_mask.png"
        cv2.imwrite(str(mask_path), detection.mask)

        output_image = draw_detection(image, detection)
        output_path = OUTPUT_DIR / img_path.name
        cv2.imwrite(str(output_path), output_image)

    global_end = time.perf_counter()

    total_time = global_end - global_start
    avg_runtime = total_runtime / processed_images if processed_images > 0 else 0.0

    print("\n========== Batch Detection Report ==========")
    print(f"Total images found: {len(image_paths)}")
    print(f"Images processed: {processed_images}")
    print(f"Successful detections: {successful_detections}")
    print(
        f"Detection rate: {successful_detections / processed_images:.2%}"
        if processed_images
        else "Detection rate: 0%"
    )
    print(f"Average runtime per image: {avg_runtime:.2f} ms")
    print(f"Total wall time: {total_time:.2f} s")
    print(f"Results saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
