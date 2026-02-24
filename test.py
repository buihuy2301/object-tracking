"""
Batch detection for Color-Based Segmentation.
Run detection on all images in val2017 and save results to output/.
"""

import time
from pathlib import Path
from typing import List
import cv2
import numpy as np

from color_segmentation import ColorSegmenter, draw_detection


INPUT_DIR = Path("val2017")
OUTPUT_DIR = Path("output")


def get_image_paths(directory: Path) -> List[Path]:
    return sorted([p for p in directory.glob("*.jpg")])


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Example: red color range (adjust as needed)
    lower_red = (0, 120, 70)
    upper_red = (10, 255, 255)

    segmenter = ColorSegmenter(lower_red, upper_red)

    image_paths = get_image_paths(INPUT_DIR)

    if not image_paths:
        raise ValueError("No images found in input directory.")

    total_runtime = 0.0
    successful_detections = 0

    global_start = time.perf_counter()

    for img_path in image_paths:
        image = cv2.imread(str(img_path))

        if image is None:
            continue  # why: skip corrupted image

        detection = segmenter.detect(image)

        total_runtime += detection.runtime_ms

        if detection.bounding_box is not None:
            successful_detections += 1

        output_image = draw_detection(image, detection)

        output_path = OUTPUT_DIR / img_path.name
        cv2.imwrite(str(output_path), output_image)

    global_end = time.perf_counter()

    total_images = len(image_paths)
    avg_runtime = total_runtime / total_images

    print("========== Batch Detection Report ==========")
    print(f"Total images: {total_images}")
    print(f"Successful detections: {successful_detections}")
    print(f"Average runtime per image: {avg_runtime:.2f} ms")
    print(f"Total processing time: {(global_end - global_start):.2f} s")
    print("Results saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()