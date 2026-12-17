import argparse
from pathlib import Path

import cv2


SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {input_path.suffix}")
        return [input_path]

    if input_path.is_dir():
        images = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if images:
            return images
        raise ValueError(f"No supported images found in {input_path}")

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def compress_image(image_path: Path, output_path: Path, quality: int, max_side: int | None) -> tuple[tuple[int, int], tuple[int, int]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")

    original_height, original_width = image.shape[:2]
    if max_side is not None and max(original_height, original_width) > max_side:
        scale = max_side / max(original_height, original_width)
        width = max(1, round(original_width * scale))
        height = max(1, round(original_height * scale))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    success, encoded = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not success:
        raise RuntimeError(f"Could not encode image: {image_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(encoded.tobytes())
    return (original_width, original_height), (image.shape[1], image.shape[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create JPEG copies for image-compression testing; originals are unchanged."
    )
    parser.add_argument("input", type=Path, help="Image file or folder of images")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output folder (default: a sibling folder named <input>_compressed)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=93,
        help="JPEG quality from 1 to 100 (default: 93)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        help="Optional maximum image side in pixels; images are not resized by default",
    )
    args = parser.parse_args()

    if not 1 <= args.quality <= 100:
        parser.error("--quality must be between 1 and 100")
    if args.max_side is not None and args.max_side < 1:
        parser.error("--max-side must be a positive integer")

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else (
        input_path.parent / f"{input_path.stem}_compressed"
        if input_path.is_file()
        else input_path.parent / f"{input_path.name}_compressed"
    )
    images = collect_images(input_path)

    for image_path in images:
        output_path = output_dir / f"{image_path.stem}_q{args.quality}.jpg"
        original_size, output_size = compress_image(
            image_path, output_path, args.quality, args.max_side
        )
        input_bytes = image_path.stat().st_size
        output_bytes = output_path.stat().st_size
        print(
            f"{image_path.name}: {original_size[0]}x{original_size[1]} -> "
            f"{output_size[0]}x{output_size[1]}, {input_bytes:,} -> "
            f"{output_bytes:,} bytes ({output_path})"
        )


if __name__ == "__main__":
    main()
