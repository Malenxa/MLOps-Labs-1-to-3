"""
Main CLI entry point for image classification and preprocessing.
"""

from pathlib import Path
import sys

import click
from PIL import Image, UnidentifiedImageError

from mylib.image_classifier import (
    grayscale_image,
    predict_image,
    resize_image,
    rotate_image,
)


def _open_image(image_path: str) -> Image.Image:
    """Open an image file from disk, returning a memory copy."""
    try:
        with Image.open(image_path) as img:
            return img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        click.echo(click.style(f"Error: Could not open image ({exc})", fg="red"))
        sys.exit(1)


def _save_image(
    image: Image.Image, input_path: str, output_path: str | None, suffix: str
) -> Path:
    """Save a processed image to output_path or a suffixed sibling path."""
    src = Path(input_path)
    target = (
        Path(output_path)
        if output_path
        else src.with_name(f"{src.stem}_{suffix}{src.suffix or '.jpg'}")
    )
    # JPEG does not support alpha channels (RGBA/P)
    if target.suffix.lower() in (".jpg", ".jpeg") and image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    image.save(target)
    return target


@click.group()
def cli():
    """Main CLI to classify and preprocess images."""


@cli.command("predict")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
def predict_cli(image_path):
    """Predict the class of an image.

    Example:
        uv run python -m cli.cli predict path/to/image.jpg
    """
    image = _open_image(image_path)
    prediction = predict_image(image)
    click.echo(click.style(f"Predicted class: {prediction}", fg="green"))


@cli.command("resize")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("width", type=int)
@click.argument("height", type=int)
@click.option("-o", "--output", default=None, help="Output file path.")
def resize_cli(image_path, width, height, output):
    """Resize an image to WIDTH x HEIGHT.

    Example:
        uv run python -m cli.cli resize image.jpg 128 128 -o resized.jpg
    """
    image = _open_image(image_path)
    try:
        processed = resize_image(image, width, height)
    except ValueError as exc:
        click.echo(click.style(f"Error: {exc}", fg="red"))
        sys.exit(1)
    saved = _save_image(processed, image_path, output, "resized")
    click.echo(click.style(f"Resized image saved to {saved}", fg="green"))


@cli.command("grayscale")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", default=None, help="Output file path.")
def grayscale_cli(image_path, output):
    """Convert an image to grayscale.

    Example:
        uv run python -m cli.cli grayscale image.jpg -o gray.jpg
    """
    image = _open_image(image_path)
    processed = grayscale_image(image)
    saved = _save_image(processed, image_path, output, "grayscale")
    click.echo(click.style(f"Grayscale image saved to {saved}", fg="green"))


@cli.command("rotate")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("angle", type=float)
@click.option("-o", "--output", default=None, help="Output file path.")
def rotate_cli(image_path, angle, output):
    """Rotate an image counter-clockwise by ANGLE degrees.

    Example:
        uv run python -m cli.cli rotate image.jpg 90 -o rotated.jpg
    """
    image = _open_image(image_path)
    processed = rotate_image(image, angle)
    saved = _save_image(processed, image_path, output, "rotated")
    click.echo(click.style(f"Rotated image saved to {saved}", fg="green"))


if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    cli()
