"""Integration testing with the CLI."""

import json

from click.testing import CliRunner
from PIL import Image
import pytest

from cli.cli import cli
from mylib.image_classifier import DEFAULT_MODEL_DIR


@pytest.fixture
def runner():
    """Click test runner."""
    return CliRunner()


@pytest.fixture
def temp_image_path(tmp_path):
    """Create a temporary RGB JPEG image on disk for CLI tests."""
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 80), color=(0, 128, 255)).save(img_path, format="JPEG")
    return img_path


def test_predict_cli(runner, temp_image_path):
    """Verify the predict CLI command outputs a valid class."""
    classes = json.loads(
        (DEFAULT_MODEL_DIR / "class_names.json").read_text(encoding="utf-8")
    )["classes"]
    result = runner.invoke(cli, ["predict", str(temp_image_path)])
    assert result.exit_code == 0
    assert any(cls in result.output for cls in classes)


def test_resize_cli(runner, temp_image_path, tmp_path):
    """Verify the resize CLI command saves an image with the target dimensions."""
    out_path = tmp_path / "resized.jpg"
    result = runner.invoke(
        cli, ["resize", str(temp_image_path), "40", "30", "--output", str(out_path)]
    )
    assert result.exit_code == 0
    assert out_path.exists()
    with Image.open(out_path) as out_img:
        assert out_img.size == (40, 30)


def test_resize_invalid_dimensions_cli(runner, temp_image_path):
    """Verify the resize CLI command fails cleanly on non-positive dimensions."""
    result = runner.invoke(cli, ["resize", str(temp_image_path), "0", "30"])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_grayscale_cli(runner, temp_image_path):
    """Verify the grayscale CLI command creates a default suffixed output file."""
    result = runner.invoke(cli, ["grayscale", str(temp_image_path)])
    expected_out = temp_image_path.with_name("sample_grayscale.jpg")
    assert result.exit_code == 0
    assert expected_out.exists()
    with Image.open(expected_out) as out_img:
        assert out_img.mode == "L"


def test_rotate_cli(runner, temp_image_path, tmp_path):
    """Verify the rotate CLI command rotates and saves the image."""
    out_path = tmp_path / "rotated.jpg"
    result = runner.invoke(
        cli, ["rotate", str(temp_image_path), "90", "-o", str(out_path)]
    )
    assert result.exit_code == 0
    with Image.open(out_path) as out_img:
        assert out_img.size == (80, 100)


def test_invalid_image_file_cli(runner, tmp_path):
    """Verify the CLI rejects non-image files cleanly."""
    bad_file = tmp_path / "not_an_image.txt"
    bad_file.write_text("hello world", encoding="utf-8")
    result = runner.invoke(cli, ["predict", str(bad_file)])
    assert result.exit_code == 1
    assert "Error: Could not open image" in result.output
