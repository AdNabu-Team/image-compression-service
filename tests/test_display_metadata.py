"""Optimized images must look like their originals: same rotation, colors and animation timing."""

import io
import shutil
import struct
import zlib
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageCms, ImageOps, ImageStat

from estimation.estimator import _png_sample_bpp
from optimizers.jpeg import JpegOptimizer
from optimizers.router import OPTIMIZERS, optimize_image
from schemas import OptimizationConfig, OptimizeResult
from utils.format_detect import ImageFormat
from utils.metadata import (
    DisplayMetadata,
    insert_jpeg_metadata,
    looks_like_original,
    read_display_metadata,
    read_png_display_metadata,
)

pillow_heif = pytest.importorskip("pillow_heif")
pytest.importorskip("pillow_avif")
pillow_heif.register_heif_opener()

needs_pngquant = pytest.mark.skipif(not shutil.which("pngquant"), reason="pngquant not installed")
needs_jpegtran = pytest.mark.skipif(not shutil.which("jpegtran"), reason="jpegtran not installed")

FORMATS = [
    pytest.param("JPEG", {"quality": 97}, id="jpeg"),
    pytest.param("PNG", {}, id="png", marks=needs_pngquant),
    pytest.param("WEBP", {"quality": 97}, id="webp"),
    pytest.param("TIFF", {}, id="tiff"),
    pytest.param("AVIF", {"quality": 97}, id="avif"),
    pytest.param("HEIF", {"quality": 97}, id="heic"),
]
PRESETS = [40, 60, 80]
ORIENTATION_TAG = 0x0112
CAMERA = "SecretCamera"


def _wide_gamut_profile() -> bytes:
    """An sRGB profile with its red and green primaries swapped, so ignoring it is unmissable."""
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    entries = {
        bytes(profile[start : start + 4]): start
        for start in range(132, 132 + 12 * int.from_bytes(profile[128:132], "big"), 12)
    }
    red, green = entries[b"rXYZ"], entries[b"gXYZ"]
    red_location, green_location = profile[red + 4 : red + 12], profile[green + 4 : green + 12]
    profile[red + 4 : red + 12], profile[green + 4 : green + 12] = green_location, red_location
    return bytes(profile)


WIDE_GAMUT = _wide_gamut_profile()


def _scene() -> Image.Image:
    """Four different corners plus noise: no rotation or mirroring maps it onto itself."""
    pixels = np.zeros((240, 320, 3), dtype=np.int16)
    pixels[:120, :160] = (200, 40, 40)
    pixels[:120, 160:] = (40, 180, 40)
    pixels[120:, :160] = (40, 40, 200)
    pixels[120:, 160:] = (210, 210, 60)
    noise = np.random.default_rng(0).integers(-12, 12, pixels.shape)
    return Image.fromarray((pixels + noise).clip(0, 255).astype(np.uint8))


def _encode(img: Image.Image, fmt: str, orientation: int = 1, **kwargs) -> bytes:
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    exif[0x010F] = CAMERA
    exif.get_ifd(0x8825).update({1: "N", 2: (12.0, 34.0, 56.0)})
    output = io.BytesIO()
    img.save(output, fmt, exif=exif.tobytes(), **kwargs)
    return output.getvalue()


def _as_displayed(data: bytes) -> Image.Image:
    """What a color-managed viewer shows: upright and in sRGB."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    icc_profile = img.info.get("icc_profile")
    if not icc_profile:
        return img.convert("RGB")
    if img.mode != "CMYK":
        img = img.convert("RGB")
    source = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
    return ImageCms.profileToProfile(img, source, ImageCms.createProfile("sRGB"), outputMode="RGB")


def _assert_looks_the_same(original: bytes, optimized: bytes) -> None:
    before, after = _as_displayed(original), _as_displayed(optimized)
    assert after.size == before.size
    difference = ImageStat.Stat(ImageChops.difference(before, after)).mean
    assert max(difference) < 12, f"mean channel difference {difference}"


@pytest.mark.asyncio
@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("fmt, kwargs", FORMATS)
async def test_every_orientation_displays_the_same(fmt, kwargs, orientation):
    data = _encode(_scene(), fmt, orientation, **kwargs)
    result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.method != "none"
    _assert_looks_the_same(data, result.optimized_bytes)


@pytest.mark.asyncio
@pytest.mark.parametrize("quality", PRESETS)
@pytest.mark.parametrize("fmt, kwargs", FORMATS)
async def test_color_profile_still_applies(fmt, kwargs, quality):
    data = _encode(_scene(), fmt, 6, icc_profile=WIDE_GAMUT, **kwargs)
    result = await optimize_image(data, OptimizationConfig(quality=quality))
    _assert_looks_the_same(data, result.optimized_bytes)


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt, kwargs", FORMATS)
async def test_private_metadata_is_removed(fmt, kwargs):
    data = _encode(_scene(), fmt, 6, **kwargs)
    result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.method != "none"
    assert CAMERA.encode() not in result.optimized_bytes
    assert not Image.open(io.BytesIO(result.optimized_bytes)).getexif().get_ifd(0x8825)


@pytest.mark.asyncio
async def test_phone_jpeg_with_a_second_embedded_image_is_optimized():
    data = _encode(_scene(), "MPO", 6, quality=97, save_all=True, append_images=[_scene()])
    assert Image.open(io.BytesIO(data)).is_animated
    result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.method == "jpegli"
    _assert_looks_the_same(data, result.optimized_bytes)


@needs_jpegtran
@pytest.mark.asyncio
@pytest.mark.parametrize("orientation", [1, 3, 6])
async def test_lossless_jpeg_displays_the_same(orientation):
    data = _encode(_scene(), "JPEG", orientation, quality=30, icc_profile=WIDE_GAMUT)
    result = await optimize_image(data, OptimizationConfig(quality=95))
    assert result.method == "jpegtran"
    _assert_looks_the_same(data, result.optimized_bytes)
    assert CAMERA.encode() not in result.optimized_bytes


@needs_jpegtran
@pytest.mark.asyncio
async def test_lossless_jpeg_keeps_all_metadata_when_asked():
    data = _encode(_scene(), "JPEG", 6, quality=30)
    config = OptimizationConfig(quality=95, strip_metadata=False)
    result = await optimize_image(data, config)
    assert result.method == "jpegtran"
    assert CAMERA.encode() in result.optimized_bytes


@needs_pngquant
@pytest.mark.asyncio
async def test_png_with_grayscale_profile_stays_lossless():
    profile = bytearray(WIDE_GAMUT)
    profile[16:20] = b"GRAY"
    data = _encode(_scene().convert("L"), "PNG", icc_profile=bytes(profile))
    result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.method == "oxipng"
    optimized = Image.open(io.BytesIO(result.optimized_bytes))
    assert optimized.info["icc_profile"] == bytes(profile)


@needs_pngquant
def test_png_estimate_mirrors_the_lossless_route_for_grayscale_profiles():
    img = _scene().convert("L")
    img.info["icc_profile"] = WIDE_GAMUT[:16] + b"GRAY" + WIDE_GAMUT[20:]
    _, method = _png_sample_bpp(img, 160, 120, OptimizationConfig(quality=60), 320, 240)
    assert method == "oxipng"


@pytest.mark.asyncio
async def test_animated_webp_keeps_timing_and_loop_count():
    durations = [100, 900, 300, 50]
    frames = [ImageChops.offset(_scene(), 40 * i, 0) for i in range(len(durations))]
    output = io.BytesIO()
    frames[0].save(
        output,
        "WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=3,
        quality=95,
    )
    result = await optimize_image(output.getvalue(), OptimizationConfig(quality=60))

    assert result.method != "none"
    optimized = Image.open(io.BytesIO(result.optimized_bytes))
    actual = []
    for index in range(optimized.n_frames):
        optimized.seek(index)
        optimized.load()
        actual.append(optimized.info["duration"])
    assert actual == durations
    assert optimized.info["loop"] == 3


def test_cmyk_jpeg_with_unusable_profile_is_still_converted():
    data = _encode(_scene().convert("CMYK"), "JPEG", 6, icc_profile=b"not a profile")
    img, icc_profile, exif = JpegOptimizer()._decode_image(data, strip_metadata=True)
    assert img.mode == "RGB"
    assert icc_profile is None
    assert exif


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + payload)
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def _png_with(*chunks: bytes) -> bytes:
    output = io.BytesIO()
    _scene().save(output, "PNG")
    data = output.getvalue()
    return data[:33] + b"".join(chunks) + data[33:]


@needs_pngquant
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk",
    [
        pytest.param(_png_chunk(b"eXIf", b"garbage"), id="garbage-exif"),
        pytest.param(_png_chunk(b"eXIf", b"MM\x00*"), id="truncated-exif"),
        pytest.param(_png_chunk(b"iCCP", b"no separator"), id="malformed-profile"),
        pytest.param(_png_chunk(b"iCCP", b"icc\x00\x00garbage"), id="garbage-profile"),
        pytest.param(
            _png_chunk(b"tIME", b"\x07\xea\x0c\x1d\x17\x00\x00")[:-1] + b"!", id="bad-crc"
        ),
    ],
)
async def test_png_with_a_damaged_metadata_chunk_is_optimized(chunk):
    result = await optimize_image(_png_with(chunk), OptimizationConfig(quality=60))
    assert result.method == "pngquant + oxipng"


@needs_pngquant
@pytest.mark.asyncio
async def test_png_with_a_huge_profile_keeps_it():
    profile = WIDE_GAMUT + bytes(3 * 1024 * 1024)
    data = _png_with(_png_chunk(b"iCCP", b"icc\x00\x00" + zlib.compress(profile)))
    result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.method == "pngquant + oxipng"
    assert read_png_display_metadata(result.optimized_bytes).icc_profile == profile


@needs_pngquant
@pytest.mark.asyncio
async def test_png_gamma_is_not_applied_on_top_of_its_profile():
    profile = _png_chunk(b"iCCP", b"icc\x00\x00" + zlib.compress(WIDE_GAMUT))
    gamma = _png_chunk(b"gAMA", struct.pack(">I", 100000))
    config = OptimizationConfig(quality=60)
    with_gamma = await optimize_image(_png_with(gamma, profile), config)
    without_gamma = await optimize_image(_png_with(profile), config)
    assert with_gamma.optimized_bytes == without_gamma.optimized_bytes


@pytest.mark.asyncio
async def test_pngquant_never_sees_the_profile_or_orientation():
    """Some builds apply the profile to the pixels, so keeping it as well would apply it twice."""
    data = _encode(_scene(), "PNG", 6, icc_profile=WIDE_GAMUT)
    quantizer = AsyncMock(return_value=(None, False))
    with patch.object(OPTIMIZERS[ImageFormat.PNG], "_run_pngquant", quantizer):
        await optimize_image(data, OptimizationConfig(quality=60))
    assert read_png_display_metadata(quantizer.call_args.args[0]) == DisplayMetadata(None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["WEBP", "HEIF"])
async def test_garbage_exif_does_not_stop_optimization(fmt):
    output = io.BytesIO()
    _scene().save(output, fmt, quality=97, exif=b"Exif\x00\x00MM\x00*garbage")
    result = await optimize_image(output.getvalue(), OptimizationConfig(quality=60))
    assert result.method != "none"


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["JPEG", "WEBP"])
async def test_xmp_orientation_does_not_become_exif(fmt):
    xmp = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf tiff:Orientation=\"6\"/></x:xmpmeta>"
    output = io.BytesIO()
    _scene().save(output, fmt, quality=97, xmp=xmp)
    result = await optimize_image(output.getvalue(), OptimizationConfig(quality=60))
    assert result.method != "none"
    assert "exif" not in Image.open(io.BytesIO(result.optimized_bytes)).info


@pytest.mark.asyncio
async def test_unimproved_tiff_is_returned_untouched():
    noise = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    output = io.BytesIO()
    Image.fromarray(noise).save(output, "TIFF", compression="jpeg", quality=20)
    data = output.getvalue()
    result = await optimize_image(data, OptimizationConfig(quality=80))
    assert result.method == "none"
    assert result.optimized_bytes == data


def test_large_profile_is_split_across_jpeg_segments():
    output = io.BytesIO()
    _scene().save(output, "JPEG")
    profile = bytes(range(256)) * 600
    data = insert_jpeg_metadata(output.getvalue(), DisplayMetadata(None, profile))
    assert read_display_metadata(Image.open(io.BytesIO(data))).icc_profile == profile


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param({"orientation": 1}, id="rotation-lost"),
        pytest.param({"orientation": 8}, id="rotated-the-other-way"),
        pytest.param({"icc_profile": None}, id="profile-lost"),
    ],
)
def test_check_rejects_a_changed_image(changed):
    kept = {"orientation": 6, "icc_profile": WIDE_GAMUT}
    original = _encode(_scene(), "JPEG", **kept)
    assert looks_like_original(original, _encode(_scene(), "JPEG", **kept), ImageFormat.JPEG)
    different = _encode(_scene(), "JPEG", **(kept | changed))
    assert not looks_like_original(original, different, ImageFormat.JPEG)


def test_check_rejects_unreadable_output():
    assert not looks_like_original(_encode(_scene(), "JPEG"), b"broken", ImageFormat.JPEG)


@pytest.mark.asyncio
async def test_original_is_returned_when_the_output_would_look_different():
    data = _encode(_scene(), "JPEG", 6, quality=97)
    sideways = _encode(_scene(), "JPEG", 1, quality=40)
    broken_result = OptimizeResult(
        success=True,
        original_size=len(data),
        optimized_size=len(sideways),
        reduction_percent=50.0,
        format="jpeg",
        method="jpegli",
        optimized_bytes=sideways,
    )
    optimizer = OPTIMIZERS[ImageFormat.JPEG]
    with patch.object(optimizer, "optimize", AsyncMock(return_value=broken_result)):
        result = await optimize_image(data, OptimizationConfig(quality=60))
    assert result.optimized_bytes == data
    assert result.optimized_size == len(data)
    assert result.reduction_percent == 0.0
    assert result.method == "none"
