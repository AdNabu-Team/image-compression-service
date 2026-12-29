import io
import struct
import zlib
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from typing import NamedTuple

from PIL import Image, ImageCms

from utils.format_detect import ImageFormat
from utils.logging import get_logger

logger = get_logger("utils.metadata")

# EXIF tag IDs to preserve
_ORIENTATION_TAG = 0x0112
# EXIF IFD pointers to strip entirely
_GPS_IFD = 0x8825

# Orientations that swap width and height when applied
_TRANSPOSING_ORIENTATIONS = frozenset({5, 6, 7, 8})

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The signature and the IHDR chunk, which always comes first and has a fixed size
_PNG_IHDR_END = 33

# An embedded profile overrides these, but pngquant applies gAMA to the pixels regardless
_PNG_CHUNKS_OVERRIDDEN_BY_ICC = frozenset({b"gAMA", b"cHRM", b"sRGB"})
_PNG_DISPLAY_METADATA_CHUNKS = frozenset({b"iCCP", b"eXIf"})

# Real profiles are at most a few MB; a larger one is a decompression bomb
_MAX_ICC_PROFILE_SIZE = 16 * 1024 * 1024

_EXIF_PREFIX = b"Exif\x00\x00"
_ICC_SIGNATURE = b"ICC_PROFILE\x00"
# A JPEG segment holds 65533 bytes; an ICC one spends 14 on its signature and chunk numbers
_ICC_CHUNK_SIZE = 65519

# Formats whose output is checked against the input. SVG and BMP carry no such metadata,
# and gifsicle rewrites GIFs without re-encoding them through Pillow.
_VERIFIED_FORMATS = frozenset(
    {
        ImageFormat.JPEG,
        ImageFormat.PNG,
        ImageFormat.APNG,
        ImageFormat.WEBP,
        ImageFormat.AVIF,
        ImageFormat.HEIC,
        ImageFormat.TIFF,
    }
)


# Pillow also reports extra images that viewers don't play, such as a phone JPEG's HDR data
# or a TIFF's other pages, as animation
_ANIMATED_FORMATS = frozenset({ImageFormat.WEBP, ImageFormat.AVIF})


class DisplayMetadata(NamedTuple):
    """The only metadata that changes how an image looks. Everything else is safe to drop."""

    exif: bytes | None
    icc_profile: bytes | None


def _read_orientation(exif_bytes: bytes | None) -> int:
    """The EXIF orientation, or 1 (upright) when it is missing or unreadable.

    Image.getexif() isn't used because it falls back to the orientation in XMP, which browsers
    ignore: writing that one as EXIF would turn an upright image.
    """
    if not exif_bytes:
        return 1
    exif = Image.Exif()
    try:
        exif.load(exif_bytes)
        orientation = exif.get(_ORIENTATION_TAG)
    except (SyntaxError, ValueError, TypeError, struct.error) as e:
        logger.warning("Ignoring unreadable EXIF: %s", e)
        return 1
    return int(orientation) if orientation in range(1, 9) else 1


def _minimal_exif(exif_bytes: bytes | None) -> bytes | None:
    """EXIF holding nothing but the orientation, or None when the image is upright."""
    orientation = _read_orientation(exif_bytes)
    if orientation == 1:
        return None
    exif = Image.Exif()
    exif[_ORIENTATION_TAG] = orientation
    return exif.tobytes()


def read_display_metadata(img: Image.Image) -> DisplayMetadata:
    """Read the metadata an encoder must carry over for the output to look like the input."""
    return DisplayMetadata(
        exif=_minimal_exif(img.info.get("exif")),
        icc_profile=img.info.get("icc_profile"),
    )


def convert_to_srgb(img: Image.Image) -> Image.Image:
    """Convert to RGB, through the embedded profile for CMYK. The result needs no profile."""
    icc_profile = img.info.get("icc_profile")
    if img.mode == "CMYK" and icc_profile:
        try:
            return ImageCms.profileToProfile(
                img,
                ImageCms.ImageCmsProfile(io.BytesIO(icc_profile)),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        except (ImageCms.PyCMSError, OSError) as e:
            logger.warning("Unusable CMYK profile, converting without it: %s", e)
    return img.convert("RGB")


def insert_jpeg_metadata(jpeg: bytes, metadata: DisplayMetadata) -> bytes:
    """Add display metadata to a JPEG that has none, without touching its pixels."""
    segments = b""
    if metadata.exif:
        segments += _jpeg_segment(b"\xff\xe1", metadata.exif)
    if metadata.icc_profile:
        chunks = [
            metadata.icc_profile[i : i + _ICC_CHUNK_SIZE]
            for i in range(0, len(metadata.icc_profile), _ICC_CHUNK_SIZE)
        ]
        for number, chunk in enumerate(chunks, start=1):
            segments += _jpeg_segment(
                b"\xff\xe2", _ICC_SIGNATURE + bytes([number, len(chunks)]) + chunk
            )

    # JFIF requires its APP0 segment to come straight after the 2-byte start marker
    position = 2
    if jpeg[2:4] == b"\xff\xe0":
        position += 2 + struct.unpack(">H", jpeg[4:6])[0]
    return jpeg[:position] + segments + jpeg[position:]


def _jpeg_segment(marker: bytes, payload: bytes) -> bytes:
    return marker + struct.pack(">H", len(payload) + 2) + payload


def has_grayscale_profile(icc_profile: bytes | None) -> bool:
    return icc_profile is not None and icc_profile[16:20] == b"GRAY"


class _DisplaySignature(NamedTuple):
    """What a viewer needs to agree on for two files to look alike, compression aside."""

    size: tuple[int, int]
    orientation: int
    is_animated: bool
    icc_profile: bytes | None


def _read_display_signature(data: bytes, fmt: ImageFormat) -> _DisplaySignature:
    if fmt in (ImageFormat.PNG, ImageFormat.APNG):
        return _read_png_display_signature(data)
    with Image.open(io.BytesIO(data)) as img:
        # Pillow reports a TIFF's size with the orientation already applied
        orientation = 1 if fmt == ImageFormat.TIFF else _read_orientation(img.info.get("exif"))
        return _DisplaySignature(
            size=_displayed_size(img.size, orientation),
            orientation=orientation,
            is_animated=fmt in _ANIMATED_FORMATS and getattr(img, "is_animated", False),
            # CMYK is converted to sRGB, so its output has no profile to compare
            icc_profile=(img.info.get("icc_profile") or None) if img.mode != "CMYK" else None,
        )


def _read_png_display_signature(data: bytes) -> _DisplaySignature:
    metadata = read_png_display_metadata(data)
    orientation = _read_orientation(metadata.exif)
    return _DisplaySignature(
        size=_displayed_size(struct.unpack(">II", data[16:24]), orientation),
        orientation=orientation,
        is_animated=any(chunk_type == b"acTL" for chunk_type, _ in _png_chunks(data)),
        icc_profile=metadata.icc_profile,
    )


def _displayed_size(size: tuple[int, int], orientation: int) -> tuple[int, int]:
    width, height = size
    return (height, width) if orientation in _TRANSPOSING_ORIENTATIONS else (width, height)


def looks_like_original(original: bytes, optimized: bytes, fmt: ImageFormat) -> bool:
    """Whether the optimized file displays with the original's shape, rotation and colors.

    Compares headers only; compression artifacts are expected. An original that Pillow can't
    read gives nothing to compare with, so its output is accepted.
    """
    if fmt not in _VERIFIED_FORMATS:
        return True
    try:
        expected = _read_display_signature(original, fmt)
    except Exception as e:
        logger.warning("Can't read the original %s to verify its output: %s", fmt.value, e)
        return True
    try:
        actual = _read_display_signature(optimized, fmt)
    except Exception as e:
        logger.error("Optimized %s is unreadable: %s", fmt.value, e)
        return False
    if actual == expected:
        return True
    changed = [f for f in expected._fields if getattr(actual, f) != getattr(expected, f)]
    logger.error("Optimized %s displays differently: %s", fmt.value, ", ".join(changed))
    return False


def strip_metadata_selective(
    data: bytes,
    fmt: ImageFormat,
    preserve_orientation: bool = True,
    preserve_icc: bool = True,
) -> bytes:
    """Strip non-essential metadata while preserving critical fields.

    Preserves:
        - EXIF Orientation tag (prevents rotated images in browsers)
        - ICC Color Profile (prevents color degradation for product photography)

    Strips:
        - GPS / Location data (privacy)
        - Camera/Device info
        - XMP / IPTC editorial metadata
        - Embedded thumbnails
        - Comments
    """
    if fmt in (ImageFormat.JPEG,):
        return _strip_jpeg_metadata(data, preserve_orientation, preserve_icc)
    if fmt in (ImageFormat.PNG, ImageFormat.APNG):
        return _strip_png_metadata(data, preserve_icc)
    if fmt == ImageFormat.TIFF:
        return _strip_pillow_metadata(data, fmt, preserve_orientation, preserve_icc)
    # WebP, GIF, SVG, BMP — metadata is stripped during optimization
    return data


def _strip_jpeg_metadata(
    data: bytes,
    preserve_orientation: bool,
    preserve_icc: bool,
) -> bytes:
    """Strip JPEG metadata, preserving orientation and ICC profile."""
    img = Image.open(io.BytesIO(data))

    # Extract values to preserve
    orientation = None
    icc_profile = None

    if preserve_orientation:
        exif_data = img.getexif()
        orientation = exif_data.get(_ORIENTATION_TAG)

    if preserve_icc:
        icc_profile = img.info.get("icc_profile")

    # Re-save without metadata
    output = io.BytesIO()
    save_kwargs = {"format": "JPEG", "quality": "keep", "subsampling": "keep"}

    # Build minimal EXIF with only orientation
    if orientation is not None:
        exif = Image.Exif()
        exif[_ORIENTATION_TAG] = orientation
        save_kwargs["exif"] = exif.tobytes()

    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile

    img.save(output, **save_kwargs)
    return output.getvalue()


def bare_exif(exif: bytes) -> bytes:
    """EXIF without the prefix that only JPEG uses."""
    return exif.removeprefix(_EXIF_PREFIX)


def _png_chunks(data: bytes) -> Iterator[tuple[bytes, memoryview]]:
    """Yield each complete chunk as (type, whole chunk including length and CRC)."""
    view = memoryview(data)
    offset = len(_PNG_SIGNATURE)
    while offset + 12 <= len(data):
        (length,) = struct.unpack_from(">I", data, offset)
        chunk_end = offset + 12 + length
        if chunk_end > len(data):
            return
        yield data[offset + 4 : offset + 8], view[offset:chunk_end]
        offset = chunk_end


def read_png_display_metadata(data: bytes) -> DisplayMetadata:
    """Read a PNG's display metadata from its chunks, treating a damaged one as absent.

    Pillow isn't used because it refuses files with a damaged or oversized metadata chunk,
    which the PNG tools and browsers accept.
    """
    exif = icc_profile = None
    for chunk_type, chunk in _png_chunks(data):
        if chunk_type == b"eXIf":
            exif = _minimal_exif(bytes(chunk[8:-4]))
        elif chunk_type == b"iCCP":
            icc_profile = _decompress_png_profile(bytes(chunk[8:-4]))
    return DisplayMetadata(exif=exif, icc_profile=icc_profile)


def _decompress_png_profile(payload: bytes) -> bytes | None:
    _name, _, compressed = payload.partition(b"\x00")
    # The byte before the profile is the compression method, and 0 (zlib) is the only one defined
    if compressed[:1] != b"\x00":
        return None
    decompressor = zlib.decompressobj()
    try:
        profile = decompressor.decompress(compressed[1:], _MAX_ICC_PROFILE_SIZE)
    except zlib.error as e:
        logger.warning("Ignoring unreadable PNG profile: %s", e)
        return None
    return profile if decompressor.eof else None


def _remove_png_chunks(data: bytes, chunk_types: AbstractSet[bytes]) -> bytes:
    output = bytearray(data[: len(_PNG_SIGNATURE)])
    offset = len(output)
    for chunk_type, chunk in _png_chunks(data):
        offset += len(chunk)
        if chunk_type not in chunk_types:
            output.extend(chunk)
    # A truncated file ends in a partial chunk, which decoders may still be able to use
    output.extend(data[offset:])
    return bytes(output)


def remove_png_display_metadata(data: bytes, metadata: DisplayMetadata) -> bytes:
    """Remove what insert_png_metadata() adds, so that a tool can't apply it to the pixels."""
    removed = _PNG_DISPLAY_METADATA_CHUNKS
    if metadata.icc_profile:
        removed |= _PNG_CHUNKS_OVERRIDDEN_BY_ICC
    return _remove_png_chunks(data, removed)


def insert_png_metadata(png: bytes, metadata: DisplayMetadata) -> bytes:
    """Add display metadata to a PNG that has none, without touching its pixels."""
    chunks = b""
    if metadata.icc_profile:
        chunks += _png_chunk(b"iCCP", b"icc\x00\x00" + zlib.compress(metadata.icc_profile))
    if metadata.exif:
        chunks += _png_chunk(b"eXIf", bare_exif(metadata.exif))
    return png[:_PNG_IHDR_END] + chunks + png[_PNG_IHDR_END:]


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + payload)
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def _strip_png_metadata(data: bytes, preserve_icc: bool) -> bytes:
    """Strip PNG text and EXIF chunks, preserve orientation, iCCP and pHYs.

    PNG chunks to preserve: IHDR, PLTE, tRNS, IDAT, IEND, iCCP, pHYs, acTL, fcTL, fdAT
    PNG chunks to strip: tEXt, iTXt, zTXt (metadata text), eXIf (except its orientation)
    """
    if not data.startswith(_PNG_SIGNATURE):
        return data

    strip_types = {b"tEXt", b"iTXt", b"zTXt", b"eXIf"}
    if not preserve_icc:
        strip_types.add(b"iCCP")

    orientation = read_png_display_metadata(data).exif
    return insert_png_metadata(
        _remove_png_chunks(data, strip_types),
        DisplayMetadata(exif=orientation, icc_profile=None),
    )


def _strip_pillow_metadata(
    data: bytes,
    fmt: ImageFormat,
    preserve_orientation: bool,
    preserve_icc: bool,
) -> bytes:
    """Generic Pillow-based metadata stripping for TIFF and similar formats."""
    img = Image.open(io.BytesIO(data))
    # Pillow applies a TIFF's orientation while loading; reading the tag first would apply it twice
    img.load()

    orientation = None
    icc_profile = None

    if preserve_orientation:
        exif_data = img.getexif()
        orientation = exif_data.get(_ORIENTATION_TAG)

    if preserve_icc:
        icc_profile = img.info.get("icc_profile")

    # Map ImageFormat to Pillow format string
    pillow_format = {
        ImageFormat.TIFF: "TIFF",
    }.get(fmt, fmt.value.upper())

    output = io.BytesIO()
    save_kwargs = {"format": pillow_format}

    if orientation is not None:
        exif = Image.Exif()
        exif[_ORIENTATION_TAG] = orientation
        save_kwargs["exif"] = exif.tobytes()

    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile

    img.save(output, **save_kwargs)
    return output.getvalue()
