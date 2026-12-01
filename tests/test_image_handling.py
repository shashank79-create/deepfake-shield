"""Input handling fixes: EXIF orientation, CMYK / 16-bit input, ICC profiles, honest visibility
labels, batch output names. No model weights needed."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from provenance.keys import generate_keypair, load_private, load_public
from provenance.manifest import sign_image, verify_image
from utils.images import load_rgb, to_rgb
from utils.validator import InputValidator, ValidationError


def _rotated_jpeg(path: Path) -> Path:
    """A 100x60 JPEG stored sideways, with EXIF Orientation=6 (viewers rotate it to 60x100)."""
    arr = np.zeros((60, 100, 3), np.uint8)
    arr[:, :50] = 255                       # left half white in storage order
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(arr).save(path, quality=95, exif=exif)
    return path


def _srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def test_exif_orientation_is_applied(tmp_path):
    img = load_rgb(_rotated_jpeg(tmp_path / "phone.jpg"))
    assert img.size == (60, 100)            # upright, as a photo viewer shows it
    arr = np.asarray(img)
    assert arr[:50].mean() > 200 and arr[50:].mean() < 50   # orientation 6 = rotate 90° clockwise


def test_validator_applies_orientation(tmp_path):
    p = _rotated_jpeg(tmp_path / "phone.jpg")
    with Image.open(p) as im:
        assert InputValidator(None).validate_image(im).size == (60, 100)


def test_cmyk_and_16bit_inputs_are_accepted():
    v = InputValidator(None)
    cmyk = v.validate_image(Image.new("CMYK", (40, 40), (0, 0, 0, 0)))
    assert cmyk.mode == "RGB" and np.asarray(cmyk).min() == 255          # no ink = white
    g16 = Image.fromarray(np.full((40, 40), 32768, np.uint16))            # mid grey in 16-bit
    out = np.asarray(v.validate_image(g16))
    assert out.shape == (40, 40, 3) and 120 <= out.mean() <= 135          # scaled, not clipped to white


def test_tiny_image_still_rejected():
    with pytest.raises(ValidationError):
        InputValidator(None).validate_image(Image.new("RGB", (10, 10)))


def test_icc_profile_kept_but_dropped_for_cmyk():
    icc = _srgb_icc()
    rgb = Image.new("RGB", (40, 40))
    rgb.info["icc_profile"] = icc
    assert to_rgb(rgb).info.get("icc_profile") == icc
    cmyk = Image.new("CMYK", (40, 40))
    cmyk.info["icc_profile"] = b"not an rgb profile"
    assert "icc_profile" not in to_rgb(cmyk).info


def test_signing_keeps_icc_and_orientation(tmp_path):
    sk_path, pk_path = generate_keypair(str(tmp_path / "keys"), "me")
    src = _rotated_jpeg(tmp_path / "phone.jpg")
    with Image.open(src) as im:                                           # add an ICC profile
        im.save(tmp_path / "phone_icc.jpg", quality=95, exif=im.getexif(), icc_profile=_srgb_icc())
    out = tmp_path / "signed.png"
    sign_image(str(tmp_path / "phone_icc.jpg"), load_private(str(sk_path)), str(out))
    with Image.open(out) as im:
        assert im.size == (60, 100) and im.info.get("icc_profile")
    assert verify_image(str(out), [load_public(str(pk_path))]).status == "AUTHENTIC"


def test_visibility_label_matches_measured_tradeoff():
    from engine.face_shield import visibility_label
    assert visibility_label(8.0) == "near invisible"
    assert visibility_label(12.0) == "faint unevenness"
    assert visibility_label(16.0) == "visible on close look"              # 'strong' is NOT invisible


def test_batch_output_names_do_not_collide(tmp_path):
    import main as cli
    files = [tmp_path / "photo.jpg", tmp_path / "photo.png", tmp_path / "other.jpg"]
    names = cli.batch_output_names(files, tmp_path / "out")
    assert len(set(names.values())) == 3
    assert names[files[2]].name == "other_protected.png"
    assert names[files[0]].name == "photo_jpg_protected.png"


def test_both_facenets_are_white_box_surrogates():
    """The eval marks a FaceNet as white-box by checking the surrogate list; both are in it."""
    from config.settings import Config
    assert {"facenet-vggface2", "facenet-casia-webface"} <= set(Config.FACE_SURROGATES)
