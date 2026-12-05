import zipfile

import numpy as np
import pytest

from benchid.backends import GenBatch, GenRequest, TuftsBackend
from benchid.embed import decode_bgr
from benchid.jobs import GenJob

cv2 = pytest.importorskip("cv2")


def test_tufts_backend_writes_the_identity_s_real_photo_pixel_for_pixel(tmp_path):
    photo = np.random.default_rng(42).integers(0, 256, (40, 30, 3), dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", photo)[1].tobytes()
    (tmp_path / "Emotions").mkdir()
    with zipfile.ZipFile(tmp_path / "Emotions" / "TD_RGB_E_Set1.zip", "w") as zf:
        zf.writestr("7/TD_RGB_E_1.jpg", jpeg)
        zf.writestr("7/TD_RGB_E_2.jpg", cv2.imencode(".jpg", 255 - photo)[1].tobytes())
    out = tmp_path / "out.png"
    job = GenJob("qwen_referencias", "w", "7", "P01", 42)
    TuftsBackend(tmp_path).generate(GenBatch(None, (832, 1248), (GenRequest(job, "prompt", (), out),)))
    written = cv2.imdecode(np.fromfile(out, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(written, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))


def test_an_undecodable_photo_names_the_file():
    with pytest.raises(ValueError, match=r"7/TD_RGB_E_1.jpg"):
        decode_bgr(b"not a jpeg", "7/TD_RGB_E_1.jpg")
