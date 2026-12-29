"""Kiểm thử bộ dự đoán hiệu trái/trên mod 256 và phép ngược."""
import numpy as np
import pytest

from huffimg.transforms import forward, inverse


def test_vi_du_tay():
    x = np.array([[10, 5, 250], [12, 5, 0]], np.uint8)
    assert forward(x, "left").tolist() == [[10, 251, 245], [12, 249, 251]]
    assert forward(x, "up").tolist() == [[10, 5, 250], [2, 0, 6]]
    assert forward(x, "none").tolist() == x.tolist()


@pytest.mark.parametrize("mode", ["none", "left", "up"])
@pytest.mark.parametrize("shape", [(64, 64), (1, 1), (1, 17), (17, 1), (0, 0), (0, 4), (31, 29, 3), (8, 9, 4)])
def test_inverse_forward_la_dong_nhat(mode, shape):
    x = np.random.default_rng(sum(shape)).integers(0, 256, shape).astype(np.uint8)
    e = forward(x, mode)
    assert e.dtype == np.uint8 and e.shape == x.shape
    assert np.array_equal(inverse(e, mode), x)


def test_khong_tron_kenh():
    x = np.zeros((4, 4, 3), np.uint8)
    x[..., 1] = 100
    assert np.all(forward(x, "left")[:, 1:, :] == 0)


def test_bo_du_doan_sai_ten():
    with pytest.raises(ValueError):
        forward(np.zeros((2, 2), np.uint8), "paeth")
