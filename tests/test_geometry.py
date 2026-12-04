"""Geometry tests for dataset.py (numpy only)."""
import numpy as np

import conftest  # noqa: F401  (installs torch stub if needed)
import dataset as ds


def test_letterbox_matrix_matches_image_resize():
    m = ds.letterbox_matrix(400, 200, 256)
    box = np.array([[100.0, 50.0, 300.0, 150.0]])
    out, keep = ds.transform_boxes(box, m, 256, 0.0, 0.0)
    assert keep.all()
    assert np.allclose(out[0], [64.0, 96.0, 192.0, 160.0], atol=1e-6)


def test_identity_affine_keeps_boxes():
    params = dict(angle=0, scale=1, shear=0, tx=0, ty=0, flip=False)
    m = ds.build_affine_matrix(params, 256)
    box = np.array([[10.0, 20.0, 100.0, 150.0]])
    out, keep = ds.transform_boxes(box, m, 256)
    assert keep.all() and np.allclose(out, box)


def test_flip_mirrors_x():
    params = dict(angle=0, scale=1, shear=0, tx=0, ty=0, flip=True)
    m = ds.build_affine_matrix(params, 100)
    out, _ = ds.transform_boxes(np.array([[10.0, 20.0, 30.0, 60.0]]), m, 100)
    assert np.allclose(out[0], [70, 20, 90, 60])


def test_box_dropped_when_leaving_canvas():
    params = dict(angle=0, scale=1, shear=0, tx=0.9, ty=0, flip=False)
    m = ds.build_affine_matrix(params, 100)
    _, keep = ds.transform_boxes(np.array([[10.0, 10.0, 30.0, 30.0]]), m, 100)
    assert not keep.any()


def test_rotation_uses_all_four_corners():
    params = dict(angle=45, scale=1, shear=0, tx=0, ty=0, flip=False)
    m = ds.build_affine_matrix(params, 200)
    out, _ = ds.transform_boxes(np.array([[80.0, 80.0, 120.0, 120.0]]), m,
                                200, 0.0, 0.0)
    side = out[0, 2] - out[0, 0]
    assert abs(side - 40 * np.sqrt(2)) < 1e-6  # AABB of a 45-degree square


def test_random_affine_box_matches_mask():
    assert ds.run_selftest(trials=150) <= 2.0


def test_normalize_roundtrip():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    back = ds.denormalize_image(ds.normalize_image(img, ds.DEFAULT_MEAN, ds.DEFAULT_STD))
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1
