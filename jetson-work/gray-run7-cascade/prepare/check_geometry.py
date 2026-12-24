#!/usr/bin/env python3
"""Regression checks for the CPU reference using known scene, peak and box coordinates."""
import numpy as np
from PIL import Image

from reference import crop_batch, heatmap_input, map_boxes, proposals


def check_peaks():
    heat = np.zeros((120, 192), np.float32)
    heat[0, 0] = heat[-1, -1] = 1  # These grid-cell centers are in the horizontal padding.
    heat[0, 1], heat[119, 190], heat[59, 95] = .98, .95, .90
    heat[60, 95] = .895  # Adjacent and weaker.
    heat[4, 9] = .96  # Local maximum, within 128 native pixels of the first.
    heat[54, 1] = .80  # A fourth isolated local maximum.
    result = proposals(heat)
    assert [r["heatmap_xy"] for r in result] == [[1, 0], [190, 119], [95, 59]]
    np.testing.assert_allclose([r["peak_xy"] for r in result],
                               [[2.532982, 5.066667], [1917.467018, 1210.933333],
                                [954.934037, 602.933333]], rtol=0, atol=1e-4)
    assert [r["crop_xyxy"] for r in result] == [
        [0, 0, 324, 324], [1596, 892, 1920, 1216], [793, 441, 1117, 765]]
    assert proposals(np.ones_like(heat)) == []
    # Ties use row-major order, including when fewer than three regions exist.
    heat.fill(0)
    heat[20, 15] = heat[20, 110] = .8
    assert [r["heatmap_xy"] for r in proposals(heat)] == [[15, 20], [110, 20]]
    return result


def pixels(tensor):
    assert tensor.dtype == np.float32
    return np.rint(tensor[:, 0] * 255).astype(np.uint8)


def check_batch(result):
    y, x = np.ogrid[:1216, :1920]
    frame = ((3*x + 13*y + x//7 + y//11) % 251).astype(np.uint8)
    image = Image.fromarray(frame)
    primary = pixels(heatmap_input(Image.new("L", (1920, 1216), 73)))
    assert primary.shape == (1, 480, 768)
    assert np.all(primary[:, :, 5:763] == 73)
    assert np.all(primary[:, :, :5] == 114) and np.all(primary[:, :, 763:] == 114)

    for mode, (width, height, side, left, top) in (
            ("small", (336, 336, 324, 6, 6)), ("fit", (768, 480, 480, 144, 0))):
        batch = pixels(crop_batch(image, result, mode))
        assert batch.shape == (3, height, width)
        expected = np.full((3, height, width), 114, np.uint8)
        for rank, r in enumerate(result):
            x1, y1, x2, y2 = r["crop_xyxy"]
            content = frame[y1:y2, x1:x2]
            assert content.shape == (324, 324)
            if mode == "fit":
                content = np.asarray(Image.fromarray(content).resize((480, 480), Image.Resampling.BILINEAR))
            expected[rank, top:top+side, left:left+side] = content
        np.testing.assert_array_equal(expected, batch)
        partial = pixels(crop_batch(image, result[:1], mode))
        np.testing.assert_array_equal(partial[0], expected[0])
        assert np.all(partial[1:] == 114)


def check_boxes():
    # Two partially overlapping native ROIs permit a duplicate from a different batch row.
    regions = [{"crop_xyxy": box} for box in
               ([0, 0, 324, 324], [100, 0, 424, 324], [1596, 892, 1920, 1216])]
    for mode, (scale, px, py) in (("small", (1., 6, 6)), ("fit", (480/324, 144, 0))):
        rows = np.zeros((3, 50, 6), np.float32)

        def candidate(rank, idx, local, probability, cls):
            rows[rank, idx, :4] = np.asarray(local) * scale + [px, py, px, py]
            rows[rank, idx, 4:] = probability, cls

        candidate(0, 0, [150, 50, 210, 110], .95, 1)
        candidate(1, 0, [50, 50, 110, 110], .90, 1)  # Same class and absolute box.
        candidate(1, 1, [50, 50, 110, 110], .85, 0)  # Same absolute box, different class.
        candidate(2, 0, [294, 304, 334, 330], .50, 1)  # Bottom-right frame clipping, exact floor.
        candidate(0, 1, [-4, -4, 4, 4], .70, 0)  # Center exactly at upper-left content boundary.
        candidate(0, 2, [30, 30, 40, 40], np.nextafter(np.float32(.5), np.float32(0)), 1)
        candidate(0, 3, [-12, 4, 4, 20], .99, 1)  # Padding center despite partial overlap.
        candidate(0, 4, [10, 5, 10, 30], .99, 0)  # Zero width.
        candidate(0, 5, [40, 40, 50, 50], .99, 2)
        candidate(0, 6, [40, 40, np.nan, 50], .99, 1)
        candidate(1, 2, [320, 10, 328, 20], .99, 1)  # Center on exclusive right edge.
        expected = [[150, 50, 210, 110], [150, 50, 210, 110], [0, 0, 4, 4], [1890, 1196, 1920, 1216]]
        boxes = map_boxes(rows, regions, mode)
        assert [(d["crop_rank"], d["class_id"]) for d in boxes] == [(1, 1), (2, 0), (1, 0), (3, 1)]
        np.testing.assert_allclose([d["bbox_xyxy"] for d in boxes], expected, rtol=0, atol=3e-5)
        np.testing.assert_allclose([d["score"] for d in boxes], [.95, .85, .70, .50])
        assert map_boxes(rows, [], mode) == []
        assert [d["crop_rank"] for d in map_boxes(rows, regions[:1], mode)] == [1, 1]
        rows.fill(0)
        candidate(0, 0, [100, 100, 200, 200], .9, 1)
        candidate(0, 1, [120, 100, 220, 200], .8, 1)  # 80/120 = .667, suppress.
        candidate(0, 2, [122, 100, 222, 200], .7, 1)  # 78/122 = .639, keep.
        kept = map_boxes(rows, regions, mode)
        np.testing.assert_allclose([d["score"] for d in kept], [.9, .7])


if __name__ == "__main__":
    check_batch(check_peaks())
    check_boxes()
    print("PASS: proposal ranking, edge crops, native pixels, both batch transforms, classwise NMS and confidence floor.")
