"""A CPU foreground difference for a pair of RGB frames."""

import math

import cv2
import numpy as np


_DEFAULT_CONTRAST = 24
# The 19 x 19 ellipse is the union of these centered rectangles. OpenCV
# handles rectangular morphology with faster separable passes.
_ELLIPSE_RECTANGLES = tuple(
    np.ones(shape, dtype=np.uint8) for shape in ((19, 1), (17, 9), (15, 13), (13, 15), (9, 17), (5, 19))
)
_JOIN_KERNEL = np.ones((3, 3), dtype=np.uint8)


def foreground_difference(current, earlier, *, min_contrast=_DEFAULT_CONTRAST) -> np.ndarray:
    """Compare two uint8 RGB frames shaped (height, width, 3).

    Pass frames n and n-gap. The result is a float32 plane in [-1, 0]
    at the original resolution. Earlier can be None when history is unavailable.
    """
    rgb = np.asarray(current)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB frame shaped (height, width, 3)")
    height, width = rgb.shape[:2]
    result = np.zeros((height, width), dtype=np.float32)
    if earlier is None or min(width, height) < 32:
        return result
    earlier_rgb = np.asarray(earlier)
    if rgb.shape != earlier_rgb.shape:
        return result
    if earlier_rgb.dtype != np.uint8:
        raise ValueError("Expected the earlier RGB frame to have dtype uint8")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    earlier_gray = cv2.cvtColor(earlier_rgb, cv2.COLOR_RGB2GRAY)

    # Fit a past-to-current warp from the dominant half-resolution tracks.
    small_size = (width // 2, height // 2)
    current_small = cv2.resize(gray, small_size, interpolation=cv2.INTER_AREA)
    earlier_small = cv2.resize(earlier_gray, small_size, interpolation=cv2.INTER_AREA)
    points = cv2.goodFeaturesToTrack(current_small, maxCorners=240, qualityLevel=0.009, minDistance=6)
    if points is None or len(points) < 12:
        return result
    tracked, usable, _ = cv2.calcOpticalFlowPyrLK(
        current_small, earlier_small, points, None, winSize=(17, 17), maxLevel=2,
    )
    if tracked is None or usable is None:
        return result
    usable = usable[:, 0].astype(bool)
    if np.count_nonzero(usable) < 12:
        return result
    warp, inliers = cv2.findHomography(
        tracked[usable, 0], points[usable, 0], cv2.RANSAC, 1.15, maxIters=350, confidence=0.98,
    )
    if (
        warp is None or inliers is None or not np.isfinite(warp).all()
        or np.count_nonzero(inliers) < 12 or inliers.mean() < 0.45
    ):
        return result

    x_scale, y_scale = width / small_size[0], height / small_size[1]
    warp = np.diag((x_scale, y_scale, 1.0)) @ warp @ np.diag((1 / x_scale, 1 / y_scale, 1.0))
    reference = cv2.warpPerspective(earlier_gray, warp, (width, height))
    overlap = cv2.warpPerspective(np.full_like(earlier_gray, 255), warp, (width, height)) == 255

    # Remove gradual exposure changes and keep darker pixels at the current location.
    darker = np.subtract(reference, gray, dtype=np.float32)
    darker -= cv2.blur(darker, (49, 49))
    seeds = overlap & (darker >= 10) & (cv2.subtract(earlier_gray, gray) > 4)
    if not seeds.any():
        return result

    scratch = np.empty_like(gray)
    dilated = cv2.dilate(gray, _ELLIPSE_RECTANGLES[0])
    for kernel in _ELLIPSE_RECTANGLES[1:]:
        cv2.dilate(gray, kernel, dst=scratch)
        cv2.max(dilated, scratch, dst=dilated)
    closed = cv2.erode(dilated, _ELLIPSE_RECTANGLES[0])
    for kernel in _ELLIPSE_RECTANGLES[1:]:
        cv2.erode(dilated, kernel, dst=scratch)
        cv2.min(closed, scratch, dst=closed)
    silhouette = cv2.subtract(closed, gray, dst=scratch)
    seeds &= silhouette >= 11
    if not seeds.any():
        return result

    _, components, boxes, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(seeds.astype(np.uint8), _JOIN_KERNEL), connectivity=8,
    )
    candidate_labels = 1 + np.flatnonzero(boxes[1:, cv2.CC_STAT_AREA] >= 16)
    if not candidate_labels.size:
        return result
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8),
    )

    best_score = 0.0
    best_component = None
    for label in candidate_labels:
        x, y, w, h, _ = boxes[label]
        edge = min(x, y, width - (x + w), height - (y + h))
        if edge < 4 or not (3 <= w <= 105 and 3 <= h <= 88) or max(w, h) > 9 * min(w, h):
            continue
        region = np.s_[y:y + h, x:x + w]
        foreground = seeds[region] & (components[region] == label)
        area = np.count_nonzero(foreground)
        if not 16 <= area <= 1200:
            continue
        # Bright cloud edges can move after alignment without a dark object core.
        if np.count_nonzero(foreground & (gray[region] <= 100)) < 2:
            continue

        padding = max(6, min(20, max(w, h) // 2))
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(width, x + w + padding), min(height, y + h + padding)
        context = np.s_[y0:y1, x0:x1]
        ring = np.ones((y1 - y0, x1 - x0), dtype=bool)
        ring[y - y0:y + h - y0, x - x0:x + w - x0] = False
        texture = float(gradient[context][ring].mean())
        if texture > 3 or (texture > 2 and edge < 12):
            continue

        # Measure color only around candidates that survived the motion and texture gates.
        red, green, blue = rgb[context][ring].astype(np.int16).T
        brightness = gray[context][ring]
        sky = (blue - red >= 12) & (blue - green >= 5)
        spread = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
        cloud = (brightness > 155) & (spread < 32)
        grass = (green - blue > 10) & (red - blue > 8) & (brightness > 67)
        against_sky = (sky | cloud).mean() >= 0.70
        against_grass = grass.mean() >= 0.88 and brightness.mean() <= 160
        if not (against_sky or against_grass):
            continue
        contrast = np.minimum(darker[region], silhouette[region])[foreground]
        strength = float(np.quantile(contrast, 0.75))
        threshold = min_contrast + (8 if texture > 2 else 0) + (0 if against_sky else 8)
        if strength < threshold:
            continue
        score = strength * math.sqrt(min(area, 250)) / (1 + 0.1 * texture)
        if not against_sky:
            score *= 0.9
        if score > best_score:
            best_score = score
            best_component = region, foreground

    if best_component is not None:
        region, foreground = best_component
        difference_region = result[region]
        difference_region[foreground] = -np.minimum(darker[region][foreground], 255) / 255
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compute the foreground difference for two numbered PNG frames.")
    parser.add_argument("--frames", type=Path, required=True, help="Directory containing frame0.png, frame1.png, and so on")
    parser.add_argument("--frame", type=int, default=0, help="Starting frame index (default: 0)")
    parser.add_argument("--frame-gap", type=int, default=1, help="Distance to the earlier frame (default: 1)")
    parser.add_argument("--min-contrast", type=int, default=_DEFAULT_CONTRAST, help="Base foreground cutoff (default: %(default)s)")
    parser.add_argument("--view", action="store_true", help="Step through the sequence with N or Space")
    args = parser.parse_args()
    if args.frame < 0 or args.frame_gap < 1:
        parser.error("--frame must be nonnegative and --frame-gap must be at least 1")
    if not 1 <= args.min_contrast <= 255:
        parser.error("--min-contrast must be between 1 and 255")

    cv2.setNumThreads(1)
    frame_numbers = (args.frame,)
    window = "Aligned frame differences"
    next_keys = (ord("n"), ord("N"), ord(" "), 13)
    if args.view:
        last = max((int(path.stem[5:]) for path in args.frames.glob("frame[0-9]*.png")
                    if path.stem[5:].isascii() and path.stem[5:].isdecimal()), default=-1)
        if last < args.frame:
            parser.error(f"No numbered PNGs from frame {args.frame} onward in {args.frames}")
        frame_numbers = range(args.frame, last + 1)
        colors = np.linspace((30, 25, 21), (255, 169, 92), 256).round().astype(np.uint8)[:, None, :]
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        except cv2.error:
            parser.error("--view requires OpenCV with desktop window support")
        print("N or Space for the next frame. Q or Esc to quit.", flush=True)

    try:
        for frame in frame_numbers:
            pair = []
            for index in (frame, frame - args.frame_gap):
                if index < 0:
                    pair.append(None)
                    continue
                path = args.frames / f"frame{index}.png"
                image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
                if image is None:
                    parser.error(f"Cannot read {path}")
                pair.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            mask = foreground_difference(*pair, min_contrast=args.min_contrast)
            height, width = mask.shape
            if not args.view:
                print(f"Frame {frame} | gap {args.frame_gap} | {width} x {height} | {np.count_nonzero(mask):,} active pixels")
                break

            difference = cv2.applyColorMap(cv2.convertScaleAbs(mask, alpha=255 / 0.15), colors)
            preview = np.hstack((pair[0][..., ::-1], difference))
            label = f"Frame {frame:,} | gap {args.frame_gap}"
            cv2.putText(preview, label, (width + 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            if frame == args.frame:
                display_width = min(2 * width, 1280)
                cv2.resizeWindow(window, display_width, round(height * display_width / (2 * width)))
            cv2.imshow(window, preview)

            while True:
                key = cv2.waitKey(100)
                try:
                    visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    visible = False
                if not visible or key in (27, ord("q"), ord("Q")) or key in next_keys:
                    break
            if not visible or key not in next_keys:
                break
    finally:
        if args.view:
            cv2.destroyAllWindows()
