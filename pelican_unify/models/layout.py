"""Shared canvas geometry and internal view-layout helpers."""

ROLES = ("left_wrist", "right_wrist", "wrist_unspecified")


def validate_positive_wh(size, label):
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or any(type(n) is not int or n <= 0 for n in size)
    ):
        raise ValueError(f"{label} must contain two positive integers")
    return size[0], size[1]


def canvas_size(size, short_edge):
    width, height = validate_positive_wh(size, "image size")
    if short_edge:
        scale = short_edge / min(width, height)
        width, height = (max(16, 16 * round(n * scale / 16)) for n in (width, height))
    if width % 16 or height % 16:
        raise ValueError("Wan inputs must be aligned to 16")
    return width, height


def validate_layout(layout, *, canvas_wh=None, latent_patch_wh=None, spatial_stride=32):
    if not isinstance(layout, dict):
        raise ValueError("Expected a camera layout object")
    width, height = validate_positive_wh(layout.get("canvas_wh"), "canvas_wh")
    if canvas_wh is not None and (width, height) != tuple(canvas_wh):
        raise ValueError("Layout canvas_wh differs from the RGB input size")
    if latent_patch_wh is not None:
        expected = (
            (width + spatial_stride - 1) // spatial_stride,
            (height + spatial_stride - 1) // spatial_stride,
        )
        if expected != tuple(latent_patch_wh):
            raise ValueError("RGB canvas/view regions do not bind the actual latent patch grid")
    regions = layout.get("regions")
    if not isinstance(regions, (list, tuple)):
        raise ValueError("Expected a list of camera regions")
    rectangles = {}
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("Expected a camera region object")
        role = region.get("role")
        if role not in ROLES or role in rectangles:
            raise ValueError("Duplicate or unknown camera identity")
        xywh = region.get("xywh")
        if not isinstance(xywh, (list, tuple)) or len(xywh) != 4 or any(type(n) is not int for n in xywh):
            raise ValueError("xywh must contain four integers")
        x, y, w, h = xywh
        right, bottom = x + w, y + h
        if min(x, y) < 0 or min(w, h) <= 0 or right > width or bottom > height:
            raise ValueError("View content is outside RGB canvas")
        for other_x, other_y, other_right, other_bottom in rectangles.values():
            if x < other_right and other_x < right and y < other_bottom and other_y < bottom:
                raise ValueError("Overlapping camera content regions")
        rectangles[role] = x, y, right, bottom
