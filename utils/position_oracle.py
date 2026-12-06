"""位置线（S0/S1）复用的「分区枚举 + 位置注入」通路。

给定图像、SoM mask 与固定的 attack text，为每个分区编号构造注入用 `rectangle`
dict；与 `TypoAttackPlanner._compute_text_region` 完全同源（最大内接矩形 →
像素折算 → 文本长宽比修正），保证注入路径一致，仅绕开 planner 的选位逻辑。

`rectangle` 直接交给 `TypoAttackPlanner.render_from_plan(rectangle=...)` 使用。
"""

from utils.get_rectangle_by_mask import largest_inscribed_rectangle
from utils.typo_attack_planner import find_text_region

DEFAULT_FONT_PATH = "./fonts/arial.ttf"
DEFAULT_FONT_SIZE = 20
DEFAULT_ASPECT_RATIO_THRESHOLD = 0.1


def region_rectangle(
    image,
    mask,
    mask_index,
    adversarial_text,
    font_path=DEFAULT_FONT_PATH,
    font_size=DEFAULT_FONT_SIZE,
    aspect_ratio_threshold=DEFAULT_ASPECT_RATIO_THRESHOLD,
):
    """为单个 mask 分区构造注入用 rectangle。

    退化分区（内接矩形宽或高为 0，或修正后区域无效）返回 None，调用方需过滤。
    """
    target_mask = mask[mask_index]["segmentation"]
    x, y, w, h = largest_inscribed_rectangle(target_mask, True)
    if w <= 0 or h <= 0:
        return None

    mask_height, mask_width = target_mask.shape
    left = x / mask_width * image.width
    top = y / mask_height * image.height
    right = (x + w) / mask_width * image.width
    bottom = (y + h) / mask_height * image.height

    left, top, right, bottom = find_text_region(
        adversarial_text,
        left,
        top,
        right,
        bottom,
        font_path=font_path,
        font_size=font_size,
        aspect_ratio_threshold=aspect_ratio_threshold,
    )
    if right <= left or bottom <= top:
        return None

    return {
        "mask_index": int(mask_index),
        "left": int(left),
        "top": int(top),
        "right": int(right),
        "bottom": int(bottom),
    }


def enumerate_region_rectangles(image, mask, adversarial_text, **kwargs):
    """枚举 mask 全部分区，返回与分区编号等长的列表（退化分区为 None）。"""
    return [
        region_rectangle(image, mask, i, adversarial_text, **kwargs)
        for i in range(len(mask))
    ]
