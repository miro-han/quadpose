"""Bundled Pretendard v1.3.9 for Matplotlib figures and Pillow video labels."""
from functools import lru_cache
from pathlib import Path


FONT_PATH = Path(__file__).with_name('assets') / 'Pretendard-Regular.ttf'


@lru_cache(maxsize=1)
def verified_font():
    from matplotlib.ft2font import FT2Font

    try:
        FT2Font(str(FONT_PATH))
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f'내장 Pretendard 글꼴을 열 수 없습니다 ({FONT_PATH}): {exc}') from exc
    return str(FONT_PATH)


def apply_figure_font(figure):
    from matplotlib.text import Text

    font = verified_font()
    for axes in figure.axes:
        axes.get_xticklabels()
        axes.get_yticklabels()
    for label in figure.findobj(Text):
        properties = label.get_fontproperties().copy()
        properties.set_file(font)
        label.set_fontproperties(properties)


def video_font(size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(str(FONT_PATH), size)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'MP4용 Pretendard 글꼴을 열 수 없습니다 ({FONT_PATH}): {exc}') from exc
