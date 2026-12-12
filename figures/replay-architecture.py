"""Render the replay architecture with Pillow. Run: python figures/replay-architecture.py"""

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def cjk_font(bold):
    weight = "Bold" if bold else "Regular"
    names = [
        os.environ.get("CJK_BOLD_FONT" if bold else "CJK_FONT", ""),
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for name in names:
        if name and Path(name).is_file():
            return name
    raise FileNotFoundError("Set CJK_FONT and CJK_BOLD_FONT to Chinese font files.")


SCALE = 2
WIDTH, HEIGHT = 1560, 760
INK = "#172F43"
MUTED = "#41596A"
LINE = "#ABB8C0"
TEAL = "#07685F"
image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
draw = ImageDraw.Draw(image)


def coords(values):
    return tuple(round(v * SCALE) for v in values)


@lru_cache
def font(size, bold):
    return ImageFont.truetype(cjk_font(bold), size * SCALE)


def text(x, y, content, size, color=INK, bold=False, center=False):
    draw.text(
        coords((x, y)), content, font=font(size, bold), fill=color,
        anchor="mm" if center else "lm",
    )


def line(x1, y1, x2, y2, color=LINE, width=2):
    draw.line(coords((x1, y1, x2, y2)), fill=color, width=width * SCALE)


def panel(bounds, fill, border, radius=15, width=2):
    draw.rounded_rectangle(
        coords(bounds), radius=radius * SCALE, fill=fill, outline=border, width=width * SCALE
    )


def downward_arrow(x, top, bottom, color):
    line(x, top, x, bottom - 6, color, 3)
    draw.polygon(coords((x - 7, bottom - 10, x + 7, bottom - 10, x, bottom)), fill=color)


def execution_path(x, title, content, metric, observation, highlight=False):
    w, y, end = 476, 213, 543
    color = TEAL if highlight else INK
    panel((x, y, x + w, end), "#EAF6F1" if highlight else "#F6F8FA",
          "#348A79" if highlight else "#C4CDD3", width=3 if highlight else 2)
    left = x + 27
    text(left, y + 46, title, 36, color, bold=True)
    for idx, row in enumerate(content):
        text(left, y + 103 + 42 * idx, row, 25, MUTED)
    line(left, y + 211, x + w - 27, y + 211, "#8AB4A9" if highlight else "#C9D1D7")
    text(left, y + 250, metric, 28, color, bold=True)
    text(left, y + 297, observation, 23, MUTED)


panel((476, 21, 1084, 135), "#F1F4F6", LINE)
text(780, 59, "冻结的真实 Agent 轨迹", 34, bold=True, center=True)
text(780, 105, "按统一字段构造工作负载与策略对照", 24, MUTED, center=True)

line(780, 135, 780, 166)
line(272, 166, 1288, 166)
downward_arrow(272, 166, 206, MUTED)
downward_arrow(780, 166, 206, TEAL)
downward_arrow(1288, 166, 206, MUTED)

execution_path(
    34, "CPU 离散事件模拟",
    ["单读通道与虚拟页池", "用虚拟时钟推进预取、恢复和释放"],
    "模型内的总额外等待 J", "比较各策略在冻结轨迹上的表现",
)
execution_path(
    542, "真实资源回放",
    ["用 SGLang HiCacheFile 读取本地文件", "读入有限 DRAM 页槽并逐页校验"],
    "墙钟额外等待与实际读量", "200 次文件回放，无模型前向",
    highlight=True,
)
execution_path(
    1050, "SGLang 单卡推理",
    ["GPU 显存、DRAM 与后备存储", "客户端提交请求，引擎执行模型推理"],
    "客户端 TTFT 与吞吐", "正式推理待测，已完成 0 / 63 次",
)

line(34, 589, 1526, 589)
text(36, 628, "模型验证", 26, bold=True)
text(36, 679, "小规模合成实例", 25, bold=True)
text(36, 719, "逐例穷举最优值，核对求解器", 24, MUTED)
line(771, 658, 771, 731)
text(806, 679, "固定初始状态的快照", 25, bold=True)
text(806, 719, "改变容量或带宽，重复判定零等待可行性以求资源边界", 24, MUTED)

image.save(Path(__file__).with_name("replay-architecture.png"), dpi=(240, 240), optimize=True)
