"""Tiện ích trình bày cho notebook: định dạng số kiểu Việt Nam, bảng đẹp, lưu biểu đồ."""
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"

BLUE, ORANGE, GREEN, RED, GRAY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#a0aec0"


def vn(x, d=0):
    """Định dạng số kiểu Việt Nam: 1.234.567,8"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def setup():
    """Thiết lập giao diện biểu đồ thống nhất."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "legend.frameon": False,
    })


def save_fig(name):
    """Lưu biểu đồ hiện tại vào reports/figures/<name>.png (tên ASCII) rồi hiển thị."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def thousands(ax, axis="y"):
    """Hiển thị trục với dấu chấm phân cách hàng nghìn."""
    f = FuncFormatter(lambda v, _: vn(v))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def say(text):
    """Hiển thị đoạn Markdown (dùng cho nhận xét có số liệu tính tự động)."""
    display(Markdown(text))


def show_table(df, index=False, caption=None):
    """Hiển thị bảng gọn đẹp, số định dạng kiểu Việt Nam."""
    fmt = {}
    for c in df.columns:
        if df[c].dtype.kind in "iu":
            fmt[c] = lambda v: vn(v)
        elif df[c].dtype.kind == "f":
            fmt[c] = lambda v: vn(v, 2)
    sty = df.style.format(fmt)
    if not index:
        sty = sty.hide(axis="index")
    if caption:
        sty = sty.set_caption(caption)
    sty = sty.set_table_styles([
        {"selector": "th", "props": [("background-color", "#edf2f7"), ("text-align", "left")]},
        {"selector": "caption", "props": [("font-weight", "bold"), ("text-align", "left"), ("font-size", "105%")]},
    ])
    display(sty)
