"""Mac 版 (M1 Max / MLX) と Windows 版 (RTX 5090 / PyTorch) を並べた画像を作る.

    python tools/compare_mac.py --mac-runs E:/ref/1LM/runs

記事の主役になる図なので、数値は必ず両方のログから読む。
片方を手打ちすると、あとで数値が合わなくなったときに追えなくなる。

日本語のラベルを使うので、Windows に入っているフォントを明示的に選ぶ。
指定しないと豆腐 (□) になる。matplotlib は日本語フォントを自動では選ばない。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# Windows に標準で入っている日本語フォントを上から順に探す。
JP_FONT_CANDIDATES = ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP")

BG = "#0b1024"
MAC_COLOR = "#9aa5b1"
WIN_COLOR = "#76c7ff"
ACCENT = "#ff7ba8"


def use_japanese_font() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in JP_FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    print("日本語フォントが見つかりませんでした。ラベルが豆腐になります。")
    return None


def read_curve(path: Path) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """loss.csv から train / val / elapsed を読む.

    step が単調増加になるように末尾から遡る。学習を二重起動すると
    1つのCSVに2つの run が混ざり、step が前後するため。
    """
    train: dict[int, float] = {}
    val: dict[int, float] = {}
    elapsed: dict[int, float] = {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    last = None
    for row in reversed(rows):
        step = int(row["step"])
        if last is not None and step >= last:
            continue
        last = step
        if row.get("train_loss"):
            train[step] = float(row["train_loss"])
        if row.get("val_loss"):
            val[step] = float(row["val_loss"])
        if row.get("elapsed_sec"):
            elapsed[step] = float(row["elapsed_sec"])
    return train, val, elapsed


def style_axis(ax) -> None:
    ax.set_facecolor(BG)
    ax.grid(alpha=0.15)
    for spine in ax.spines.values():
        spine.set_alpha(0.25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mac-runs", default="E:/ref/1LM/runs")
    ap.add_argument("--win-csv", default="runs/loss.csv")
    ap.add_argument("--out", default="docs/images/compare-mac-windows.png")
    ap.add_argument("--title", default="1LM 文字レベル 11.53M")
    args = ap.parse_args()

    # style.use は rcParams を初期化するので、フォント指定より必ず先に呼ぶ。
    # 逆にすると日本語フォントの指定が捨てられ、文字が豆腐になる。
    plt.style.use("dark_background")
    use_japanese_font()
    mac_train, mac_val, mac_elapsed = read_curve(Path(args.mac_runs) / "loss.csv")
    win_train, win_val, win_elapsed = read_curve(Path(args.win_csv))

    mac_seconds = max(mac_elapsed.values())
    win_seconds = max(win_elapsed.values())
    mac_best = min(mac_val.values())
    win_best = min(win_val.values())
    speedup = mac_seconds / win_seconds

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=160)
    fig.patch.set_facecolor(BG)

    # 1枚目: ステップ数を横軸にした学習曲線。重なっていれば同じ学習である。
    ax = axes[0]
    style_axis(ax)
    ax.plot(list(mac_train), list(mac_train.values()), color=MAC_COLOR, lw=1.4,
            label="M1 Max train")
    ax.plot(list(mac_val), list(mac_val.values()), color=MAC_COLOR, lw=1.8,
            ls="--", marker="o", ms=3, label="M1 Max val")
    ax.plot(list(win_train), list(win_train.values()), color=WIN_COLOR, lw=1.4,
            label="RTX 5090 train")
    ax.plot(list(win_val), list(win_val.values()), color=ACCENT, lw=1.8,
            marker="o", ms=3, label="RTX 5090 val")
    ax.set_xlabel("ステップ")
    ax.set_ylabel("交差エントロピー (nats/文字)")
    ax.set_title("同じステップ数での学習曲線", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)

    # 2枚目: 経過秒を横軸にすると速度差がそのまま形に出る。
    ax = axes[1]
    style_axis(ax)
    ax.plot([mac_elapsed[s] for s in mac_val if s in mac_elapsed],
            [mac_val[s] for s in mac_val if s in mac_elapsed],
            color=MAC_COLOR, lw=1.8, marker="o", ms=3, label="M1 Max")
    ax.plot([win_elapsed[s] for s in win_val if s in win_elapsed],
            [win_val[s] for s in win_val if s in win_elapsed],
            color=ACCENT, lw=1.8, marker="o", ms=3, label="RTX 5090")
    ax.set_xscale("log")
    ax.set_xlabel("経過秒 (対数軸)")
    ax.set_ylabel("val loss")
    ax.set_title(f"同じ val loss に到達するまでの時間 ({speedup:.1f} 倍)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)

    # 3枚目: 所要時間の棒グラフ。ここだけ見れば結論が分かる。
    ax = axes[2]
    style_axis(ax)
    bars = ax.bar(
        ["M1 Max\n(MLX)", "RTX 5090\n(PyTorch)"],
        [mac_seconds, win_seconds],
        color=[MAC_COLOR, ACCENT],
        width=0.55,
    )
    for bar, seconds in zip(bars, (mac_seconds, win_seconds), strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, seconds,
                f"{seconds:.1f} 秒", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, mac_seconds * 1.15)  # 棒の上のラベルが枠に当たらないよう余白を取る
    # 出典は両者とも loss.csv の最終ステップ時点。train.py が最後に出す合計時間は
    # そのあとのサンプル生成を含むので 0.5 秒ほど大きくなる。混ぜないこと。
    ax.set_ylabel("最終ステップ時点の経過秒 (loss.csv)")
    ax.set_title(f"所要時間 — {speedup:.2f} 倍速い", loc="left", fontsize=11)

    fig.suptitle(
        f"{args.title}   最良 val loss  M1 Max {mac_best:.4f}  /  "
        f"RTX 5090 {win_best:.4f}  (差 {win_best - mac_best:+.4f})",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    print(f"保存: {out}")
    print(f"  M1 Max   : {mac_seconds:.1f} 秒 / 最良 val {mac_best:.4f}")
    print(f"  RTX 5090 : {win_seconds:.1f} 秒 / 最良 val {win_best:.4f}")
    print(f"  速度比   : {speedup:.2f} 倍")


if __name__ == "__main__":
    main()
