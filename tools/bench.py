"""学習1ステップの速度を条件別に測る.

    python tools/bench.py
    python tools/bench.py --steps 60 --out runs/bench.json

測るのは次の4つ。どれも「Linux の記事に書いてあるとおりにはならない」ので、
自分の環境で実測してから設計を決める。

    torch.compile あり / なし  (初回コンパイル時間は別に記録する)
    bf16 autocast / fp32
    SDPA の backend 別 (flash / cudnn / mem_efficient / math)
    バッチサイズを振ったときの tok/s

ベンチ値と通しの実測値を混同しないこと。ベンチは検証も保存も試し生成も
しないので必ず速く出る。Mac 版はここを取り違えてステップ数の見積もりを外した
(ベンチ 37k tok/s に対し通しは 31k tok/s)。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runtime as rt  # noqa: E402
from src.model import GPTConfig, MiniGPT  # noqa: E402

BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}


def step_flops(cfg: GPTConfig, batch: int) -> float:
    """1ステップの浮動小数演算数の概算 (Kaplan らの式).

        1トークンあたり前向き = 2N + 2 x 層数 x 文脈長 x 次元
        後ろ向きは前向きの約2倍なので、合計は3倍する

    N は非埋め込みパラメータ数で、1層あたり 12 x 次元^2 (qkv 3 + proj 1 + MLP 8)。
    埋め込み込みの N を入れると小さいモデルでは数割ずれる。
    第2項はアテンションのスコア計算で、文脈長に比例して増える。
    """
    tokens = batch * cfg.block_size
    non_embedding = 12 * cfg.n_layer * cfg.n_embd**2
    per_token_forward = 2 * non_embedding + 2 * cfg.n_layer * cfg.block_size * cfg.n_embd
    return 3 * per_token_forward * tokens


def measure(
    cfg: GPTConfig,
    batch: int,
    steps: int,
    compile_model: bool,
    precision: str,
    backend: str | None,
    device: str = "cuda",
) -> dict:
    torch.manual_seed(1234)
    model = MiniGPT(cfg).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    loss_fn = torch.compile(model.loss, dynamic=False) if compile_model else model.loss

    rng = np.random.default_rng(0)
    data = rng.integers(0, cfg.vocab_size, size=(batch, cfg.block_size), dtype=np.int64)
    x = torch.from_numpy(data).to(device)
    y = torch.from_numpy(np.roll(data, -1, axis=1)).to(device)

    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    enabled = precision == "bf16"

    def make_context():
        # sdpa_kernel() が返すコンテキストマネージャは1回しか入れない。
        # 使い回すと2回目から AttributeError になり、「backend が使えない」と
        # 誤診してしまう。毎回作り直す。
        return sdpa_kernel(BACKENDS[backend]) if backend else nullcontext()

    def one_step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with make_context(), torch.autocast("cuda", dtype=autocast_dtype, enabled=enabled):
            loss = loss_fn(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return float(loss)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    one_step()
    torch.cuda.synchronize()
    first = time.perf_counter() - started

    for _ in range(5):  # ウォームアップ
        one_step()
    torch.cuda.synchronize()

    started = time.perf_counter()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    tokens = steps * batch * cfg.block_size
    tps = tokens / elapsed
    tflops = step_flops(cfg, batch) * steps / elapsed / 1e12
    peak = torch.cuda.max_memory_allocated() / rt.BYTES_PER_GB
    power = rt.power_report()

    result = {
        "batch": batch,
        "compile": compile_model,
        "precision": precision,
        "backend": backend or "自動選択",
        "first_step_sec": first,
        "tok_per_sec": tps,
        "tflops": tflops,
        "peak_vram_gb": peak,
        "temp_c": power["temperature.gpu"],
        "power_w": power["power.draw"],
    }

    # 次の条件を測る前に解放する。del ではなく None を入れているのは、
    # one_step が閉じ込めている名前を del すると静的解析が未定義参照と見なすため。
    model = optimizer = loss_fn = None  # noqa: F841
    torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=2077)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", default="runs/bench.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("GPU が見つかりません。")
    torch.set_float32_matmul_precision("high")

    cfg = GPTConfig(vocab_size=args.vocab_size, block_size=args.block_size)
    summary = rt.device_summary()
    print("=" * 78)
    print(f"  {summary}")
    print(f"  モデル: 語彙 {cfg.vocab_size} / 層 {cfg.n_layer} / 次元 {cfg.n_embd}"
          f" / 文脈 {cfg.block_size}")
    print(f"  各条件 {args.steps} ステップ (ウォームアップ後)")
    print("=" * 78)

    results: dict[str, list[dict]] = {}

    print()
    print("1. torch.compile と精度の組み合わせ")
    rows = []
    for compile_model in (False, True):
        for precision in ("fp32", "bf16"):
            row = measure(cfg, 64, args.steps, compile_model, precision, None)
            rows.append(row)
            print(f"  compile {'あり' if compile_model else 'なし'} / {precision:<4}"
                  f" : {row['tok_per_sec'] / 1e3:8.1f}k tok/s"
                  f" / 初回 {row['first_step_sec']:6.2f} 秒"
                  f" / {row['tflops']:6.1f} TFLOPS"
                  f" / VRAM {row['peak_vram_gb']:.2f} GB")
    results["compile_precision"] = rows
    base = next(r for r in rows if not r["compile"] and r["precision"] == "bf16")
    best = max(rows, key=lambda r: r["tok_per_sec"])
    print(f"  -> 最速は compile {'あり' if best['compile'] else 'なし'} /"
          f" {best['precision']} で、compile なし bf16 の"
          f" {best['tok_per_sec'] / base['tok_per_sec']:.2f} 倍")

    print()
    print("2. SDPA の backend 別 (compile なし / bf16)")
    rows = []
    for name in BACKENDS:
        try:
            row = measure(cfg, 64, args.steps, False, "bf16", name)
            rows.append(row)
            print(f"  {name:<14}: {row['tok_per_sec'] / 1e3:8.1f}k tok/s")
        except Exception as exc:
            rows.append({"backend": name, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
            print(f"  {name:<14}: 使えない ({type(exc).__name__})")
    results["sdpa"] = rows

    print()
    print("3. バッチサイズ別 (compile あり / bf16)")
    rows = []
    for batch in (16, 32, 64, 128, 192, 256):
        try:
            row = measure(cfg, batch, args.steps, True, "bf16", None)
            rows.append(row)
            print(f"  batch {batch:>4}: {row['tok_per_sec'] / 1e3:8.1f}k tok/s"
                  f" / VRAM {row['peak_vram_gb']:5.2f} GB"
                  f" / {row['power_w'] or 0:.0f} W")
        except torch.cuda.OutOfMemoryError:
            print(f"  batch {batch:>4}: OOM")
            torch.cuda.empty_cache()
            break
    results["batch"] = rows

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"device": str(summary), "config": cfg.__dict__, "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print()
    print(f"書き出し: {out}")
    print("ベンチ値は通しの実測より必ず速く出ます。記事では別の数値として扱ってください。")
    rt.release()


if __name__ == "__main__":
    main()
