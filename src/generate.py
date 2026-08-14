"""生成 (サンプリング) 処理.

学習済みモデルは「次の1文字の確率分布」しか出さない。
そこからどう1文字を選ぶかがサンプリングで、ここの設定だけで
同じモデルが「壊れた繰り返し」と「それっぽい返答」の間を行き来する。

CLI (chat_cli.py) と Web API (server.py) はどちらもこのモジュールを呼ぶ。

MLX 版との違いは1つだけ。MLX の mx.random.categorical に相当する処理を
torch.multinomial で書いている。乱数生成器が違うので、同じシードでも
同じ文字列は出ない。生成物を比較するときは複数回試して傾向で見ること。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import MiniGPT  # noqa: E402
from src.tokenizer import ASSISTANT, END, USER, CharTokenizer  # noqa: E402

DEFAULTS = {
    "temperature": 0.8,
    "top_k": 40,
    "repetition_penalty": 1.15,
    "max_new_tokens": 200,
}


def load_bundle(
    ckpt_dir: str | Path, device: str | torch.device | None = None
) -> tuple[MiniGPT, CharTokenizer]:
    ckpt = Path(ckpt_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CharTokenizer.load(ckpt / "tokenizer.json")
    model = MiniGPT.from_pretrained(ckpt, device=device)
    model.eval()  # Dropout を切る。忘れると返答が毎回ぶれる。
    return model, tokenizer


def _apply_repetition_penalty(
    logits: torch.Tensor, recent: list[int], penalty: float
) -> torch.Tensor:
    if penalty == 1.0 or not recent:
        return logits
    idx = torch.tensor(sorted(set(recent)), device=logits.device, dtype=torch.long)
    values = logits[idx]
    logits[idx] = torch.where(values > 0, values / penalty, values * penalty)
    return logits


def _sample(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k and 0 < top_k < logits.numel():
        # 上位k個より小さいロジットを -inf にして選択肢から外す。
        threshold = torch.topk(logits, top_k).values.min()
        logits = torch.where(
            logits < threshold, torch.full_like(logits, -float("inf")), logits
        )
    probs = F.softmax(logits.float(), dim=-1)
    return int(torch.multinomial(probs, num_samples=1))


@torch.no_grad()
def generate_stream(
    model: MiniGPT,
    prompt_ids: list[int],
    max_new_tokens: int = DEFAULTS["max_new_tokens"],
    temperature: float = DEFAULTS["temperature"],
    top_k: int = DEFAULTS["top_k"],
    repetition_penalty: float = DEFAULTS["repetition_penalty"],
    stop_ids: tuple[int, ...] = (),
    penalty_window: int = 64,
    device: str | torch.device | None = None,
) -> Iterator[int]:
    if device is None:
        device = next(model.parameters()).device
    ids = list(prompt_ids)
    block = model.cfg.block_size
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = torch.tensor([ids[-block:]], dtype=torch.long, device=device)
            logits = model(context)[0, -1]
            logits = _apply_repetition_penalty(
                logits, generated[-penalty_window:], repetition_penalty
            )
            next_id = _sample(logits, temperature, top_k)
            if next_id in stop_ids:
                return
            ids.append(next_id)
            generated.append(next_id)
            yield next_id
    finally:
        if was_training:
            model.train()


def build_chat_prompt(
    tokenizer: CharTokenizer,
    history: list[tuple[str, str]],
    user_text: str,
    block_size: int,
) -> list[int]:
    """会話履歴を1本のトークン列にする.

    学習コーパスと完全に同じ並び (<|user|>...<|assistant|>...<|end|>) にすることが重要。
    ここが1文字でも違うとモデルは「知らない書式」として扱い、返答が崩れる。
    """
    ids: list[int] = []
    for past_user, past_bot in history:
        ids += tokenizer.encode(f"{USER}{past_user}{ASSISTANT}{past_bot}{END}")
    ids += tokenizer.encode(f"{USER}{user_text}{ASSISTANT}")
    # 文脈長を超えたら古い方から切る。block_size が短いので会話はすぐ忘れる。
    return ids[-block_size:]


def chat_stream(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    history: list[tuple[str, str]],
    user_text: str,
    **kwargs,
) -> Iterator[str]:
    prompt = build_chat_prompt(tokenizer, history, user_text, model.cfg.block_size)
    stop_ids = (tokenizer.end_id, tokenizer.user_id)
    for token_id in generate_stream(model, prompt, stop_ids=stop_ids, **kwargs):
        yield tokenizer.decode([token_id])


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/final")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    ap.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    ap.add_argument(
        "--repetition-penalty", type=float, default=DEFAULTS["repetition_penalty"]
    )
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULTS["max_new_tokens"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    model, tokenizer = load_bundle(args.ckpt)
    print(f"入力: {args.prompt}")
    print("出力: ", end="", flush=True)
    for piece in chat_stream(
        model,
        tokenizer,
        [],
        args.prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
    ):
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
