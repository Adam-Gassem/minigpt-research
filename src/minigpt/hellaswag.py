"""Zero-shot HellaSwag accuracy of pretrained checkpoints.

HellaSwag (Zellers et al. 2019) gives a context and four candidate endings, one of them
correct; the endings were chosen adversarially so that shallow statistics don't find the
right one. A language model scores each ending by its average per-token loss given the
context and picks the lowest (the "acc_norm"-style scoring of llm.c and nanoGPT, which
normalises by length). Random guessing gives 25%; GPT-2 small (124M) gets about 29-31%.

    uv run python -m minigpt.hellaswag runs/fineweb-swiglu-s0 runs/fineweb-gpt2-s0 ...

Writes hellaswag.json into each run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from minigpt.posttrain import load

REPO_ID = "Rowan/hellaswag"  # the dataset authors' copy on the Hugging Face Hub


def download(data_dir: str | Path = "data") -> Path:
    """The 10,042 validation examples as JSON lines (ctx, endings, label)."""
    path = Path(data_dir) / "hellaswag" / "hellaswag_val.jsonl"
    if not path.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        parquet = hf_hub_download(REPO_ID, "data/validation-00000-of-00001.parquet",
                                  repo_type="dataset", local_dir=path.parent)  # fmt: skip
        rows = pq.read_table(parquet).to_pylist()
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps({"ctx": r["ctx"], "endings": list(r["endings"]),
                                    "label": int(r["label"])}) + "\n")  # fmt: skip
    return path


def render(example: dict, enc) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Tokens (4, T) of context + each ending, a mask (4, T) over ending tokens, the label."""
    ctx = enc.encode(example["ctx"])
    rows, masks = [], []
    for ending in example["endings"]:
        end = enc.encode(" " + ending)
        rows.append(ctx + end)
        masks.append([0] * len(ctx) + [1] * len(end))
    T = max(len(r) for r in rows)
    tokens = torch.zeros(4, T, dtype=torch.long)
    mask = torch.zeros(4, T, dtype=torch.long)
    for i, (r, m) in enumerate(zip(rows, masks, strict=True)):
        tokens[i, : len(r)] = torch.tensor(r)
        mask[i, : len(m)] = torch.tensor(m)
    return tokens, mask, example["label"]


@torch.no_grad()
def predict(model, tokens: torch.Tensor, mask: torch.Tensor) -> int:
    """Index of the ending with the lowest mean loss over its own tokens."""
    logits, _ = model(tokens)
    losses = F.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(), tokens[:, 1:].flatten(), reduction="none"
    ).view(tokens.size(0), -1)
    m = mask[:, 1:].float()
    return int(((losses * m).sum(1) / m.sum(1)).argmin())


def evaluate(model, path: Path, device: str, limit: int | None = None) -> dict:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    model.eval()
    amp = dict(device_type=device.split(":")[0], dtype=torch.bfloat16,
               enabled=device.startswith("cuda"))  # fmt: skip
    correct = total = 0
    with open(path) as f:
        for line in f:
            tokens, mask, label = render(json.loads(line), enc)
            with torch.autocast(**amp):
                correct += predict(model, tokens.to(device), mask.to(device)) == label
            total += 1
            if limit and total >= limit:
                break
    return {"accuracy": correct / total, "correct": correct, "examples": total}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories holding model.pt")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    path = download()
    for run in args.runs:
        out = Path(run) / "hellaswag.json"
        if out.exists() and not args.limit:
            print(f"{run}: done already ({json.loads(out.read_text())['accuracy']:.4f})")
            continue
        model, _ = load(Path(run) / "model.pt", args.device)
        result = evaluate(model, path, args.device, args.limit)
        if not args.limit:
            out.write_text(json.dumps(result))
        print(f"{run}: {result['accuracy']:.4f} ({result['correct']}/{result['examples']})")


if __name__ == "__main__":
    main()
