"""Are two machines' results the same bit for bit? Rollouts of two result folders, and the network's layers.

    python experiments/cross_gpu_compare.py rollouts <folder A> <folder B> [--out <file.md>]
    python experiments/cross_gpu_compare.py network <weights.pt> <out.npz>      # once on each GPU
    python experiments/cross_gpu_compare.py network-diff <a.npz> <b.npz> [--out <file.md>]

`rollouts` pairs every .npz under A with the same path under B: identical, or the first frame where bodies part
and their largest distance after 0.5, 1 and 2 s. `network` runs the trained body network's layers on fixed random
inputs (deterministic mode, 20, 50 and 61 rows) and saves each output; `network-diff` compares two such files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def rollouts(a: Path, b: Path) -> list[str]:
    lines = ["| file | result |", "|---|---|"]
    for fa in sorted(a.rglob("*.npz")):
        rel = fa.relative_to(a)
        fb = b / rel
        if not fb.exists():
            lines.append(f"| {rel.as_posix()} | missing in B |")
            continue
        x, y = np.load(fa), np.load(fb)
        same = set(x.files) == set(y.files) and all(
            x[k].shape == y[k].shape and x[k].tobytes() == y[k].tobytes() for k in x.files)
        text = "identical"
        if not same and "p" in x.files and "p" in y.files:
            fps = float(x["fps"]) if "fps" in x.files else 60.0
            n = min(len(x["p"]), len(y["p"]))
            d = 1000 * np.linalg.norm(x["p"][:n] - y["p"][:n], axis=-1).reshape(n, -1).max(1)
            first = int(np.argmax(d > 0))
            text = (f"differs from frame {first} ({first / fps:.2f} s); largest mm at 0.5 / 1 / 2 s: "
                    + " / ".join(f"{d[min(int(t * fps), n - 1)]:.3g}" for t in (0.5, 1, 2)))
        elif not same:
            text = "differs"
        lines.append(f"| {rel.as_posix()} | {text} |")
    same = sum(line.endswith("| identical |") for line in lines)
    return [f"{same} of {len(lines) - 2} files identical. A: {a}; B: {b}.", ""] + lines


def network(weights: Path, out: Path) -> None:
    from rodeo.solvers.common import set_deterministic
    set_deterministic(True)
    import torch
    from rodeo.nn.body_gnn import load_weights

    net = load_weights(weights)
    g = torch.Generator().manual_seed(0)
    arrays = {}
    with torch.no_grad():
        for rows in (20, 50, 61):
            x = torch.randn(rows, net.config.node_channels, generator=g).cuda()
            first = net.input_encoder[0]
            hidden = net.input_encoder(x)
            arrays.update({
                f"{rows}_linear": first(x), f"{rows}_matmul_no_bias": x @ first.weight.T,
                f"{rows}_encoder": hidden, f"{rows}_layernorm": net.output_norm(hidden),
                f"{rows}_direction_head": torch.tanh(net.direction_head(net.output_norm(hidden))),
                f"{rows}_silu": torch.nn.functional.silu(x), f"{rows}_tanh": torch.tanh(x),
                f"{rows}_linear_cpu": first.cpu()(x.cpu())})
            net.cuda()
    np.savez(out, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=str(torch.version.cuda),
             **{k: v.cpu().numpy() for k, v in arrays.items()})
    print(f"{torch.cuda.get_device_name()} → {out}")


def network_diff(a: Path, b: Path) -> list[str]:
    x, y = np.load(a), np.load(b)
    lines = [f"A: {x['gpu']} (torch {x['torch']}, CUDA {x['cuda']}); B: {y['gpu']} (torch {y['torch']}, CUDA {y['cuda']}).",
             "", "| output | result | largest difference | elements that differ |", "|---|---|---|---|"]
    for k in x.files:
        if k in ("gpu", "torch", "cuda"):
            continue
        d = np.abs(x[k] - y[k])
        same = x[k].tobytes() == y[k].tobytes()
        lines.append(f"| {k} | {'identical' if same else 'differs'} | {d.max():.2e} | {(d > 0).mean() * 100:.0f} % |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["rollouts", "network", "network-diff"])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.mode == "network":
        network(args.a, args.b)
        return
    text = "\n".join(rollouts(args.a, args.b) if args.mode == "rollouts" else network_diff(args.a, args.b)) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
