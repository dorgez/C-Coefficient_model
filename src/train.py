"""Train a U-Net from a YAML config, evaluate on val every epoch, log the run.

Run:     uv run python -m src.train configs/experiments/unet_v1.yaml
Timing:  uv run python -m src.train configs/experiments/unet_v1.yaml --timing
         (1 epoch, prints how many epochs fit in 30 min, writes no results row)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import NUM_CLASSES, TrainCrops, read_split
from src.evaluate import evaluate_tiles
from src.losses import build_loss
from src.model import UNet, count_parameters
from src.utils import finish_run, load_config, set_seed, start_run


def make_logger(path: Path):
    """Print to the terminal AND append to a log file you can watch live with:
    Get-Content outputs/runs/<run>/train.log -Wait"""
    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, device, log,
                    progress_every: int = 25) -> float:
    model.train()
    total, batches = 0.0, 0
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if (y != loss_fn.ignore_index).sum() == 0:  # whole batch unlabelled: nothing to learn
            continue
        loss = loss_fn(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()  # cosine schedule is stepped per batch
        total += loss.item()
        batches += 1
        if step % progress_every == 0:
            log(f"    batch {step}/{len(loader)} | loss {total / batches:.3f}")
    return total / max(batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--seed", type=int, help="override the config seed (seed repeats)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.timing:
        cfg["train"]["epochs"] = 1
        cfg["name"] += "_timing"
    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True  # picks the fastest conv kernels for fixed crop size
    device = torch.device("cuda")
    run_dir = start_run(cfg)
    log = make_logger(run_dir / "train.log")
    log(f"Run: {run_dir.name}")

    t, d = cfg["train"], cfg["data"]
    data_src = {"cache": d.get("cache"), "norm_stats": d.get("norm_stats")}  # None = native
    log(f"Data: {data_src['cache'] or 'native cache'}")
    loader = DataLoader(TrainCrops(read_split(t["split"]), d["crop"], d["augment"], **data_src,
                                   color_jitter=d.get("color_jitter"), degrade=d.get("degrade")),
                        batch_size=t["batch_size"], shuffle=True, drop_last=True,
                        num_workers=d["num_workers"], pin_memory=True,
                        persistent_workers=d["num_workers"] > 0,
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    val_names = read_split(cfg["eval"]["split"])

    model = UNet(num_classes=NUM_CLASSES, base=cfg["model"]["base"]).to(device)
    log(f"U-Net base {cfg['model']['base']}: {count_parameters(model):,} parameters")
    loss_fn = build_loss(cfg, log)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                           T_max=t["epochs"] * len(loader))

    history, best = [], {"mIoU": -1.0}
    run_start = time.perf_counter()

    def eta(epoch: int) -> str:  # from the mean epoch time so far
        done = time.perf_counter() - run_start
        left = done / epoch * (t["epochs"] - epoch)
        return f"{done / 60:.0f} min elapsed, ~{left / 60:.0f} min left"

    for epoch in range(1, t["epochs"] + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, device, log)
        train_s = time.perf_counter() - start
        if epoch % cfg["eval"]["every"] and epoch != t["epochs"]:  # val is slow: skip most epochs
            history.append({"epoch": epoch, "train_loss": train_loss, "train_s": train_s})
            log(f"epoch {epoch:3d}/{t['epochs']} | loss {train_loss:.3f} | {train_s:.0f}s | {eta(epoch)}")
            continue

        start = time.perf_counter()
        metrics, cm = evaluate_tiles(model, val_names, device, **data_src)
        val_s = time.perf_counter() - start

        history.append({"epoch": epoch, "train_loss": train_loss, "train_s": train_s,
                        "val_s": val_s, **metrics})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"epoch {epoch:3d}/{t['epochs']} | loss {train_loss:.3f} | val mIoU {metrics['mIoU']:.3f} "
              f"| imp IoU {metrics['impervious_IoU']:.3f} | imp MAE {metrics['imp_frac_MAE']:.3f} "
              f"| {train_s:.0f}s + {val_s:.0f}s | {eta(epoch)}")

        if metrics["mIoU"] > best["mIoU"]:  # model selection on val, never on test
            best = {**metrics, "best_epoch": float(epoch)}
            torch.save(model.state_dict(), run_dir / "best.pt")
            np.save(run_dir / "confusion_matrix.npy", cm)

    log(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    if args.timing:
        per_epoch = train_s + val_s
        log(f"One epoch = {per_epoch:.0f} s -> about {int(1800 // per_epoch)} epochs in 30 min")
        return

    finish_run(run_dir, cfg, best)
    log("Best (val): " + ", ".join(f"{k} {v:.3f}" for k, v in best.items()))


if __name__ == "__main__":
    main()
