"""Train iDeepBind on precomputed LucaOne embeddings."""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from dataset import HDRNetDatasetProtein
from models.model_mha import IDeepCSA

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "embedding"
MODEL = dict(hidden_size=2560, heads=4, omics_of_interest_size=512,
             other_omic_size=2560, dropout=0.3)


def common_options(parser):
    parser.add_argument("--example-dir", type=Path, default=ROOT / "example")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--rna-dir", type=Path, default=INDEX / "rna")
    parser.add_argument("--protein-dir", type=Path,
                        default=INDEX / "protein")
    parser.add_argument("--loss", type=str.upper, choices=["CE", "WCE"], default="CE")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = denominator = 0.
    targets, scores = [], []
    with torch.set_grad_enabled(training):
        for step, (rna, protein, labels, _) in enumerate(loader, 1):
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(rna.to(device, torch.float32), protein.to(device, torch.float32))[0]
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            else:
                targets.extend(labels.tolist())
                scores.extend(logits.softmax(1)[:, 1].tolist())
            # CrossEntropyLoss averages by the sum of target weights for WCE.
            mass = labels.numel() if criterion.weight is None else criterion.weight[labels].sum().item()
            total += loss.item() * mass
            denominator += mass
            if step % 100 == 0:
                phase = "train" if training else "validation"
                print(f"{phase} {step}/{len(loader)} loss={total / denominator:.5f}", flush=True)
    return total / denominator, targets, scores


def main():
    from sklearn.metrics import roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--train-tsv", type=Path,
                        help="Training table (default: PaRPI_HDRNet_train.tsv under --example-dir)")
    parser.add_argument("--validation-tsv", type=Path,
                        help="Validation table (default: PaRPI_HDRNet_validation.tsv under --example-dir)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, help="Random sample limit per split for quick runs")
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("epochs and max-samples must be positive")
    torch.manual_seed(args.seed)
    train_tsv = args.train_tsv or args.example_dir / "PaRPI_HDRNet_train.tsv"
    validation_tsv = args.validation_tsv or args.example_dir / "PaRPI_HDRNet_validation.tsv"
    train = HDRNetDatasetProtein(train_tsv, args.rna_dir, args.protein_dir)
    valid = HDRNetDatasetProtein(validation_tsv,
                                 args.rna_dir, args.protein_dir,
                                 train.protein_embedding_cache, train.max_length)

    def loader(data, shuffle):
        if args.max_samples:
            data = Subset(data, torch.randperm(len(data))[:args.max_samples].tolist())
        return DataLoader(data, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers)

    train_loader, valid_loader = loader(train, True), loader(valid, False)
    output = args.result_dir / args.loss
    output.mkdir(parents=True, exist_ok=True)
    print(f"{args.device} {args.loss} train={len(train_loader.dataset)} "
          f"validation={len(valid_loader.dataset)} output={output}", flush=True)
    model = IDeepCSA(**MODEL).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    weights = torch.tensor([1., 2.], device=args.device) if args.loss == "WCE" else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    best, stale = float("inf"), 0
    with (output / "metrics.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["epoch", "lr", "train_loss", "validation_loss", "validation_auc"])
        for epoch in range(1, args.epochs + 1):
            train_loss, _, _ = run_epoch(model, train_loader, criterion, args.device, optimizer)
            val_loss, labels, scores = run_epoch(model, valid_loader, criterion, args.device)
            auc = roc_auc_score(labels, scores) if len(set(labels)) == 2 else float("nan")
            writer.writerow([epoch, optimizer.param_groups[0]["lr"], train_loss, val_loss, auc])
            stream.flush()
            print(f"Epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f} AUC={auc:.5f}", flush=True)
            if val_loss < best:
                best, stale = val_loss, 0
                torch.save(dict(model_state_dict=model.state_dict(), config=MODEL,
                                protein_length=train.max_length, loss=args.loss,
                                epoch=epoch, validation_loss=best), output / "best.pth")
            else:
                stale += 1
                if stale >= 8:
                    break
                if stale == 5:
                    optimizer.param_groups[0]["lr"] *= 0.5


if __name__ == "__main__":
    main()
