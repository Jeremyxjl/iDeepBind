"""Score FASTA records using their precomputed LucaOne matrices."""
import argparse
import csv
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from train import INDEX, MODEL, ROOT, common_options
from models.model_mha import IDeepCSA


def fasta(path):
    name, chunks = None, []
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
            elif line:
                if name is None:
                    raise ValueError(f"Missing FASTA header in {path}")
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks).upper()


class FastaDataset(Dataset):
    def __init__(self, path, rna_dir):
        self.rna_dir = rna_dir
        self.rows = []
        for name, seq in fasta(path):
            key = name.split("|")[-1]
            if not re.fullmatch(r"seq_\d+", key) or not seq:
                raise ValueError(f"Expected >name|seq_N or >seq_N and a sequence in {path}: {name}")
            self.rows.append((name, key, seq))
        if not self.rows:
            raise ValueError(f"No records in {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, key, seq = self.rows[index]
        path = self.rna_dir / f"matrix_{key}.pt"
        matrix = torch.load(path, map_location="cpu", weights_only=True)
        if matrix.shape != (len(seq), 2560):
            raise ValueError(f"Embedding shape {matrix.shape} does not match {key} in {path}")
        return matrix


def check_sequences(datasets, reference):
    expected = {}
    for data in datasets:
        for _, key, seq in data.rows:
            if expected.setdefault(key, seq) != seq:
                raise ValueError(f"Conflicting FASTA sequences for {key}")
    for key, seq in fasta(reference):
        if key in expected and expected.pop(key) != seq:
            raise ValueError(f"FASTA sequence for {key} differs from {reference}")
        if not expected:
            return
    raise ValueError(f"{next(iter(expected))} is missing from {reference}")


@torch.inference_mode()
def predict(args, model, length, protein, data, output):
    matrix = torch.load(args.protein_dir / f"matrix_{protein}.pt",
                        map_location="cpu", weights_only=True)
    if matrix.size(0) > length:
        raise ValueError(f"{protein} exceeds training length {length}")
    matrix = torch.nn.functional.pad(matrix, (0, 0, 0, length - matrix.size(0)))
    matrix = matrix.to(args.device, torch.float32)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers)
    scores = []
    for batch in loader:
        logits = model(batch.to(args.device, torch.float32), matrix.expand(len(batch), -1, -1))[0]
        scores.extend(logits.softmax(1)[:, 1].tolist())
        if len(scores) % (25 * args.batch_size) == 0:
            print(f"{protein} {len(scores)}/{len(data)}", flush=True)
    path = output / f"{protein}_predictions.tsv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["fasta_id", "seq_name", "Seq", "Protein", "probability", "prediction"])
        for (name, key, seq), score in zip(data.rows, scores):
            writer.writerow([name, key, seq, protein, score, int(score >= 0.5)])
    print(f"{len(scores)} predictions saved to {path}", flush=True)


def load_checkpoint(path):
    # Only the bundled checkpoints include NumPy metrics and RNG state.
    bundled = {ROOT / "weight" / f"iDeepBind-{loss}.pth" for loss in ("CE", "WCE")}
    if path.resolve() not in bundled:
        return torch.load(path, map_location="cpu", weights_only=True)

    import numpy as np
    from importlib import import_module

    multiarray = import_module("numpy._core.multiarray" if np.__version__.startswith("2.")
                               else "numpy.core.multiarray")

    # The two files use different NumPy module names. PyTorch 2.5 matches
    # allowlisted functions by module and name.
    def alias(func, module):
        def wrapper(*args):
            return func(*args)
        wrapper.__module__ = module
        wrapper.__name__ = wrapper.__qualname__ = func.__name__
        return wrapper

    allowed = [np.ndarray, np.dtype, type(np.dtype("uint32")), type(np.dtype("float64")),
               alias(multiarray.scalar, "numpy.core.multiarray"),
               alias(multiarray._reconstruct, "numpy.core.multiarray"),
               alias(multiarray._reconstruct, "numpy._core.multiarray")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.set_defaults(loss=None)
    parser.add_argument("--protein-length", type=int,
                        help="Maximum training protein length used for padding")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fasta", type=Path)
    parser.add_argument("--protein", help="Protein ID matching matrix_<ID>.pt in --protein-dir")
    parser.add_argument("--reference", type=Path, help="FASTA used to generate the RNA matrices")
    args = parser.parse_args()
    if args.protein is not None and not re.fullmatch(r"[A-Za-z0-9_.+-]+", args.protein):
        parser.error("Invalid --protein ID. Use letters, digits, underscores, dots, plus or minus signs.")
    if args.fasta and not args.protein:
        parser.error("--fasta requires --protein")
    checkpoint = args.checkpoint or args.result_dir / (args.loss or "CE") / "best.pth"
    state = load_checkpoint(checkpoint)
    length = state.get("protein_length", args.protein_length)
    if length is None or length < 1:
        parser.error("Supply the training padding length with --protein-length")
    if args.protein_length is not None and args.protein_length != length:
        parser.error(f"--protein-length must match the checkpoint ({length})")
    loss = state.get("loss", args.loss)
    if loss is None:
        parser.error("Specify --loss CE or --loss WCE for this checkpoint")
    if args.loss and args.loss != loss:
        parser.error(f"--loss must match the checkpoint ({loss})")
    config = state["config"]
    if "loss" not in state and ("class_weights" in config) != (loss == "WCE"):
        parser.error("--loss does not match the checkpoint class weights")
    model = IDeepCSA(**{key: config[key] for key in MODEL})
    model.load_state_dict(state["model_state_dict"])
    model.to(args.device).eval()
    output = args.result_dir / loss
    output.mkdir(parents=True, exist_ok=True)
    proteins = [args.protein] if args.protein else ["SND1", "FXR1"]
    datasets = {p: FastaDataset(args.fasta or args.example_dir / f"{p}_test.fasta",
                                args.rna_dir) for p in proteins}
    reference = INDEX / "process_data/train_val_test_unique_sequences.fasta"
    if args.reference or (args.rna_dir == INDEX / "rna" and reference.exists()):
        check_sequences(datasets.values(), args.reference or reference)
    for protein, data in datasets.items():
        predict(args, model, length, protein, data, output)


if __name__ == "__main__":
    main()
