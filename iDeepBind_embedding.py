"""Generate per-position LucaOne v2.0 matrices for iDeepBind."""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
MODEL = Path("llm/models/lucagplm/v2.0/token_level,span_level,seq_level,structure_level",
             "lucaone_gplm/20231125113045/checkpoint-step17600000")


def fasta(path):
    name, parts = None, []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name = line[1:].strip().split(maxsplit=1)
                if not name:
                    raise ValueError(f"Empty FASTA header in {path}")
                name, parts = name[0], []
            elif name is None:
                raise ValueError(f"Expected FASTA header in {path}")
            else:
                parts.extend(line.split())
    if name is None:
        raise ValueError(f"No FASTA records in {path}")
    yield name, "".join(parts)


def records(args):
    for path in args.rna_fasta:
        for name, seq in fasta(path):
            yield "gene", name.split("|")[-1], seq
    for path in args.rna_tsv:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                yield "gene", row["seq_name"], row["Seq"]
    for path in args.protein_fasta:
        for name, seq in fasta(path):
            fields = name.split("|")
            key = fields[1] if len(fields) >= 3 and fields[0] in ("sp", "tr") else fields[0]
            yield "prot", key, seq[:-1] if seq.endswith("*") else seq


def unique_records(args):
    seen = {}
    for kind, key, seq in records(args):
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", key):
            raise ValueError(f"Invalid sequence ID: {key!r}")
        seq = seq.upper()
        alphabet = "ACGTUNRYKMSWBDHV" if kind == "gene" else "ABCDEFGHIKLMNOPQRSTUVWXYZ"
        if not seq or set(seq) - set(alphabet):
            raise ValueError(f"Empty or invalid {kind} sequence: {key}")
        digest = hashlib.sha256(seq.encode()).digest()
        if (kind, key) in seen:
            if seen[kind, key] != digest:
                raise ValueError(f"Different sequences share the same ID: {key}")
            continue
        seen[kind, key] = digest
        yield kind, key, seq


def embed(predict, checkpoint, device, kind, key, seq, window):
    import torch

    # Use overlapping windows for long inputs. Keep each position only once.
    pieces = []
    end = 0
    while end < len(seq):
        stop = min(len(seq), end + (window // 2 if end else window))
        start = max(0, stop - window)
        segment = seq[start:stop]
        matrix, _ = predict(str(checkpoint), [key, kind, segment], "right", "matrix",
                            truncation_seq_length=len(segment), device=device,
                            matrix_add_special_token=False)
        if matrix is None:
            raise RuntimeError(f"LucaOne failed for {key}. Try a smaller --window or --device cpu.")
        if matrix.shape != (len(segment), 2560):
            raise ValueError(f"Unexpected matrix shape for {key}: {matrix.shape}")
        pieces.append(torch.as_tensor(matrix[end - start:], dtype=torch.float16))
        end = stop
    return torch.cat(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rna-fasta", nargs="+", type=Path, default=[])
    parser.add_argument("--protein-fasta", nargs="+", type=Path, default=[])
    parser.add_argument("--rna-tsv", nargs="+", type=Path, default=[], help="TSV with seq_name and Seq")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "embedding")
    parser.add_argument("--lucaone-dir", type=Path, required=True, help="LucaOneApp root containing algorithms/")
    parser.add_argument("--model-dir", type=Path, help="LucaOneApp models/ directory containing llm/")
    parser.add_argument("--device", help="cpu, cuda, or cuda:0 (default: automatic)")
    parser.add_argument("--window", type=int, default=3000)
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing matrices")
    args = parser.parse_args()
    if not (args.rna_fasta or args.protein_fasta or args.rna_tsv):
        parser.error("Supply --rna-fasta, --protein-fasta or --rna-tsv")
    if args.window < 2:
        parser.error("--window must be at least 2")

    app = args.lucaone_dir.resolve()
    checkpoint = (args.model_dir or app / "models").resolve() / MODEL
    if not (app / "algorithms/llm/lucagplm/get_embedding.py").is_file():
        parser.error(f"Missing LucaOneApp code under {app}. Set --lucaone-dir.")
    if not checkpoint.is_dir():
        parser.error(f"Missing checkpoint {checkpoint}. Set --model-dir.")
    sys.path[:0] = [str(app), str(app / "algorithms")]
    import torch
    from algorithms.llm.lucagplm.get_embedding import predict_embedding

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    print(f"LucaOne v2.0 on {device}, output: {args.output_dir}", flush=True)
    written = skipped = 0
    for kind, key, seq in unique_records(args):
        directory = args.output_dir / ("rna" if kind == "gene" else "protein")
        path = directory / f"matrix_{key}.pt"
        if path.is_file() and not args.overwrite:
            skipped += 1
            continue
        directory.mkdir(parents=True, exist_ok=True)
        matrix = embed(predict_embedding, checkpoint, device, kind, key, seq, args.window)
        # An interrupted write must not leave a partial matrix for the next run.
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(matrix, stream)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(path)
        written += 1
        if written <= 2 or written % 100 == 0:
            print(f"Saved {written}: {path} {tuple(matrix.shape)}", flush=True)
    print(f"Saved {written}, skipped {skipped} existing matrices.")


if __name__ == "__main__":
    main()

