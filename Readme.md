# iDeepBind

iDeepBind predicts whether an RNA sequence binds to a given protein.

## Setup

Run all commands from the repository root.

- Python 3.10
- PyTorch 2.5.1
- **[LucaOne](https://github.com/LucaOne/LucaOne)**

```bash
conda create -n iDeepBind python=3.10 -y
conda activate iDeepBind
python -m pip install torch==2.5.1 numpy pandas scikit-learn
```

Both training and prediction read **LucaOne embeddings**. If you already have compatible matrices, skip to [training](#2-train-the-classifier) and replace `embedding/rna` and `embedding/protein` with your directories throughout.

To generate embeddings, install LucaOneApp and its dependencies separately. You will need the LucaOne v2.0 checkpoint `checkpoint-step17600000` and its matching logs. The embedding script expects the following layout under your LucaOneApp directory.

```text
LucaOneApp/
├── algorithms/llm/lucagplm/get_embedding.py
└── models/llm/
    ├── logs/lucagplm/v2.0/token_level,span_level,seq_level,structure_level/
    │   └── lucaone_gplm/20231125113045/logs.txt
    └── models/lucagplm/v2.0/token_level,span_level,seq_level,structure_level/
        └── lucaone_gplm/20231125113045/checkpoint-step17600000/
```

If the model files are stored separately, pass `--model-dir` pointing to the directory that contains `llm/`.

## Quick start

This example uses **weighted cross-entropy (WCE)** with a weight of 1 for non-binding pairs and 2 for binding pairs.

The [example directory](example/) contains the training and validation tables, two test sets and a protein FASTA.

### 1. Generate embeddings

Replace `/path/to/LucaOneApp` with your installation path. The following command extracts the two proteins used in the example to avoid embedding all 167 proteins.

```bash
mkdir -p embedding

python iDeepBind_embedding.py \
  --device cpu \
  --lucaone-dir /path/to/LucaOneApp \
  --rna-tsv example/PaRPI_HDRNet_train.tsv example/PaRPI_HDRNet_validation.tsv \
  --rna-fasta example/SND1_test.fasta example/FXR1_test.fasta \
  --protein-fasta example/proteins.fasta \
  --output-dir embedding
```

Each `.pt` file contains a float16 tensor of shape `[sequence_length, 2560]`, excluding special tokens. Long sequences are processed in overlapping windows of up to 3,000 positions by default (`--window`).

Existing files are skipped. If you change a sequence or the LucaOne checkpoint, use `--overwrite` or choose a new output directory.

### 2. Train the classifier

```bash
python train.py --loss WCE \
  --device cuda:1 \
  --train-tsv example/PaRPI_HDRNet_train.tsv \
  --validation-tsv example/PaRPI_HDRNet_validation.tsv \
  --rna-dir embedding/rna --protein-dir embedding/protein \
  --result-dir result
```

Training saves the checkpoint with the lowest validation loss to `result/WCE/best.pth`.

Training uses Adam with an initial learning rate of 0.0004 and runs for up to 200 epochs. After five consecutive epochs without improvement in validation loss, the learning rate is halved. Training stops after 8 consecutive epochs without improvement.

### 3. Predict binding for both test sets

```bash
python predict_fasta.py \
  --checkpoint result/WCE/best.pth \
  --loss WCE --protein-length 910 \
  --protein SND1 --fasta example/SND1_test.fasta \
  --rna-dir embedding/rna --protein-dir embedding/protein \
  --result-dir result

python predict_fasta.py \
  --checkpoint result/WCE/best.pth \
  --loss WCE --protein-length 910 \
  --protein FXR1 --fasta example/FXR1_test.fasta \
  --rna-dir embedding/rna --protein-dir embedding/protein \
  --result-dir result
```

Training and prediction use CUDA when available and otherwise run on CPU. Use `--device cpu` or `--device cuda:0` to select a device. Reduce `--batch-size` from its default of 32 if memory is limited.

### 4. Predict with the bundled weights

To skip training, run the following command after generating embeddings. The bundled WCE model uses the maximum protein length from the full training set (2,804 residues) for padding. Keep this value when switching test proteins.

```bash
python predict_fasta.py \
  --checkpoint weight/iDeepBind-WCE.pth \
  --loss WCE --protein-length 2804 \
  --protein SND1 --fasta example/SND1_test.fasta \
  --rna-dir embedding/rna --protein-dir embedding/protein \
  --result-dir result/pretrained
```

**Optional CE model.** For unweighted cross-entropy (CE), train with `--loss CE` and predict with `--checkpoint result/CE/best.pth --loss CE`. To use the bundled CE model, pass `--checkpoint weight/iDeepBind-CE.pth --loss CE --protein-length 2804`.

## New protein and RNA sequences

Run the commands below from the repository root using the FASTA files in [example/](example/). To score your own sequences, replace the protein and RNA FASTA paths and set `--protein` to the matching protein ID.

| Input file                  | Example header                   | Use                                    |
| --------------------------- | -------------------------------- | -------------------------------------- |
| `example/proteins.fasta`  | `>SND1`, `>FXR1`             | Protein sequences for both predictions |
| `example/SND1_test.fasta` | `>test_SND1_274250\|seq_169257` | RNA sequences to score against SND1    |
| `example/FXR1_test.fasta` | `>test_FXR1_343204\|seq_248893` | RNA sequences to score against FXR1    |

For new inputs, use a unique `seq_<integer>` ID for each distinct RNA, either alone or after the final `|` in the header. Use 101-nucleotide RNAs to match the training examples. For mixed lengths, add `--batch-size 1` to the prediction command. The bundled WCE model accepts proteins up to 2,804 residues long.

### 1. Generate embeddings for both inputs

```bash
python iDeepBind_embedding.py \
  --lucaone-dir /path/to/LucaOneApp \
  --protein-fasta example/proteins.fasta \
  --rna-fasta example/SND1_test.fasta example/FXR1_test.fasta \
  --output-dir embedding/custom \
  --overwrite
```

The `--overwrite` option regenerates matrices for the supplied IDs. For example, `>SND1` produces `embedding/custom/protein/matrix_SND1.pt`, and the first SND1 test record produces `embedding/custom/rna/matrix_seq_169257.pt`.

### 2. Predict binding

Use the protein ID without the leading `>`. Keep `--protein-length 2804` for the bundled WCE model.

```bash
python predict_fasta.py \
  --device cuda:1 \
  --checkpoint weight/iDeepBind-WCE.pth \
  --loss WCE --protein-length 2804 \
  --protein SND1 \
  --fasta example/SND1_test.fasta \
  --rna-dir embedding/custom/rna \
  --protein-dir embedding/custom/protein \
  --result-dir result/custom

python predict_fasta.py \
  --device cuda:1 \
  --checkpoint weight/iDeepBind-WCE.pth \
  --loss WCE --protein-length 2804 \
  --protein FXR1 \
  --fasta example/FXR1_test.fasta \
  --rna-dir embedding/custom/rna \
  --protein-dir embedding/custom/protein \
  --result-dir result/custom
```

The commands write `SND1_predictions.tsv` and `FXR1_predictions.tsv` to `result/custom/WCE/`, with one row per RNA in FASTA order.

## License

Copyright © 2026 iDeepBind contributors.

The [iDeepBind Non-Commercial Academic Research License](LICENSE) permits use, modification, and redistribution of the original iDeepBind source code **only for non-commercial academic research**. Other uses require prior written permission from the relevant copyright holders.

This license excludes datasets, example sequences, model weights, checkpoints, and third-party components. Check the applicable terms for those materials separately.
