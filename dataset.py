import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class HDRNetDatasetProtein(Dataset):
    """Cache padded protein embeddings for reuse across splits."""

    REQUIRED_COLUMNS = ("seq_name", "Protein", "label")

    def __init__(
        self,
        tsv_path,
        rna_embedding_dir,
        prot_embedding_dir,
        protein_embedding_cache=None,
        max_protein_length=None,
    ):
        self.tsv_path = tsv_path
        self.rna_embedding_dir = rna_embedding_dir
        self.prot_embedding_dir = prot_embedding_dir

        table = pd.read_csv(
            tsv_path,
            sep="\t",
            usecols=list(self.REQUIRED_COLUMNS),
            dtype={"seq_name": "string", "Protein": "category", "label": "int8"},
        )
        if table[list(self.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError(f"Missing values found in required columns of '{tsv_path}'.")

        valid_seq_names = table["seq_name"].str.fullmatch(r"seq_\d+")
        if not valid_seq_names.all():
            invalid = table.loc[~valid_seq_names, "seq_name"].iloc[0]
            raise ValueError(f"Invalid seq_name '{invalid}' in '{tsv_path}'; expected seq_<integer>.")
        self.seq_indices = table["seq_name"].str[4:].astype(np.int32).to_numpy()

        protein_column = table["Protein"]
        self.protein_names = tuple(str(name) for name in protein_column.cat.categories)
        self.protein_codes = protein_column.cat.codes.to_numpy(dtype=np.int16)
        self.labels = table["label"].to_numpy(dtype=np.int8)
        invalid_labels = np.setdiff1d(np.unique(self.labels), np.array([0, 1], dtype=np.int8))
        if invalid_labels.size:
            raise ValueError(f"Labels must be 0 or 1 in '{tsv_path}', got {invalid_labels.tolist()}.")

        if protein_embedding_cache is None:
            self.protein_embedding_cache = self._build_protein_cache()
        else:
            missing = [name for name in self.protein_names if name not in protein_embedding_cache]
            if missing:
                preview = ", ".join(missing[:5])
                raise ValueError(
                    f"Protein cache is missing {len(missing)} protein(s) required by "
                    f"'{tsv_path}': {preview}"
                )
            if max_protein_length is None:
                raise ValueError("max_protein_length is required when reusing a protein cache.")
            self.protein_embedding_cache = protein_embedding_cache
            self.max_length = max_protein_length

    def _protein_path(self, protein_name):
        return os.path.join(self.prot_embedding_dir, f"matrix_{protein_name}.pt")

    @staticmethod
    def _load_tensor(path):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            # Compatibility with older PyTorch versions without weights_only.
            return torch.load(path, map_location="cpu")

    def _build_protein_cache(self):
        cache = {}
        max_length = 0
        for protein_name in self.protein_names:
            path = self._protein_path(protein_name)
            embedding = self._load_tensor(path)
            if embedding.ndim != 2:
                raise ValueError(f"Protein embedding for '{protein_name}' must be a 2-D tensor.")
            cache[protein_name] = embedding
            max_length = max(max_length, embedding.size(0))

        self.max_length = max_length
        for protein_name, embedding in cache.items():
            padding_size = max_length - embedding.size(0)
            if padding_size > 0:
                embedding = torch.cat(
                    (embedding, embedding.new_zeros(padding_size, embedding.size(1))),
                    dim=0,
                )
            cache[protein_name] = embedding
        return cache

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq_name = f"seq_{int(self.seq_indices[idx])}"
        protein_name = self.protein_names[int(self.protein_codes[idx])]
        rna_path = os.path.join(self.rna_embedding_dir, f"matrix_{seq_name}.pt")

        rna_embedding = self._load_tensor(rna_path)
        if rna_embedding.ndim != 2:
            raise ValueError(f"RNA embedding for '{seq_name}' must be a 2-D tensor.")
        protein_embedding = self.protein_embedding_cache[protein_name]
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        return rna_embedding, protein_embedding, label, seq_name
