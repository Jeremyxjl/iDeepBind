from torch import nn
from models.cross_attention import MultiHeadAttention
from torch.nn import Module


class MLPClassifier(Module):
    def __init__(
        self,
        hidden_size,
        dropout,
    ):
        super(MLPClassifier, self).__init__()

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(hidden_size, 512)
        self.fc4 = nn.Linear(512, 128)
        self.fc5 = nn.Linear(128, 2)

        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.global_avg_pool(x.permute(0, 2, 1))
        x = x.view(x.size(0), -1)
        x = self.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.gelu(self.fc4(x))
        x = self.dropout(x)
        return self.fc5(x)


class IDeepCSA(Module):

    def __init__(
        self,
        hidden_size,
        heads,
        omics_of_interest_size,
        other_omic_size,
        dropout,
    ):
        super().__init__()

        self.cross_attention_layer_protein = MultiHeadAttention(
            num_attention_heads=heads,
            attention_head_size=omics_of_interest_size // heads,
            hidden_size=hidden_size,
            attention_probs_dropout_prob=0,
            max_position_embeddings=0,
            omics_of_interest_size=omics_of_interest_size,
            other_omic_size=other_omic_size,
            position_embedding_type="absolute"
        )

        self.rna_self_attention = MultiHeadAttention(
            num_attention_heads=heads,
            attention_head_size=omics_of_interest_size // heads,
            hidden_size=omics_of_interest_size,
            attention_probs_dropout_prob=0,
            max_position_embeddings=0,
            omics_of_interest_size=omics_of_interest_size,
            other_omic_size=omics_of_interest_size,
            position_embedding_type="absolute"
        )
        self.rna_self_attention_norm = nn.LayerNorm(omics_of_interest_size)
        self.mlp = MLPClassifier(omics_of_interest_size, dropout)

    def forward(
            self,
            dna_embedding,
            protein_embedding
    ):

        cross_attn_output = self.cross_attention_layer_protein.forward(
            hidden_states=dna_embedding,
            encoder_hidden_states=protein_embedding,
        )

        new_dna_embedding = cross_attn_output["embeddings"]

        rna_attn_output = self.rna_self_attention.forward(
            hidden_states=new_dna_embedding,
        )
        new_dna_embedding = self.rna_self_attention_norm(
            rna_attn_output["embeddings"]
        )

        attention_scores = cross_attn_output["attention_scores"]
        rna_attention_scores = rna_attn_output["attention_scores"]
        output = self.mlp(new_dna_embedding)

        return output, new_dna_embedding, attention_scores, rna_attention_scores
