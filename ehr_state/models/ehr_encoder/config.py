from transformers import PretrainedConfig


class EHREncoderConfig(PretrainedConfig):
    model_type = "ehr_state"

    def __init__(
        self,
        text_dim: int = 768,
        dim: int = 768,
        depth: int = 6,
        heads: int = 12,
        kv_heads: int | None = None,
        mlp_dim: int = 3072,
        dropout: float = 0.0,
        max_sequence_length: int | None = 4096,
        position_encoding: str = "age_rope",
        rope_base: float = 10000.0,
        numeric_feature_keys: list[int] | None = None,
        numeric_embedding_dim: int = 24,
        numeric_n_frequencies: int = 48,
        numeric_frequency_init_scale: float = 0.01,
        type_vocab_size: int = 16,  # 15 OMOP clinical table types plus padding/unknown.
        # Fixed IDs: 1 person; 2 observation_period; 3 visit_occurrence; 4 visit_detail;
        # 5 condition_occurrence; 6 drug_exposure; 7 procedure_occurrence;
        # 8 device_exposure; 9 measurement; 10 observation; 11 death; 12 note;
        # 13 note_nlp; 14 specimen; 15 fact_relationship. ID 0 is padding/unknown.
        ffn_alignment: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.text_dim = text_dim
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        self.mlp_dim = mlp_dim
        if (
            isinstance(ffn_alignment, bool)
            or not isinstance(ffn_alignment, int)
            or ffn_alignment < 1
        ):
            raise ValueError("ffn_alignment must be a positive integer")
        self.ffn_alignment = ffn_alignment
        self.dropout = dropout
        self.max_sequence_length = max_sequence_length
        if position_encoding != "age_rope":
            raise ValueError(f"Unsupported position encoding: {position_encoding}")
        if rope_base <= 0:
            raise ValueError("rope_base must be positive")
        self.position_encoding = position_encoding
        self.rope_base = rope_base
        self.numeric_feature_keys = [] if numeric_feature_keys is None else numeric_feature_keys
        self.numeric_embedding_dim = numeric_embedding_dim
        self.numeric_n_frequencies = numeric_n_frequencies
        self.numeric_frequency_init_scale = numeric_frequency_init_scale
        self.type_vocab_size = type_vocab_size
