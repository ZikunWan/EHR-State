import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class TextEncoder(nn.Module):
    def __init__(self, model_name_or_path: str, embed_dim: int = 768, freeze_bert: bool = False):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name_or_path, output_hidden_states=True)
        self.bert_model = AutoModel.from_pretrained(model_name_or_path, config=config)
        if freeze_bert:
            for param in self.bert_model.parameters():
                param.requires_grad = False
        hidden_size = getattr(config, "hidden_size", embed_dim)
        self.hidden_size = hidden_size
        self.mlp_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self._init_projection(hidden_size)
        self.ensure_parameters_contiguous()

    def _init_projection(self, hidden_size: int) -> None:
        nn.init.constant_(self.logit_scale, math.log(1 / 0.07))
        for layer in self.mlp_embed:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=hidden_size**-0.5)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def encode_text(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        model_inputs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
        }
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids

        output = self.bert_model(**model_inputs)
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]
        return self.mlp_embed(pooled)

    def forward(
        self, text1: dict[str, torch.Tensor], text2: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text1_features = F.normalize(self.encode_text(text1), dim=-1)
        text2_features = F.normalize(self.encode_text(text2), dim=-1)
        return text1_features, text2_features, self.logit_scale.exp()

    def ensure_parameters_contiguous(self) -> None:
        with torch.no_grad():
            for _name, param in self.named_parameters():
                if not param.data.is_contiguous():
                    param.data = param.data.contiguous()
