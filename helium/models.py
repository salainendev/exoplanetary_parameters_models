"""Neural architectures for absorption-profile parameter retrieval."""

import math
from pathlib import Path

import torch
from torch import nn

CHRONOS_REVISION = "a971ba21945c4f1796b17a91fe69214b5f4ad472"


class SqueezeExcitation(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.SiLU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class ResidualConvBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1
    ):
        super().__init__()
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding="same", dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding="same", dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SqueezeExcitation(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.act_out = nn.SiLU()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        out += residual
        return self.act_out(out)


class AdvancedConvFeatureExtractor(nn.Module):
    def __init__(self, in_channels=1, output_dim=512, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResidualConvBlock(
            64, 128, kernel_size=3, dilation=1, dropout=dropout
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=2, stride=2), nn.BatchNorm1d(128), nn.SiLU()
        )
        self.block2 = ResidualConvBlock(
            128, 256, kernel_size=3, dilation=2, dropout=dropout
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=2, stride=2), nn.BatchNorm1d(256), nn.SiLU()
        )
        self.block3 = ResidualConvBlock(
            256, 512, kernel_size=3, dilation=4, dropout=dropout
        )
        self.global_pool = nn.AdaptiveAvgPool1d(25)
        flatten_dim = 25 * 512
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, 1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        x = self.down2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.head(x)
        return x


class MultiHeadConv1DRegressor(nn.Module):
    def __init__(
        self,
        input_channels=1,
        output_dim=1,
        num_heads=5,
        hidden_dims=(512, 256),
        dropout=0.2,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.output_dim = output_dim
        feat_dim = hidden_dims[0]
        self.feature_extractor = AdvancedConvFeatureExtractor(
            in_channels=input_channels, output_dim=feat_dim, dropout=dropout
        )
        layers = []
        prev_dim = feat_dim
        for hidden_dim in hidden_dims[1:]:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.SiLU(),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        self.shared_features = nn.Sequential(*layers)
        self.pred_heads = nn.ModuleList(
            [nn.Linear(prev_dim, self.output_dim) for _ in range(num_heads)]
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        features = self.feature_extractor(x)
        features = self.shared_features(features)
        preds = torch.stack([head(features) for head in self.pred_heads], dim=1)
        return preds


class BinaryConv1DClassifier(nn.Module):
    def __init__(self, input_channels=1, hidden_dims=(512, 256, 128), dropout=0.2):
        super().__init__()
        self.feature_extractor = AdvancedConvFeatureExtractor(
            in_channels=input_channels, output_dim=hidden_dims[0], dropout=dropout
        )
        layers = []
        prev_dim = hidden_dims[0]
        for hidden_dim in hidden_dims[1:]:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.SiLU(),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        features = self.feature_extractor(x)
        return self.classifier(features).squeeze(1)

    def predict(self, x, threshold=0.5):
        probs = self.forward(x)
        return (probs >= threshold).int()


class AttentionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=12, dropout=0.2):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.input_proj(x).unsqueeze(1)
        query = self.query_proj(x).unsqueeze(1)
        attended, _ = self.multihead_attn(query, h, h)
        out = self.norm(h + attended)
        out = self.dropout(out)
        return out.squeeze(1)


class MultiHeadChronosRegressor(nn.Module):
    def __init__(
        self,
        encoder,
        tokenizer,
        output_dim=1,
        num_heads=5,
        hidden_dims=(512, 256),
        num_attn_heads=16,
        dropout=0.2,
    ):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.num_heads = num_heads
        self.output_dim = output_dim
        input_dim = encoder.config.d_model
        layers = []
        layers.append(AttentionHead(input_dim, hidden_dims[0], num_attn_heads, dropout))
        prev_dim = hidden_dims[0]
        for hidden_dim in hidden_dims[1:]:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.SiLU(),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        self.shared_features = nn.Sequential(*layers)
        self.pred_heads = nn.ModuleList(
            [nn.Linear(prev_dim, self.output_dim) for _ in range(num_heads)]
        )

    def forward(self, x):
        x_cpu = x.cpu()
        tokens = self.tokenizer.context_input_transform(x_cpu)
        token_ids = tokens[0] if isinstance(tokens, tuple) else tokens
        token_ids = token_ids.to(self.encoder.device)
        enc_out = self.encoder(input_ids=token_ids).last_hidden_state
        emb = enc_out[:, -1, :]
        features = self.shared_features(emb)
        preds = torch.stack([head(features) for head in self.pred_heads], dim=1)
        return preds


class ChronosRegressor(nn.Module):
    def __init__(self, encoder, tokenizer, output_dim=1):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        layers = []
        prev_dim = 512
        hidden_dims = [512, 256, 128]
        num_heads = 16
        dropout = 0.2
        for i, hidden_dim in enumerate(hidden_dims):
            if i == 0:
                layers.append(AttentionHead(prev_dim, hidden_dim, num_heads, dropout))
            else:
                layers.extend(
                    [
                        nn.Linear(prev_dim, hidden_dim),
                        nn.SiLU(),
                        nn.BatchNorm1d(hidden_dim),
                        nn.Dropout(dropout),
                    ]
                )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        x_cpu = x.cpu()
        tokens = self.tokenizer.context_input_transform(x_cpu)
        token_ids = tokens[0] if isinstance(tokens, tuple) else tokens
        token_ids = token_ids.to(self.encoder.device)
        enc_out = self.encoder(input_ids=token_ids).last_hidden_state
        return self.head(enc_out[:, -1, :])


class ChronosClassifier(nn.Module):
    def __init__(self, encoder, tokenizer, output_dim=1):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.encoder.requires_grad_(False)
        layers = []
        prev_dim = 512
        hidden_dims = [512, 256, 128]
        num_heads = 16
        dropout = 0.2
        for i, hidden_dim in enumerate(hidden_dims):
            if i == 0:
                layers.append(AttentionHead(prev_dim, hidden_dim, num_heads, dropout))
            else:
                layers.extend(
                    [
                        nn.Linear(prev_dim, hidden_dim),
                        nn.SiLU(),
                        nn.BatchNorm1d(hidden_dim),
                        nn.Dropout(dropout),
                    ]
                )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.head = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_cpu = x.cpu()
        tokens = self.tokenizer.context_input_transform(x_cpu)
        token_ids = tokens[0] if isinstance(tokens, tuple) else tokens
        token_ids = token_ids.to(self.encoder.device)
        enc_out = self.encoder(input_ids=token_ids).last_hidden_state
        embedding = enc_out[:, -1, :]
        logits = self.head(embedding)
        proba = self.sigmoid(logits)
        return proba.squeeze(1)

    def predict(self, x, threshold=0.5):
        probs = self.forward(x)
        return (probs >= threshold).int()


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=101):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class SpectralParamTwoTowerBalanced(nn.Module):
    def __init__(
        self,
        seq_len=101,
        d_model=128,
        nhead=4,
        num_layers=5,
        dim_feedforward=256,
        dropout=0.1,
        proj_dim=128,
    ):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, seq_len)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.spec_pool = nn.AdaptiveAvgPool1d(1)
        self.spec_head = nn.Sequential(
            nn.Linear(d_model, proj_dim), nn.BatchNorm1d(proj_dim)
        )
        self.param_a_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, proj_dim),
        )
        self.param_b_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, proj_dim),
        )
        self.param_bn = nn.BatchNorm1d(proj_dim * 2)
        self.param_proj = nn.Linear(proj_dim * 2, proj_dim)

    def forward(self, S, a, b):
        x = self.input_proj(S.unsqueeze(-1))
        x = self.pos_encoder(x)
        x = self.encoder(x)
        z_spec = self.spec_pool(x.transpose(1, 2)).squeeze(-1)
        z_spec = self.spec_head(z_spec)
        z_a = self.param_a_encoder(a.unsqueeze(-1))
        z_b = self.param_b_encoder(b.unsqueeze(-1))
        z_param = torch.cat([z_a, z_b], dim=-1)
        z_param = self.param_bn(z_param)
        z_param = self.param_proj(z_param)
        return (z_spec, z_param, z_a, z_b)


def build_model(target, family, device="cpu", *, pretrained=False):
    """Construct a parameter model, including the wind model's LoRA adapter."""
    if target not in {"xuv", "he", "msw", "h2a", "ranker"}:
        raise ValueError(f"Unknown target: {target}")
    if target == "ranker":
        return SpectralParamTwoTowerBalanced().to(device)
    if family == "conv":
        model = (
            BinaryConv1DClassifier()
            if target == "h2a"
            else MultiHeadConv1DRegressor(num_heads=1 if target == "msw" else 5)
        )
    elif family == "transformer":
        if pretrained:
            from chronos import ChronosPipeline

            base = ChronosPipeline.from_pretrained(
                "amazon/chronos-t5-small",
                revision=CHRONOS_REVISION,
                dtype=torch.float32,
            )
            encoder, tokenizer = base.model.model.encoder, base.tokenizer
        else:
            # The paper checkpoints contain the complete encoder, including its embeddings.
            from chronos import ChronosConfig
            from transformers import T5Config, T5EncoderModel

            config = T5Config.from_json_file(
                Path(__file__).with_name("chronos") / "config.json"
            )
            tokenizer = ChronosConfig(**config.chronos_config).create_tokenizer()
            encoder = T5EncoderModel(config).encoder
        if target == "h2a":
            model = ChronosClassifier(encoder, tokenizer)
        elif target == "msw":
            from peft import LoraConfig, TaskType, get_peft_model

            model = ChronosRegressor(encoder, tokenizer)
            model.encoder.requires_grad_(False)
            model.encoder = get_peft_model(
                model.encoder,
                LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=2,
                    lora_alpha=256,
                    target_modules=["q", "k", "v", "o"],
                    lora_dropout=0.1,
                    bias="none",
                ),
            )
        else:
            encoder.requires_grad_(True)
            model = MultiHeadChronosRegressor(encoder, tokenizer)
    else:
        raise ValueError(f"Unknown model family: {family}")
    return model.to(device)


def load_model(target, family, weights="weights", device="cpu"):
    name = "ranker_model.pth" if target == "ranker" else f"{target}_{family}.pth"
    path = Path(weights) / name
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(
            f"Missing checkpoint {path}. Run git lfs pull in the repository."
        )
    model = build_model(target, family, device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
