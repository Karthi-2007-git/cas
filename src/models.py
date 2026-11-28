from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel


class ResNetClassifier(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.encoder = resnet50(weights=ResNet50_Weights.DEFAULT)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


class HybridResNetDiffusionClassifier(nn.Module):
    """ResNet classifier with a shared forward-diffusion robustness branch.

    The noisy view is produced with the standard variance-preserving forward
    diffusion equation and fused with the clean ResNet representation. This is
    a diffusion-conditioned classifier, not a generative diffusion model.
    """

    def __init__(self, num_classes: int = 2, noise_level: float = 0.35, eval_views: int = 4):
        super().__init__()
        if not 0.0 <= noise_level < 1.0:
            raise ValueError("noise_level must be in [0, 1)")
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.noise_level = noise_level
        self.eval_views = eval_views  # 0 restores the original (mismatched) eval path
        self.time_embedding = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(features * 2 + 64),
            nn.Linear(features * 2 + 64, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        clean_features = self.encoder(images)
        if not self.training and self.eval_views > 0:
            return self._eval_forward(images, clean_features)
        if self.training:
            timestep = torch.rand(images.shape[0], 1, device=images.device)
        else:
            timestep = torch.full(
                (images.shape[0], 1), self.noise_level, device=images.device
            )
        alpha = 1.0 - timestep.clamp(0.0, 1.0)
        noise = torch.randn_like(images) if self.training else torch.zeros_like(images)
        noisy_images = alpha.sqrt().view(-1, 1, 1, 1) * images + (
            1.0 - alpha
        ).sqrt().view(-1, 1, 1, 1) * noise
        noisy_features = self.encoder(noisy_images)
        time_features = self.time_embedding(timestep)
        return self.classifier(
            torch.cat((clean_features, noisy_features, time_features), dim=1)
        )

    def _eval_forward(self, images: torch.Tensor, clean_features: torch.Tensor) -> torch.Tensor:
        """Inference that matches training: average over noisy views.

        The original eval path fed a dimmed, noise-free image at a fixed t,
        which the classifier never saw during training.  Here we draw
        ``eval_views`` timesteps on a fixed grid with seeded noise and
        average the logits, so evaluation is deterministic and in-distribution.
        Noise is drawn per batch, so logits depend slightly (~1e-2) on batch
        composition; keep --eval-batch-size fixed across compared runs.
        """
        generator = torch.Generator(device=images.device).manual_seed(0)
        grid = torch.linspace(0.1, 0.9, self.eval_views, device=images.device)
        total = None
        for t in grid:
            timestep = torch.full((images.shape[0], 1), float(t), device=images.device)
            alpha = 1.0 - timestep
            noise = torch.randn(images.shape, generator=generator, device=images.device)
            noisy = alpha.sqrt().view(-1, 1, 1, 1) * images + (1.0 - alpha).sqrt().view(-1, 1, 1, 1) * noise
            logits = self.classifier(
                torch.cat((clean_features, self.encoder(noisy), self.time_embedding(timestep)), dim=1)
            )
            total = logits if total is None else total + logits
        return total / self.eval_views


class AttentionPool(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(tokens).squeeze(-1), dim=1)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=1)


class DinoClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        attention_pooling: bool = False,
        freeze_backbone: bool = False,
        num_classes: int = 2,
        dinov3_arch: str = "vitb16",
    ):
        super().__init__()
        self.encoder = _load_vision_encoder(model_name, dinov3_arch)
        self.attention_pooling = attention_pooling
        config = getattr(self.encoder, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(self.encoder, "embed_dim", None)
        if hidden_size is None:
            raise ValueError("The checkpoint must expose config.hidden_size")
        self.pool = AttentionPool(hidden_size) if attention_pooling else None
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_classes),
        )
        if freeze_backbone:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = _encoder_output(self.encoder, images)
        cls_token, patch_tokens = _extract_features(output, num_register_tokens(self.encoder))
        features = self.pool(patch_tokens) if self.pool is not None and patch_tokens is not None else cls_token
        return self.classifier(features)


def _load_vision_encoder(model_name: str, dinov3_arch: str = "vitb16") -> nn.Module:
    """Load either a Transformers checkpoint or an accepted Meta .pth file."""
    path = Path(model_name).expanduser()
    if path.is_file() or path.suffix == ".pth":
        repo = path.parent.parent / "dinov3"
        if not (repo / "hubconf.py").is_file():
            repo = Path(__file__).resolve().parents[1] / "dinov3"
        if not (repo / "hubconf.py").is_file():
            raise FileNotFoundError(
                "Meta DINOv3 checkpoints require the bundled dinov3 repository "
                "or a Transformers model directory."
            )
        # torch.hub uses hubconf.py and passes the accepted local checkpoint
        # through the official architecture-specific constructor.
        if not dinov3_arch.startswith("vit"):
            raise ValueError("dinov3_arch must be a DINOv3 ViT hub name such as vitb16")
        return torch.hub.load(
            str(repo), f"dinov3_{dinov3_arch}", source="local", weights=str(path)
        )
    return AutoModel.from_pretrained(model_name)


def _encoder_output(encoder: nn.Module, images: torch.Tensor):
    try:
        return encoder(pixel_values=images)
    except (TypeError, ValueError):
        # The Meta reference implementation exposes features with
        # is_training=True rather than a Transformers-style output object.
        return encoder(images, is_training=True)


def _extract_features(output, num_register_tokens: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(output, list):
        output = output[0]
    if isinstance(output, dict) and "x_norm_clstoken" in output:
        cls_token = output.get("x_norm_clstoken")
        patches = output.get("x_norm_patchtokens")
        return cls_token, patches
    cls_token = getattr(output, "pooler_output", None)
    tokens = getattr(output, "last_hidden_state", None)
    if tokens is None:
        raise RuntimeError("Encoder output has no supported token features")
    if cls_token is None:
        cls_token = tokens[:, 0]
    # Hugging Face DINOv2-with-registers / DINOv3 order tokens as
    # [CLS, register_1..register_R, patch_1..patch_P].  Registers carry no
    # spatial content, so they are excluded from patch pooling.
    start = 1 + num_register_tokens
    return cls_token, tokens[:, start:] if tokens.shape[1] > start else None


def num_register_tokens(encoder: nn.Module) -> int:
    config = getattr(encoder, "config", None)
    return int(getattr(config, "num_register_tokens", 0) or 0) if config is not None else 0


def transformer_blocks(encoder: nn.Module) -> nn.ModuleList | None:
    """Return the encoder's stack of transformer blocks (largest ModuleList)."""
    best = None
    for module in encoder.modules():
        if isinstance(module, nn.ModuleList) and (best is None or len(module) > len(best)):
            best = module
    return best


def configure_trainable_blocks(encoder: nn.Module, trainable_blocks: int) -> None:
    """Freeze the encoder, then unfreeze its last ``trainable_blocks`` blocks.

    -1 unfreezes everything; 0 keeps the whole encoder frozen.  The final
    norm layer is unfrozen whenever any block is.
    """
    if trainable_blocks < 0:
        for p in encoder.parameters():
            p.requires_grad = True
        return
    for p in encoder.parameters():
        p.requires_grad = False
    if trainable_blocks == 0:
        return
    blocks = encoder.stages if hasattr(encoder, "stages") else transformer_blocks(encoder)
    if blocks is None:
        raise ValueError("could not locate transformer blocks for partial fine-tuning")
    for block in list(blocks)[-trainable_blocks:]:
        for p in block.parameters():
            p.requires_grad = True
    for name, module in encoder.named_children():
        if name in {"norm", "layernorm"}:
            for p in module.parameters():
                p.requires_grad = True


class AlphaGate(nn.Module):
    """Per-image gate alpha in (0, 1) that mixes global (CLS) and local (pooled patch) evidence."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.cls_norm = nn.LayerNorm(hidden_size)
        self.patch_norm = nn.LayerNorm(hidden_size)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 1),
        )

    def forward(self, cls_token: torch.Tensor, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c, p = self.cls_norm(cls_token), self.patch_norm(pooled)
        alpha = torch.sigmoid(self.gate(torch.cat((c, p), dim=1)))
        return alpha * c + (1.0 - alpha) * p, alpha.squeeze(1)


class CompactConvTokenEncoder(nn.Module):
    """Small CNN trained from scratch, exposed as global + local tokens.

    Four stride-2 conv stages turn a 96x96 cell into a 6x6 grid of 128-d
    local tokens; their mean is the global token.  Used for the CPU-scale
    study, where the encoder must be trainable but no pretrained weights are
    involved, so any change in representation is caused by the loss.
    """

    returns_tokens = True

    def __init__(self, width: int = 32):
        super().__init__()
        def stage(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            )
        self.blocks = nn.ModuleList([stage(3, width), stage(width, width * 2), stage(width * 2, width * 4), stage(width * 4, width * 4)])
        self.embed_dim = width * 4

    @property
    def stages(self) -> list[nn.Module]:
        return list(self.blocks)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = images
        for block in self.blocks:
            x = block(x)
        tokens = x.flatten(2).transpose(1, 2)
        return tokens.mean(1), tokens


class ResNetTokenEncoder(nn.Module):
    """ResNet-50 exposed as tokens, so the CAS head works on CNN features too.

    The global token is the average-pooled feature (what ResNet's own
    classifier sees) and the 7x7 grid of layer4 features (2048-d each, for a
    224 input) are the local tokens.  The alpha gate then mixes global and
    local CNN evidence exactly as it mixes CLS and patch tokens for a ViT.
    """

    is_resnet = True
    returns_tokens = True

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.body = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.body.fc = nn.Identity()
        self.embed_dim = 2048

    @property
    def stages(self) -> list[nn.Module]:
        b = self.body
        return [b.layer1, b.layer2, b.layer3, b.layer4]

    def train(self, mode: bool = True):
        """Keep BatchNorm statistics of frozen stages fixed during partial fine-tuning."""
        super().train(mode)
        if mode:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.body
        x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, 2048)
        return tokens.mean(1), tokens


def load_initial_weights(model: nn.Module, checkpoint: str) -> dict[str, int]:
    """Initialise a CAS model from an earlier run's best.pt.

    Understands three checkpoint layouts:
    * ResNetClassifier (runs/resnet50): ``encoder.<resnet>`` -> ``encoder.body.<resnet>``; fc dropped
    * DinoClassifier (runs/dinov3-*): ``encoder.*`` and ``pool.*`` copied as is; old classifier dropped
    * ContrastiveAlphaSegregator (src.train_cv): copied as is
    Only tensors whose name and shape match are loaded; counts are returned.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    target = model.state_dict()
    is_resnet = getattr(model.encoder, "is_resnet", False)
    mapped = {}
    for key, value in state.items():
        new = key
        if is_resnet and key.startswith("encoder.") and not key.startswith("encoder.body."):
            if key.startswith("encoder.fc."):
                continue
            new = "encoder.body." + key[len("encoder."):]
        if key.startswith("classifier.") and not isinstance(model.classifier, nn.Linear):
            continue
        if new in target and target[new].shape == value.shape:
            mapped[new] = value
    missing_encoder = [k for k in target if k.startswith("encoder.") and k not in mapped]
    model.load_state_dict(mapped, strict=False)
    report = {"loaded": len(mapped), "encoder_missing": len(missing_encoder),
              "encoder_total": sum(1 for k in target if k.startswith("encoder."))}
    if report["encoder_missing"] > 0.1 * report["encoder_total"]:
        raise ValueError(f"checkpoint does not match the encoder: {report}")
    return report


class ContrastiveAlphaSegregator(nn.Module):
    """Contrastive Alpha Segregator (CAS).

    ViT (or ResNet-50, ``model_name="resnet50"``) encoder -> global token +
    attention-pooled local tokens -> alpha gate ->
    fused feature z.  Two heads read z: a linear classifier (cross-entropy)
    and a projection head whose L2-normalised output is trained with the
    cross-subject supervised contrastive loss.  ``fusion`` selects the
    ablation: "alpha" (proposed), "cls" or "patch".
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 2,
        projection_dim: int = 128,
        fusion: str = "alpha",
        trainable_blocks: int = 4,
        dinov3_arch: str = "vits16",
        encoder: nn.Module | None = None,
    ):
        super().__init__()
        if fusion not in {"alpha", "cls", "patch"}:
            raise ValueError("fusion must be 'alpha', 'cls' or 'patch'")
        if encoder is None and model_name in {"resnet50", "resnet-50"}:
            encoder = ResNetTokenEncoder()
        if encoder is None and model_name == "compactcnn":
            encoder = CompactConvTokenEncoder()
        self.encoder = encoder if encoder is not None else _load_vision_encoder(model_name, dinov3_arch)
        config = getattr(self.encoder, "config", None)
        hidden = getattr(config, "hidden_size", None) or getattr(self.encoder, "embed_dim", None)
        if hidden is None:
            raise ValueError("encoder must expose config.hidden_size or embed_dim")
        self.registers = num_register_tokens(self.encoder)
        self.fusion = fusion
        self.pool = AttentionPool(hidden)
        self.gate = AlphaGate(hidden)
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Linear(hidden, num_classes)
        proj_hidden = min(hidden, 512)
        self.projector = nn.Sequential(
            nn.Linear(hidden, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, projection_dim)
        )
        configure_trainable_blocks(self.encoder, trainable_blocks)

    def features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if getattr(self.encoder, "returns_tokens", False):
            cls_token, patches = self.encoder(images)
        else:
            cls_token, patches = _extract_features(_encoder_output(self.encoder, images), self.registers)
        if patches is None:
            raise RuntimeError("encoder returned no patch tokens")
        pooled = self.pool(patches)
        if self.fusion == "alpha":
            fused, alpha = self.gate(cls_token, pooled)
        elif self.fusion == "cls":
            fused, alpha = cls_token, torch.ones(images.shape[0], device=images.device)
        else:
            fused, alpha = pooled, torch.zeros(images.shape[0], device=images.device)
        z = self.norm(fused)
        return {
            "z": z,
            "alpha": alpha,
            "logits": self.classifier(z),
            "embedding": nn.functional.normalize(self.projector(z), dim=1),
        }

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)["logits"]
