import torch
import torch.nn as nn
import torch.nn.functional as F

from .inception1d import InceptionBackbone
from .heads import ClassifierHead, ClassAttentionHead, SqueezeExcite1d, init_weights_kaiming


# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════

class GRN(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=1, keepdim=True)  # (B, 1, C)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)  # (B, 1, C)
        return x + self.gamma * (x * nx) + self.beta


# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════

class GlobalContextBlock(nn.Module):
    def __init__(
        self,
        channels: int = 128,
        kernel_size: int = 51,
        dilation: int = 1,
        expand_ratio: int = 2,
        drop_path: float = 0.0,
        use_se: bool = False,
        se_reduction: int = 16,
    ):
        super().__init__()

        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=dilation * (kernel_size // 2),
            dilation=dilation,
            groups=channels,
            bias=True,
        )

        self.norm = nn.LayerNorm(channels)

        hidden = channels * expand_ratio
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            GRN(hidden),
            nn.Linear(hidden, channels),
        )

        self.se = SqueezeExcite1d(channels, reduction=se_reduction) if use_se else nn.Identity()

        self.drop_path_rate = drop_path

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path_rate == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) > self.drop_path_rate
        return x * keep / (1.0 - self.drop_path_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        x = self.dwconv(x)  # (B, C, L)

        x = x.transpose(1, 2)  # (B, L, C)
        x = self.norm(x)
        x = self.ffn(x)
        x = x.transpose(1, 2)  # (B, C, L)

        x = self.se(x)

        x = self._drop_path(x)
        return residual + x



# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════

class ECGNeXtBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int = 12,
        stem_depth: int = 3,
        nb_filters: int = 32,
        kernel_size: int = 40,
        bottleneck_size: int = 32,
        use_se: bool = True,
        se_reduction: int = 16,
        gc_kernel_size=51,
        gc_expand_ratio: int = 2,
        n_gc_blocks: int = 3,
        gc_use_se: bool = False,
        gc_se_reduction: int = 16,
        gc_dilation=1,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.stem = InceptionBackbone(
            input_channels=input_channels,
            depth=stem_depth,
            nb_filters=nb_filters,
            kernel_size=kernel_size,
            bottleneck_size=bottleneck_size,
            use_residual=True,
            use_se=use_se,
            se_reduction=se_reduction,
        )
        d_model = self.stem.out_channels  # 4 * nb_filters

        if isinstance(gc_kernel_size, int):
            ks_list = [gc_kernel_size] * n_gc_blocks
        else:
            ks_list = list(gc_kernel_size)
            if len(ks_list) < n_gc_blocks:
                ks_list = ks_list + [ks_list[-1]] * (n_gc_blocks - len(ks_list))

        if isinstance(gc_dilation, int):
            dl_list = [gc_dilation] * n_gc_blocks
        else:
            dl_list = list(gc_dilation)
            if len(dl_list) < n_gc_blocks:
                dl_list = dl_list + [dl_list[-1]] * (n_gc_blocks - len(dl_list))

        dp_rates = [drop_path * i / max(n_gc_blocks - 1, 1) for i in range(n_gc_blocks)]
        self.gc_blocks = nn.ModuleList(
            [
                GlobalContextBlock(
                    channels=d_model,
                    kernel_size=ks_list[i],
                    dilation=dl_list[i],
                    expand_ratio=gc_expand_ratio,
                    drop_path=dp_rates[i],
                    use_se=gc_use_se,
                    se_reduction=gc_se_reduction,
                )
                for i in range(n_gc_blocks)
            ]
        )

        self._out_channels = d_model

    @property
    def out_channels(self) -> int:
        return self._out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)  # (B, C, L)

        for block in self.gc_blocks:
            x = block(x)

        return x


# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════

class ECGNeXt(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        input_channels: int = 12,
        stem_depth: int = 3,
        nb_filters: int = 32,
        kernel_size: int = 40,
        bottleneck_size: int = 32,
        use_se: bool = True,
        se_reduction: int = 16,
        gc_kernel_size: int = 51,
        gc_expand_ratio: int = 2,
        n_gc_blocks: int = 3,
        gc_use_se: bool = False,
        gc_se_reduction: int = 16,
        gc_dilation=1,
        drop_path: float = 0.0,
        head_type: str = "standard",
        head_dropout: float = 0.5,
        concat_pooling: bool = True,
    ):
        super().__init__()

        self.backbone = ECGNeXtBackbone(
            input_channels=input_channels,
            stem_depth=stem_depth,
            nb_filters=nb_filters,
            kernel_size=kernel_size,
            bottleneck_size=bottleneck_size,
            use_se=use_se,
            se_reduction=se_reduction,
            gc_kernel_size=gc_kernel_size,
            gc_expand_ratio=gc_expand_ratio,
            n_gc_blocks=n_gc_blocks,
            gc_use_se=gc_use_se,
            gc_se_reduction=gc_se_reduction,
            gc_dilation=gc_dilation,
            drop_path=drop_path,
        )

        if head_type == "class_attention":
            self.head = ClassAttentionHead(
                in_channels=self.backbone.out_channels,
                num_classes=num_classes,
                dropout=head_dropout,
            )
        else:
            self.head = ClassifierHead(
                in_channels=self.backbone.out_channels,
                num_classes=num_classes,
                concat_pooling=concat_pooling,
                lin_ftrs=[128],
                ps=head_dropout,
            )

        self.apply(init_weights_kaiming)

    @property
    def embedding_dim(self) -> int:
        return self.backbone.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, C, L)
        logits = self.head(features)
        return logits
