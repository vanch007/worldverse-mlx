"""Configuration dataclasses matching Yuppie1204/WorldVerse-AR/config.json."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

WAN21_VAE_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN21_VAE_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


@dataclass(frozen=True)
class DiTConfig:
    has_image_input: bool = True
    patch_size: tuple[int, int, int] = (1, 2, 2)
    in_dim: int = 36
    dim: int = 5120
    ffn_dim: int = 13824
    freq_dim: int = 256
    text_dim: int = 4096
    out_dim: int = 16
    num_heads: int = 40
    num_layers: int = 40
    eps: float = 1e-6


@dataclass(frozen=True)
class CameraConditionConfig:
    ray_pack_stride: int = 16
    latent_stride: int = 8

    @property
    def token_dim(self) -> int:
        return 6 * self.ray_pack_stride * self.ray_pack_stride


@dataclass(frozen=True)
class RankRoPEConfig:
    backbone_quotas: tuple[int, ...] = (4, 2, 4, 4, 4, 4)
    control_branch_quotas: tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    position_scale: float = 1.0
    direction_scale: float = 1.0
    eps_xyz: float = 1e-5
    eps_dir: float = 1e-5


@dataclass(frozen=True)
class ControlBranchConfig:
    enabled: bool = True
    inject_into_dit_blocks: tuple[int, ...] = tuple(range(20))
    use_plucker_rays: bool = True
    use_depth_latents: bool = True
    use_backbone_input: bool = True
    dim: int = 1024
    num_heads: int = 16
    ffn_dim: int = 4096
    scalar_proj_dim: int = 256
    scalar_spatial_stride: int = 8
    eps: float = 1e-6


@dataclass(frozen=True)
class ARConfig:
    chunk_size: int = 8
    sink_chunks: int = 1
    tail_chunks: int = 1

    def history_chunks(self, target_index: int) -> tuple[int, ...]:
        sinks = range(min(target_index, self.sink_chunks))
        tails = range(max(self.sink_chunks, target_index - self.tail_chunks), target_index)
        return tuple(sorted(set(sinks) | set(tails)))


@dataclass(frozen=True)
class PDDConfig:
    num_intervals: int = 128
    L_min: int = 16
    L_max: int = 32
    shift: float = 5.0
    eval_nfe: int = 4

    def block_length(self, nfe: int) -> int:
        if nfe <= 0 or self.num_intervals % nfe != 0:
            raise ValueError(f"PDD NFE={nfe} must divide num_intervals={self.num_intervals}")
        length = self.num_intervals // nfe
        if not (self.L_min <= length <= self.L_max and length % self.L_min == 0):
            raise ValueError(f"PDD NFE={nfe} outside trained block lengths [{self.L_min}, {self.L_max}]")
        return length


@dataclass(frozen=True)
class UMT5Config:
    vocab_size: int = 256384
    dim: int = 4096
    ffn_dim: int = 10240
    heads: int = 64
    layers: int = 24
    buckets: int = 32
    max_distance: int = 128
    max_tokens: int = 512
    eps: float = 1e-6


@dataclass(frozen=True)
class Wan21VAEConfig:
    widths: tuple[int, ...] = (96, 192, 384, 384)
    latent_channels: int = 16
    spatial_stride: int = 8


@dataclass(frozen=True)
class WorldVerseARConfig:
    text_len: int = 512
    dit: DiTConfig = field(default_factory=DiTConfig)
    camera: CameraConditionConfig = field(default_factory=CameraConditionConfig)
    rank_rope: RankRoPEConfig = field(default_factory=RankRoPEConfig)
    control: ControlBranchConfig = field(default_factory=ControlBranchConfig)
    ar: ARConfig = field(default_factory=ARConfig)
    pdd: PDDConfig = field(default_factory=PDDConfig)
    umt5: UMT5Config = field(default_factory=UMT5Config)
    vae: Wan21VAEConfig = field(default_factory=Wan21VAEConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "WorldVerseARConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        dit_raw = raw["dit"]
        cam_raw = raw.get("camera_conditioning", {})
        rope_raw = raw.get("rank_rope", {})
        ctrl_raw = raw.get("control_branch", {})
        ar_raw = raw.get("ar", {})
        pdd_raw = raw.get("pdd_output_head", {})
        return cls(
            text_len=int(raw.get("text_len", 512)),
            dit=DiTConfig(
                has_image_input=bool(dit_raw.get("has_image_input", True)),
                patch_size=tuple(int(x) for x in dit_raw.get("patch_size", (1, 2, 2))),
                in_dim=int(dit_raw.get("in_dim", 36)),
                dim=int(dit_raw.get("dim", 5120)),
                ffn_dim=int(dit_raw.get("ffn_dim", 13824)),
                freq_dim=int(dit_raw.get("freq_dim", 256)),
                text_dim=int(dit_raw.get("text_dim", 4096)),
                out_dim=int(dit_raw.get("out_dim", 16)),
                num_heads=int(dit_raw.get("num_heads", 40)),
                num_layers=int(dit_raw.get("num_layers", 40)),
                eps=float(dit_raw.get("eps", 1e-6)),
            ),
            camera=CameraConditionConfig(
                ray_pack_stride=int(cam_raw.get("ray_pack_stride", 16)),
                latent_stride=int(cam_raw.get("latent_stride", 8)),
            ),
            rank_rope=RankRoPEConfig(
                backbone_quotas=tuple(int(x) for x in rope_raw.get("backbone_quotas", (4, 2, 4, 4, 4, 4))),
                control_branch_quotas=tuple(int(x) for x in rope_raw.get("control_branch_quotas", (2, 2, 2, 2, 2, 2))),
                position_scale=float(rope_raw.get("position_scale", 1.0)),
                direction_scale=float(rope_raw.get("direction_scale", 1.0)),
                eps_xyz=float(rope_raw.get("eps_xyz", 1e-5)),
                eps_dir=float(rope_raw.get("eps_dir", 1e-5)),
            ),
            control=ControlBranchConfig(
                enabled=bool(ctrl_raw.get("enabled", True)),
                inject_into_dit_blocks=tuple(int(x) for x in ctrl_raw.get("inject_into_dit_blocks", range(20))),
                use_plucker_rays=bool(ctrl_raw.get("use_plucker_rays", True)),
                use_depth_latents=bool(ctrl_raw.get("use_depth_latents", True)),
                use_backbone_input=bool(ctrl_raw.get("use_backbone_input", True)),
                dim=int(ctrl_raw.get("dim", 1024)),
                num_heads=int(ctrl_raw.get("num_heads", 16)),
                ffn_dim=int(ctrl_raw.get("ffn_dim", 4096)),
                scalar_proj_dim=int(ctrl_raw.get("scalar_proj_dim", 256)),
            ),
            ar=ARConfig(
                chunk_size=int(ar_raw.get("chunk_size", 8)),
                sink_chunks=int(ar_raw.get("sink_chunks", 1)),
                tail_chunks=int(ar_raw.get("tail_chunks", 1)),
            ),
            pdd=PDDConfig(
                num_intervals=int(pdd_raw.get("num_intervals", 128)),
            ),
        )
