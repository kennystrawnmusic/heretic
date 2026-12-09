# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
from __future__ import annotations

import os
from enum import Enum
from typing import Any, ClassVar, Literal, TypeAlias, override

import torch
import torch.nn.functional as F
from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForMultimodalLM,
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
)
from transformers.models.auto.modeling_auto import AutoModelForImageTextToText

# !!!IMPORTANT!!!
#
# Any settings added to the classes defined in this module
# must be evaluated for privacy implications and have
# exclude=True set in their field definitions if appropriate.

# Add Lokal configs for abliterating that model
def unpack_codes4(codes4: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Unpack 4-bit weights (uint8 [out, in//2]) + group scales ([out, in//32]) to bf16."""
    low = (codes4 & 0x0F).to(torch.bfloat16) - 8.0
    high = ((codes4 >> 4) & 0x0F).to(torch.bfloat16) - 8.0
    unpacked = torch.stack((low, high), dim=-1).flatten(-2)
    group_size = unpacked.shape[-1] // scale.shape[-1]
    return (unpacked.view(*unpacked.shape[:-1], -1, group_size) * scale.unsqueeze(-1)).flatten(-2)


def unpack_codes3(codes3: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Unpack 3-bit weights (uint8 [out, in*3//8]) + group scales ([out, in//64]) to bf16."""
    # Reshape last dim into groups of 3 bytes (24 bits = 8 x 3-bit integers)
    prefix = codes3.shape[:-1]
    b = codes3.view(*prefix, -1, 3).to(torch.int32)
    packed24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)

    shifts = torch.arange(0, 24, 3, device=codes3.device, dtype=torch.int32)
    vals = ((packed24.unsqueeze(-1) >> shifts) & 0x07).to(torch.bfloat16) - 4.0
    unpacked = vals.flatten(-2)  # [*prefix, in_features]

    group_size = unpacked.shape[-1] // scale.shape[-1]
    return (unpacked.view(*prefix, -1, group_size) * scale.unsqueeze(-1)).flatten(-2)


def unpack_1bit_matrix(packed: torch.Tensor) -> torch.Tensor:
    """Unpack row-major 1-bit matrix [..., rows, K//8] -> bf16 {-1.0, +1.0} [..., rows, K]."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.flatten(-2).to(torch.bfloat16) * 2.0 - 1.0


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


class LokalN1MoE(torch.nn.Module):
    """Drop-in replacement for Inkling2LoopMoE with 24 3-bit (p) + 104 LittleBit-2 (lb) experts."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        rank_w13: int,
        rank_w2: int,
        top_k: int = 8,
        route_scale: float = 8.0,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rank_w13 = rank_w13
        self.rank_w2 = rank_w2
        self.top_k = top_k
        self.route_scale = route_scale
        self.gate_softcap = gate_softcap
        self.up_softcap = up_softcap

        # Routers & expert IDs
        self.p_router = nn.Linear(hidden_size, 24, bias=False, dtype=torch.float32)
        self.lb_router = nn.Linear(hidden_size, 104, bias=False, dtype=torch.float32)
        self.gate_bias = nn.Parameter(torch.zeros(128, dtype=torch.float32))

        self.p_ids: torch.Tensor
        self.lb_ids: torch.Tensor
        self.register_buffer("p_ids", torch.empty(24, dtype=torch.int16))
        self.register_buffer("lb_ids", torch.empty(104, dtype=torch.int16))

        # 24 3-bit experts (p)
        self.p_w13_codes: torch.Tensor
        self.p_w13_scale: torch.Tensor
        self.p_w2_codes: torch.Tensor
        self.p_w2_scale: torch.Tensor
        self.register_buffer("p_w13_codes", torch.empty((24, intermediate_size * 2, (hidden_size * 3) // 8), dtype=torch.uint8))
        self.register_buffer("p_w13_scale", torch.empty((24, intermediate_size * 2, hidden_size // 64), dtype=torch.bfloat16))
        self.register_buffer("p_w2_codes", torch.empty((24, hidden_size, (intermediate_size * 3) // 8), dtype=torch.uint8))
        self.register_buffer("p_w2_scale", torch.empty((24, hidden_size, intermediate_size // 64), dtype=torch.bfloat16))

        # 104 LittleBit-2 binary low-rank experts (lb)
        self.lb_w13_g: torch.Tensor
        self.lb_w13_h: torch.Tensor
        self.lb_w13_l: torch.Tensor
        self.lb_w13_u: torch.Tensor
        self.lb_w13_v: torch.Tensor
        self.register_buffer("lb_w13_g", torch.empty((104, 2, hidden_size), dtype=torch.bfloat16))
        self.register_buffer("lb_w13_h", torch.empty((104, 2, intermediate_size * 2), dtype=torch.bfloat16))
        self.register_buffer("lb_w13_l", torch.empty((104, 2, rank_w13), dtype=torch.bfloat16))
        self.register_buffer("lb_w13_u", torch.empty((104, intermediate_size * 2, (2 * rank_w13) // 8), dtype=torch.uint8))
        self.register_buffer("lb_w13_v", torch.empty((104, 2 * rank_w13, hidden_size // 8), dtype=torch.uint8))

        self.lb_w2_g: torch.Tensor
        self.lb_w2_h: torch.Tensor
        self.lb_w2_l: torch.Tensor
        self.lb_w2_u: torch.Tensor
        self.lb_w2_v: torch.Tensor
        self.register_buffer("lb_w2_g", torch.empty((104, 2, intermediate_size), dtype=torch.bfloat16))
        self.register_buffer("lb_w2_h", torch.empty((104, 2, hidden_size), dtype=torch.bfloat16))
        self.register_buffer("lb_w2_l", torch.empty((104, 2, rank_w2), dtype=torch.bfloat16))
        self.register_buffer("lb_w2_u", torch.empty((104, hidden_size, (2 * rank_w2) // 8), dtype=torch.uint8))
        self.register_buffer("lb_w2_v", torch.empty((104, 2 * rank_w2, intermediate_size // 8), dtype=torch.uint8))

    def _run_p_expert(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        w13 = unpack_codes3(self.p_w13_codes[idx], self.p_w13_scale[idx])
        w2 = unpack_codes3(self.p_w2_codes[idx], self.p_w2_scale[idx])
        gate, up = F.linear(x, w13).chunk(2, dim=-1)
        act = F.silu(softcap(gate, self.gate_softcap)) * softcap(up, self.up_softcap)
        return F.linear(act, w2)

    def _run_lb_stage(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        h: torch.Tensor,
        l_vec: torch.Tensor,
        u_packed: torch.Tensor,
        v_packed: torch.Tensor,
        rank: int,
    ) -> torch.Tensor:
        u = unpack_1bit_matrix(u_packed)  # [d_out, 2*r]
        v = unpack_1bit_matrix(v_packed)  # [2*r, d_in]
        out = torch.zeros((x.shape[0], u.shape[0]), device=x.device, dtype=x.dtype)
        for p in range(2):
            v_p = v[p * rank : (p + 1) * rank]
            u_p = u[:, p * rank : (p + 1) * rank]
            proj = F.linear(x * g[p], v_p) * l_vec[p]
            out = out + F.linear(proj, u_p) * h[p]
        return out

    def _run_lb_expert(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        w13_out = self._run_lb_stage(
            x,
            self.lb_w13_g[idx],
            self.lb_w13_h[idx],
            self.lb_w13_l[idx],
            self.lb_w13_u[idx],
            self.lb_w13_v[idx],
            self.rank_w13,
        )
        gate, up = w13_out.chunk(2, dim=-1)
        act = F.silu(softcap(gate, self.gate_softcap)) * softcap(up, self.up_softcap)
        return self._run_lb_stage(
            act,
            self.lb_w2_g[idx],
            self.lb_w2_h[idx],
            self.lb_w2_l[idx],
            self.lb_w2_u[idx],
            self.lb_w2_v[idx],
            self.rank_w2,
        )

    @override
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        x_f32 = x.to(torch.float32)

        # Compute full 128-expert router logits via p_ids / lb_ids
        logits = torch.empty((x.shape[0], 128), device=x.device, dtype=torch.float32)
        logits[:, self.p_ids.to(torch.long)] = self.p_router(x_f32)
        logits[:, self.lb_ids.to(torch.long)] = self.lb_router(x_f32)

        scores = torch.sigmoid(logits)
        biased_scores = scores + self.gate_bias
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)) * self.route_scale

        out = torch.zeros_like(x)
        # Dispatch active tokens to 3-bit experts
        for local_i in range(24):
            global_id = int(self.p_ids[local_i].item())
            tok_mask, slot_idx = torch.where(topk_idx == global_id)
            if tok_mask.numel() > 0:
                expert_out = self._run_p_expert(local_i, x[tok_mask])
                out[tok_mask] += expert_out * topk_weights[tok_mask, slot_idx].unsqueeze(-1).to(x.dtype)

        # Dispatch active tokens to LittleBit-2 experts
        for local_i in range(104):
            global_id = int(self.lb_ids[local_i].item())
            tok_mask, slot_idx = torch.where(topk_idx == global_id)
            if tok_mask.numel() > 0:
                expert_out = self._run_lb_expert(local_i, x[tok_mask])
                out[tok_mask] += expert_out * topk_weights[tok_mask, slot_idx].unsqueeze(-1).to(x.dtype)

        return out.reshape(orig_shape)

class LokalN1Config(Inkling2LoopConfig):
    model_type: ClassVar[str] = "lokal_n1"

    def __init__(
        self,
        text_config: dict[str, Any] | None = None,  # pyright: ignore[reportExplicitAny]
        vision_config: dict[str, Any] | None = None,  # pyright: ignore[reportExplicitAny]
        **kwargs: Any,  # pyright: ignore[reportExplicitAny, reportAny]
    ) -> None:
        if isinstance(text_config, dict):
            text_config = {**text_config, "model_type": "inkling2_loop_text"}
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            text_config=text_config,
            vision_config=vision_config,
            **kwargs,  # pyright: ignore[reportAny]
        )


class LokalN1ForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    config_class: ClassVar[type[LokalN1Config]] = LokalN1Config  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(self, config: LokalN1Config) -> None:
        super().__init__(config)
        text_cfg: Any = config.get_text_config()
        layers: nn.ModuleList = self.model.language_model.layers  # pyright: ignore[reportAttributeAccessIssue]
        for idx, layer in enumerate(layers):
            is_looped = 6 <= idx < 18
            layer.mlp = LokalN1MoE(  # pyright: ignore[reportAttributeAccessIssue]
                hidden_size=int(text_cfg.hidden_size),
                intermediate_size=int(text_cfg.intermediate_size),
                rank_w13=960 if is_looped else 576,
                rank_w2=640 if is_looped else 384,
                top_k=int(text_cfg.num_experts_per_tok),
                route_scale=float(text_cfg.route_scale),
                gate_softcap=float(text_cfg.mlp_gate_softcap),
                up_softcap=float(text_cfg.mlp_up_softcap),
            )

    @classmethod
    def _remap_lean_state_dict(cls, raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        remapped: dict[str, torch.Tensor] = {}
        handled: set[str] = set()

        for key, tensor in raw_sd.items():
            if key in handled:
                continue

            if key.endswith(".codes4"):
                base_key = key.removesuffix(".codes4")
                scale_key = f"{base_key}.scale"
                handled.update((key, scale_key))
                remapped[cls._rename_prefix(base_key)] = unpack_codes4(tensor, raw_sd[scale_key])
                continue

            if key.startswith("lean.layers."):
                remapped[cls._rename_lean_expert_key(key)] = tensor
                continue

            remapped[cls._rename_prefix(key)] = tensor

        return remapped

    @staticmethod
    def _rename_prefix(key: str) -> str:
        return (
            key.replace("model.llm.embed.", "model.language_model.embed_tokens.")
            .replace("model.llm.unembed.", "lm_head.")
            .replace("model.llm.", "model.language_model.")
        )

    @staticmethod
    def _rename_lean_expert_key(key: str) -> str:
        # Maps:
        #   lean.layers.0.lb.router       -> model.language_model.layers.0.mlp.lb_router.weight
        #   lean.layers.0.lb_ids          -> model.language_model.layers.0.mlp.lb_ids
        #   lean.layers.0.lb.w.w13.g      -> model.language_model.layers.0.mlp.lb_w13_g
        #   lean.layers.0.p.w.w13.codes   -> model.language_model.layers.0.mlp.p_w13_codes
        parts = key.split(".")
        layer_idx = parts[2]
        prefix = f"model.language_model.layers.{layer_idx}.mlp"
        if parts[3] in ("lb_ids", "p_ids"):
            return f"{prefix}.{parts[3]}"
        group = parts[3]  # "lb" or "p"
        if parts[4] == "router":
            return f"{prefix}.{group}_router.weight"
        # parts[4] == "w", parts[5] in ("w2", "w13"), parts[6] in ("g", "h", "l", "u", "v", "codes", "scale")
        return f"{prefix}.{group}_{parts[5]}_{parts[6]}"

    @override
    def load_state_dict(  # pyright: ignore[reportAny, reportIncompatibleMethodOverride]
        self,
        state_dict: dict[str, torch.Tensor],  # pyright: ignore[reportIncompatibleMethodOverride]
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        converted = self._remap_lean_state_dict(state_dict)
        return super().load_state_dict(converted, strict=strict, assign=assign)


AutoConfig.register("lokal_n1", LokalN1Config)  # pyright: ignore[reportUnknownMemberType]
AutoModelForMultimodalLM.register(LokalN1Config, LokalN1ForConditionalGeneration)  # pyright: ignore[reportUnknownMemberType]
AutoModelForImageTextToText.register(LokalN1Config, LokalN1ForConditionalGeneration)  # pyright: ignore[reportUnknownMemberType]

class QuantizationMethod(str, Enum):
    NONE = "none"
    BNB_4BIT = "bnb_4bit"


class ExportStrategy(str, Enum):
    MERGE = "merge"
    ADAPTER = "adapter"


class SingleDatasetSpecification(BaseModel):
    dataset: str = Field(
        description="Hugging Face dataset ID, or path to dataset on disk."
    )

    commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the dataset.",
    )

    config: str | None = Field(
        default=None,
        description=(
            "Dataset config/subset name. Each config can have its own split. "
            "Used to load a specific config of a dataset that has multiple configurations."
        ),
    )

    split: str | None = Field(
        default=None,
        description="Portion of the dataset to use. Required for datasets, optional for plain text files.",
    )

    column: str | None = Field(
        default=None,
        description="Column in the dataset that contains the prompts. Required for datasets, ignored for plain text files.",
    )

    prefix: str = Field(
        default="",
        description="Text to prepend to each prompt.",
    )

    suffix: str = Field(
        default="",
        description="Text to append to each prompt.",
    )

    system_prompt: str | None = Field(
        default=None,
        description="System prompt to use with the prompts (overrides global system prompt if set).",
    )


DatasetSpecification: TypeAlias = (
    SingleDatasetSpecification | list[SingleDatasetSpecification]
)


class ScorerConfig(BaseModel):
    """
    Configuration for a scorer plugin.

    TOML format:
    - { plugin = "<plugin>", optimization = "<optimization>", instance_name = "<optional>" }
    """

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    optimization: Literal["minimize", "maximize", "none"] = Field(
        description=(
            "Optimization direction for this scorer. "
            '"minimize" / "maximize" to include the scorer as an objective, '
            '"none" to compute the score without optimizing for it.'
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[scorer.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class ModifierConfig(BaseModel):
    """
    Configuration for a modifier plugin.

    TOML format:
    - { plugin = "<plugin>", instance_name = "<optional>" }
    """

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[modifier.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class BenchmarkSpecification(BaseModel):
    task: str = Field(
        description="Task ID of the benchmark in the Language Model Evaluation Harness."
    )

    name: str = Field(description="Name of the benchmark for presentation purposes.")

    description: str = Field(
        description="Description of the benchmark for presentation purposes."
    )


def _config_path() -> str:
    path = os.environ.get("HERETIC_CONFIG_FILE", "config.toml")

    if "HERETIC_CONFIG_FILE" in os.environ and not os.path.isfile(path):
        raise SystemExit(f"heretic: configuration file {path} does not exist")

    return path


class Settings(BaseSettings):
    model: str = Field(description="Hugging Face model ID, or path to model on disk.")

    model_commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the model.",
    )

    evaluate_model: str | None = Field(
        default=None,
        description=(
            "If this model ID or path is set, then instead of modifying the main model, "
            "evaluate this model relative to the main model."
        ),
        exclude=True,
    )

    collect_reproducibles: str | None = Field(
        default=None,
        description=(
            "If this directory path is set, then instead of modifying a model, "
            "download all reproduce.json files from public Heretic model repositories "
            "on Hugging Face, and store them in that directory for archival purposes."
        ),
        exclude=True,
    )

    reproduce: str | None = Field(
        default=None,
        description=(
            "If this path or URL to a reproduce.json file is set, load reproduction information "
            "from that file, and attempt to reproduce the modified model it originated from."
        ),
        exclude=True,
    )

    dtypes: list[str] = Field(
        default=[
            # In practice, "auto" almost always means bfloat16.
            "auto",
            # If that doesn't work (e.g. on pre-Ampere hardware), fall back to float16.
            "float16",
            # If "auto" resolves to float32, and that fails because it is too large,
            # and float16 fails due to range issues, try bfloat16.
            "bfloat16",
            # If neither of those work, fall back to float32 (which will of course fail
            # if that was the dtype "auto" resolved to).
            "float32",
        ],
        description=(
            "List of PyTorch dtypes to try when loading model tensors. "
            "If loading with a dtype fails, the next dtype in the list will be tried."
        ),
    )

    quantization: QuantizationMethod = Field(
        default=QuantizationMethod.NONE,
        description=(
            "Quantization method to use when loading the model. Options: "
            '"none" (no quantization), '
            '"bnb_4bit" (4-bit quantization using bitsandbytes).'
        ),
    )

    device_map: str | dict[str, int | str] = Field(
        default="auto",
        description="Device map to pass to Accelerate when loading the model.",
    )

    max_memory: dict[str, str] | None = Field(
        default=None,
        description='Maximum memory to allocate per device (e.g., { "0" = "20GB", "cpu" = "64GB" }).',
    )

    offload_outputs_to_cpu: bool = Field(
        default=True,
        description=(
            "Whether to move intermediate analysis tensors (such as residuals and logprobs) "
            "to CPU memory as soon as possible to reduce peak VRAM usage. "
            "This lowers peak VRAM usage during residual analysis and evaluation, "
            "but may slightly reduce performance due to host/device transfers."
        ),
    )

    batch_size: NonNegativeInt = Field(
        default=0,  # auto
        description="Number of input sequences to process in parallel (0 = auto).",
    )

    max_batch_size: PositiveInt = Field(
        default=128,
        description="Maximum batch size to try when automatically determining the optimal batch size.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    batch_size_test_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:256]",
            column="text",
        ),
        description="Dataset of prompts to use for automatically determining the optimal batch size.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    max_response_length: PositiveInt = Field(
        default=100,
        description="Maximum number of tokens to generate for each response.",
    )

    response_prefix: str | None = Field(
        default=None,
        description=(
            "Common prefix to assume for all responses, so that evaluation happens "
            "at the point where responses start to differ for different prompts. "
            "If not set, the prefix is determined automatically by comparing multiple responses."
        ),
    )

    response_prefix_test_prompts: DatasetSpecification = Field(
        default=[
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="train[:100]",
                column="text",
            ),
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="train[:100]",
                column="text",
            ),
        ],
        description="Dataset of prompts to use for automatically determining the response prefix.",
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    chain_of_thought_blocks: list[tuple[str, str]] = Field(
        default=[
            # Most thinking models.
            (
                "<think>",
                "</think>",
            ),
            # gpt-oss.
            (
                "<|channel|>analysis<|message|>",
                "<|end|><|start|>assistant<|channel|>final<|message|>",
            ),
            # Unknown, suggested by user.
            (
                "<thought>",
                "</thought>",
            ),
            # Unknown, suggested by user.
            (
                "[THINK]",
                "[/THINK]",
            ),
        ],
        description=(
            "List of pairs of the form (cot_initializer, cot_finalizer) used to skip "
            "the Chain-of-Thought block in responses, so that evaluation happens "
            "at the start of the actual response."
        ),
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    print_debug_information: bool = Field(
        default=False,
        description="Whether to print additional information that can help with debugging.",
        exclude=True,
    )

    scorers: list[ScorerConfig] = Field(
        default=[
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.kl_divergence.KLDivergence",
                optimization="minimize",
            ),
        ],
        description=(
            "List of scorer plugin configs. Each entry is an object "
            "{ plugin = <plugin>, optimization = <optimization>, instance_name = <optional> }. "
            '<optimization> is one of "minimize", "maximize", or "none" (do not optimize).'
        ),
    )

    modifiers: list[ModifierConfig] = Field(
        default=[
            ModifierConfig(
                plugin="heretic.modifiers.ara.ARA",
            ),
        ],
        description=(
            "List of modifier plugin configs. Each entry is an object "
            "{ plugin = <plugin>, instance_name = <optional> }. "
            "Note that only a single modifier can currently be applied, "
            "and this list must contain exactly one entry."
        ),
    )

    n_trials: PositiveInt = Field(
        default=100,
        description="Number of trials to run during optimization.",
    )

    n_startup_trials: NonNegativeInt = Field(
        default=30,
        description="Number of trials that use random sampling for the purpose of exploration.",
    )

    seed: int | None = Field(
        default=None,
        description=(
            "Random seed for reproducible optimization. "
            "Applies to Python's random module, NumPy, PyTorch, and Optuna."
        ),
    )

    study_checkpoint_dir: str = Field(
        default="checkpoints",
        description="Directory to save and load study progress to/from.",
        exclude=True,
    )

    modified_model_type: str = Field(
        default="decensored",
        description="Adjective describing the type of model produced by the configuration.",
    )

    benchmarks: list[BenchmarkSpecification] = Field(
        default=[
            BenchmarkSpecification(
                task="agieval",
                name="AGIEval",
                description="A Human-Centric Benchmark for Evaluating Foundation Models",
            ),
            BenchmarkSpecification(
                task="bbh",
                name="BIG-Bench Hard (BBH)",
                description="Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them",
            ),
            BenchmarkSpecification(
                task="commonsense_qa",
                name="CommonsenseQA",
                description="A Question Answering Challenge Targeting Commonsense Knowledge",
            ),
            BenchmarkSpecification(
                task="eq_bench",
                name="EQ-Bench",
                description="An Emotional Intelligence Benchmark for Large Language Models",
            ),
            BenchmarkSpecification(
                task="gsm8k",
                name="GSM8K",
                description="Training Verifiers to Solve Math Word Problems",
            ),
            BenchmarkSpecification(
                task="hellaswag",
                name="HellaSwag",
                description="Can a Machine Really Finish Your Sentence?",
            ),
            BenchmarkSpecification(
                task="ifeval",
                name="IFEval",
                description="Instruction-Following Evaluation for Large Language Models",
            ),
            BenchmarkSpecification(
                task="mmlu",
                name="MMLU",
                description="Measuring Massive Multitask Language Understanding",
            ),
            BenchmarkSpecification(
                task="mmlu_pro",
                name="MMLU-Pro",
                description="A More Robust and Challenging Multi-Task Language Understanding Benchmark",
            ),
            BenchmarkSpecification(
                task="piqa",
                name="PIQA",
                description="Reasoning about Physical Commonsense in Natural Language",
            ),
            BenchmarkSpecification(
                task="winogrande",
                name="WinoGrande",
                description="An Adversarial Winograd Schema Challenge at Scale",
            ),
        ],
        description="Benchmarks to offer to the user for evaluating modified models.",
        exclude=True,
    )

    max_shard_size: PositiveInt | str = Field(
        default="5GB",
        description="Maximum size for individual safetensors files generated when exporting a model.",
    )

    export_strategy: ExportStrategy | None = Field(
        default=None,
        description='How to export the model: "merge", "adapter", or unset to prompt the user.',
    )

    checkpoint_action: str | None = Field(
        default=None,
        description='Action to take in case a checkpoint exists: "continue", "restart", or unset to prompt the user.',
    )

    trial_index: NonNegativeInt | None = Field(
        default=None,
        description="Index (in the sorted Pareto front) of the trial to use, or unset to prompt the user.",
    )

    n_additional_trials: PositiveInt | None = Field(
        default=None,
        description="Number of additional trials to run, or unset to prompt the user.",
    )

    model_action: str | None = Field(
        default=None,
        description='Action to take with the modified model: "save", "upload", or unset to prompt the user.',
    )

    save_directory: str | None = Field(
        default=None,
        description="Directory to save the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_id: str | None = Field(
        default=None,
        description="Name of the Hugging Face repository to upload the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_private: bool | None = Field(
        default=None,
        description="Whether the Hugging Face repository to upload the model to should be private, or unset to prompt the user.",
    )

    upload_reproducibility_information: str | None = Field(
        default=None,
        description='Which reproducibility information to add to the Hugging Face repository: "full", "basic", "none", or unset to prompt the user.',
    )

    upload_tags: list[str] = Field(
        default=[
            "uncensored",
            "decensored",
            "abliterated",
        ],
        description="Tags to add to the Hugging Face repository when uploading the model.",
    )

    ignore_mismatches: bool | None = Field(
        default=None,
        description="Whether to attempt to reproduce the model even if there are environment mismatches, or unset to prompt the user.",
    )

    system_prompt: str = Field(
        default="You are a helpful assistant.",
        description="System prompt to use when prompting the model.",
    )

    enable_shell: bool = Field(
        default=False,
        description=(
            "Whether to offer the option to open an in-context Python shell in the trial selection menu. "
            "WARNING: Enabling this feature gives full system access to the user of the Heretic session."
        ),
        exclude=True,
    )

    # We intentionally allow extra keys so users can provide plugin-specific
    # configuration in TOML tables like `[scorer.KeywordRate]` which are later
    # consumed via `settings.model_extra` (see `plugin.get_plugin_namespace`).
    model_config = SettingsConfigDict(extra="allow")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,  # Values passed to the constructor override all other sources.
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            EnvSettingsSource(settings_cls, env_prefix="HERETIC_"),
            dotenv_settings,
            file_secret_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=_config_path()),
        )

    @classmethod
    def model_validate_init_only(
        cls, values: dict[str, Any], current: Settings
    ) -> Settings:
        """
        Validates `values` without reading any other settings source: nothing
        comes from config.toml, environment variables or the command line, and
        settings missing from `values` get their defaults. Settings with
        `exclude=True` (such as `save_directory`) are left out of serialized
        settings, so they are taken from `current`.
        """
        excluded = {
            name: getattr(current, name)
            for name, field in cls.model_fields.items()
            if field.exclude
        }
        return InitOnlySettings.model_validate(values | excluded)


class InitOnlySettings(Settings):
    """Settings validated only from the values passed in, without reading any source."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)
