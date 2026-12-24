# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MoE on one DeepGEMM MegaMoE launch (`--moe-backend
deep_gemm_mega_moe`): the routed ReLU² experts and their output RMSNorm, with
the BF16 shared expert fused in on SM100 and tensor-parallel beside it on SM90."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP4_SM90,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightFormat,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import is_weights_pre_processed, set_weight_attrs
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm.utils.deep_gemm import _import_deep_gemm
from vllm.utils.math_utils import cdiv

from ..configs import ErgoConfig
from .moe import non_expert_linear_quant_config
from .norm import ErgoNormScale


def _check_online_mxfp8(vllm_config: VllmConfig, prefix: str) -> None:
    """MegaMoE quantizes BF16 checkpoint experts to MXFP8 as they load;
    require the online config that asks for it on the FusedMoE path.

    Raises:
        NotImplementedError: If the experts at `prefix` are not set to online
            MXFP8.

    """
    quant_config = vllm_config.quant_config
    online_config = (
        quant_config
        if isinstance(quant_config, OnlineQuantizationConfig)
        else getattr(quant_config, "online_quantization_config", None)
    )
    if (
        online_config is None
        or (resolved := online_config.resolve_quant_method_cls(RoutedExperts, prefix))
        is None
        or resolved[3].weight != kMxfp8Static
    ):
        raise NotImplementedError(
            "Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online "
            """--quantization-config '{"moe": "mxfp8"}'."""
        )
    source, quant_key_str, target_pattern, _, _ = resolved
    # Counted in the online quantization summary like a FusedMoE layer.
    online_config.quantized_layers[prefix] = (
        source.value,
        quant_key_str,
        target_pattern,
    )


def _weight_format(vllm_config: VllmConfig, prefix: str) -> MegaMoEWeightFormat:
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, Mxfp4Config):
        return MEGA_MOE_MXFP4
    if not isinstance(quant_config, ModelOptMxFp8Config):
        _check_online_mxfp8(vllm_config, prefix)
    return MEGA_MOE_MXFP8


class _Sm90Fp4Method(QuantizeMethodBase):
    supports_pre_processed_weights = True

    def create_weights(self, layer: nn.Module, *args, **kwargs) -> None:
        raise NotImplementedError("MegaMoE experts allocate weights at construction")

    def apply(self, layer: nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("MegaMoE experts run through their forward")

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        assert isinstance(layer, ErgoMegaMoEExperts)
        layer._finalize_sm90_fp4_weights()


class ErgoMegaMoEExperts(DeepGemmMegaMoEExperts):
    """MegaMoE experts loaded from an Ergo checkpoint. On SM100 they fuse its
    BF16 shared expert, whose unsharded weights they own.

    Pre-quantized experts are stored `[E, out, in]` with `<name>_scale`
    scales. BF16 experts are stored `[E, in, out]` and quantized to MXFP8 as
    they load, once per local logical expert.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        shared_intermediate_size: int,
        prequantized: bool,
        **kwargs,
    ):
        self._shared_intermediate_size = shared_intermediate_size
        self._prequantized = prequantized
        super().__init__(vllm_config, **kwargs)
        if self.weight_format == MEGA_MOE_MXFP4_SM90:
            self.quant_method = _Sm90Fp4Method()
            self._sm90_loaded_slots: dict[str, set[int]] = {}
            # Dummy initialization and planned copies bypass the parameter loaders.
            self._sm90_delivered = (
                set(self._parameters)
                if vllm_config.load_config.load_format == "dummy"
                else None
            )
            # Dummy loads need four finite UE8M0 scales per int32.
            for scale in (self.w13_weight_scale, self.w2_weight_scale):
                set_weight_attrs(scale, {"dummy_weight_value": 0x78787878})

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """Ergo's shared expert, fused unconditionally.

        Raises:
            NotImplementedError: If the kernel cannot fuse it.

        """
        size, spec = self._shared_intermediate_size, MEGA_MOE_BF16.routed
        if size % self.intermediate_size:
            raise NotImplementedError(
                f"Ergo's shared expert width {size} is not a multiple of the "
                f"routed {self.intermediate_size}."
            )
        if not self._kernel_fuses_shared_experts(spec):
            raise NotImplementedError(
                "The installed DeepGEMM cannot fuse Ergo's BF16 shared expert; "
                "install the build pinned in cmake/external_projects/deepgemm.cmake."
            )
        return size // self.intermediate_size, spec

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load the stacked `up_proj` / `down_proj` experts and their scales,
        and `shared_experts.*` tensors."""
        for name, weight in weights:
            leaf = name.removesuffix("_scale")
            if (
                self.weight_format.sm90
                and leaf.partition(".")[0] in ("up_proj", "down_proj")
                and weight.shape[0] != self.num_logical_experts
            ):
                raise ValueError(
                    f"{self.prefix}: {name} has {weight.shape[0]} experts, "
                    f"expected {self.num_logical_experts}"
                )
            if leaf not in ("up_proj", "down_proj"):
                yield from super().load_weights([(name, weight)])
            elif self._prequantized:
                suffix = "weight_scale" if leaf != name else "weight"
                yield from super().load_weights([(f"{leaf}.{suffix}", weight)])
            else:
                yield from self._load_bf16_experts(leaf, weight)

    @staticmethod
    def _checkpoint_scale(scale: torch.Tensor) -> torch.Tensor:
        # Stage row-major checkpoint scales in the kernel's MN-major storage.
        return scale.t().view(scale.shape)

    def _sm90_fp4_shard(
        self, src: torch.Tensor, device: torch.device, is_scale: bool
    ) -> torch.Tensor:
        return src

    def _load_weight(
        self, dst: torch.Tensor, src: torch.Tensor, shard_id: str, is_scale: bool
    ) -> None:
        if is_scale and self.weight_format.sm90:
            raw = self._checkpoint_scale(dst).view(torch.uint8)
            raw.copy_(self._expand_scale(src, *raw.shape))
        else:
            super()._load_weight(dst, src, shard_id, is_scale)

        if self.weight_format.sm90 and not (dst.is_meta or src.is_meta):
            name = "w13_weight" if shard_id == "w1" else "w2_weight"
            if is_scale:
                name += "_scale"
            # Replicas have distinct offsets. A repeated write to one slot counts once.
            self._sm90_loaded_slots.setdefault(name, set()).add(dst.storage_offset())

    def post_expert_norm_scale_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        super().post_expert_norm_scale_loader(param, loaded_weight)
        if self.weight_format.sm90 and not (param.is_meta or loaded_weight.is_meta):
            self._sm90_loaded_slots["post_expert_norm_scale"] = set(
                range(self.num_local_experts)
            )

    def prepare_direct_reload(self, loaded: set[str], first: bool) -> None:
        if self.weight_format != MEGA_MOE_MXFP4_SM90:
            return
        if missing := self._sm90_loaded_slots.keys() - loaded:
            raise ValueError(f"{self.prefix}: unreported writes to {sorted(missing)}")
        self._sm90_loaded_slots.clear()
        if first and (missing := self._parameters.keys() - loaded):
            raise ValueError(f"{self.prefix}: missing {sorted(missing)}")
        self._sm90_delivered = loaded

    @torch.no_grad()
    def _finalize_sm90_fp4_weights(self) -> None:
        if self.w13_weight.is_meta or getattr(
            self, "_already_called_process_weights_after_loading", False
        ):
            return
        slots, self._sm90_loaded_slots = self._sm90_loaded_slots, {}
        loaded, self._sm90_delivered = self._sm90_delivered, None
        if is_weights_pre_processed():
            self._already_called_process_weights_after_loading = True
            return
        if loaded is None:
            loaded = set(self._parameters)
            missing = [
                n for n in loaded if len(slots.get(n, ())) != self.num_local_experts
            ]
            if missing:
                raise ValueError(f"{self.prefix}: missing {missing}")
        for name in ("w13_weight", "w2_weight"):
            if (name in loaded) != (f"{name}_scale" in loaded):
                raise ValueError(f"{self.prefix}: reload {name} and its scale together")

        dg = _import_deep_gemm()
        if dg is None:
            raise RuntimeError("Ergo MegaMoE requires DeepGEMM")
        # Clamping can change both FP4 codes and scales. Pack one expert at a time.
        for name, shard in (("w13_weight", "w1"), ("w2_weight", "w2")):
            if name not in loaded:
                continue
            weight = getattr(self, name)
            scales = getattr(self, f"{name}_scale")
            for codes, scale in zip(weight, scales):
                w, sf = dg.clamp_fp4_exponent_span_for_sm90_mega_moe(
                    codes, self._checkpoint_scale(scale)
                )
                sf = dg.transform_fp4_sf_for_sm90_mega_moe(sf, w)
                super()._load_weight(scale, sf, shard, is_scale=True)
                codes.copy_(dg.relayout_fp4_weights_for_sm90_mega_moe(w))
        self._already_called_process_weights_after_loading = True

    def _load_bf16_experts(self, leaf: str, experts: torch.Tensor) -> Iterable[str]:
        shard_id, prefix = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
        names = (f"{prefix}_weight", f"{prefix}_weight_scale")
        params = [getattr(self, n) for n in names]
        local_logicals = {
            p % self.num_logical_experts
            for p in range(self.experts_start_idx, self.experts_end_idx)
        }
        for logical in sorted(local_logicals):
            weight = experts[logical].t().to(params[0].device, torch.bfloat16)
            for name, param, tensor in zip(
                names, params, mxfp8_e4m3_quantize(weight.contiguous())
            ):
                self.weight_loader(
                    param, tensor, name, shard_id=shard_id, expert_id=logical
                )
        yield from names


class ErgoMegaMoE(nn.Module):
    """`ErgoMoE` with the routed experts as one MegaMoE launch, which applies
    their norms. On SM100 it also norms and sums the shared expert in, replicated
    on every rank (about 12.7 GB more per GPU than TP4 on the released model); on
    SM90 the shared expert stays tensor-parallel. Under TP the layer routes this
    rank's token shard of the batch."""

    # Checkpoint tensors (after the model's mapper) the experts own.
    _SHARED_TENSORS = {
        "shared_up_proj.weight": "shared_experts.w1.weight",
        "shared_down_proj.weight": "shared_experts.w2.weight",
    }
    _NORM_SCALES = {
        "experts.routed_experts.expert_output_norm_scale": "post_expert_norm_scale",
        "shared_expert_output_norm.scale": "shared_post_expert_norm_scale",
    }

    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str):
        super().__init__()
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Ergo MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        if parallel_config.enable_elastic_ep:
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.tp_size = parallel_config.tensor_parallel_size
        self.use_sequence_parallel = self.tp_size > 1
        num_experts = config.num_experts
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts
            if parallel_config.enable_eplb
            else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        ep_group = get_ep_group()
        if self.n_physical_experts % ep_group.world_size:
            raise ValueError(
                f"{self.n_physical_experts} experts do not divide evenly over "
                f"{ep_group.world_size} EP ranks."
            )
        self.n_local_physical_experts = self.n_physical_experts // ep_group.world_size
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0

        self.gate = GateLinear(
            config.hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        experts_prefix = f"{prefix}.experts"
        weight_format = _weight_format(vllm_config, experts_prefix)
        self.experts = ErgoMegaMoEExperts(
            vllm_config,
            shared_intermediate_size=config.shared_intermediate_size,
            prequantized=weight_format == MEGA_MOE_MXFP4
            or isinstance(vllm_config.quant_config, ModelOptMxFp8Config),
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=ep_group.rank_in_group * self.n_local_physical_experts,
            num_logical_experts=num_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=weight_format,
            # Each TP rank routes only its shard of the batch.
            max_num_tokens=cdiv(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.tp_size,
            ),
            post_expert_norm_eps=config.rms_norm_eps,
            prefix=experts_prefix,
        )
        if not self.experts.has_fused_shared_experts:
            quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
            self.shared_up_proj = ColumnParallelLinear(
                config.hidden_size,
                config.shared_intermediate_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_up_proj",
            )
            self.shared_down_proj = RowParallelLinear(
                config.shared_intermediate_size,
                config.hidden_size,
                bias=False,
                reduce_results=False,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_down_proj",
            )
            self.shared_act_fn = ReLUSquaredActivation()
            self.shared_expert_output_norm = ErgoNormScale(config.hidden_size)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name in self._SHARED_TENSORS and name not in params:
                name, weight = self._SHARED_TENSORS[name], weight.to(torch.bfloat16)
            if name in self._NORM_SCALES and name not in params:
                name = f"experts.{self._NORM_SCALES[name]}"
            elif name.startswith(("up_proj", "down_proj", "shared_experts.")):
                loaded.update(
                    f"experts.{n}" for n in self.experts.load_weights([(name, weight)])
                )
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The unfused shared expert's output for the rows of `x`, before its norm."""
        if self.use_sequence_parallel:
            x = sp_all_gather(x)
        up, _ = self.shared_up_proj(x)
        output, _ = self.shared_down_proj(self.shared_act_fn(up))
        if self.use_sequence_parallel:
            return sp_reduce_scatter(output)
        return tensor_model_parallel_all_reduce(output)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The routed output of the rows of `x`: with the normed shared expert
        summed in and None if fused, else with the shared output before its norm."""
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=x,
            gating_output=router_logits,
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            topk=self.top_k,
            renormalize=True,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        routed = self.experts(x, topk_weights, topk_ids)
        if self.experts.has_fused_shared_experts:
            return routed, None
        return routed, self._shared_expert(x)
