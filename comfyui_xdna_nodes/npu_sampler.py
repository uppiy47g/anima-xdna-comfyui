"""Opt-in OUTER_SAMPLE wrapper for NPU Euler denoising, VAE latent to VAE latent.

Keep ComfyUI's model preparation and cleanup but replace the inner sampling
call, including the two latent conversions outside KSAMPLER.sample.
"""

from functools import partial
from types import SimpleNamespace

import torch

from anima_xdna_poc import chain
from anima_xdna_poc.air_denoise import HOST_WEIGHTS, LATENT_SHAPE, DenoisePlan
from anima_xdna_poc.errors import PrototypeError, UnsupportedTensor
from .model_wrapper import WRAPPER_KEY

SAMPLER_KEY = "anima_xdna2_npu_denoise"
# Present on ComfyUI conditioning but unused by Anima's model call beyond ``model_conds``.
_COND_KEYS = frozenset((
    "attention_mask", "cross_attn", "model_conds", "pooled_output", "t5xxl_ids", "t5xxl_weights", "uuid",
))
_OPTION_KEYS = frozenset(("transformer_options", "to_load_options"))
_TRANSFORMER_KEYS = frozenset(("wrappers", "callbacks", "sample_sigmas"))


def enabled():
    return chain.run_resident_denoise is not None


def _comfy():
    from comfy.k_diffusion import sampling
    from comfy import latent_formats, model_base, model_sampling, patcher_extension, samplers

    return SimpleNamespace(
        sample_euler=sampling.sample_euler,
        process_conds=samplers.process_conds,
        Anima=model_base.Anima,
        Wan21=latent_formats.Wan21,
        BaseModel=model_base.BaseModel,
        CONST=model_sampling.CONST,
        Flow=model_sampling.ModelSamplingDiscreteFlow,
        KSAMPLER=samplers.KSAMPLER,
        CFGGuider=samplers.CFGGuider,
        WrappersMP=patcher_extension.WrappersMP,
        CallbacksMP=patcher_extension.CallbacksMP,
    )


def _reject(message):
    raise UnsupportedTensor(f"NPU denoising {message}; no CPU fallback")


def _check_sampler(sampler, comfy):
    if type(sampler) is not comfy.KSAMPLER or sampler.sampler_function is not comfy.sample_euler:
        _reject("supports only ComfyUI's euler sampler")
    if sampler.extra_options or sampler.inpaint_options:
        _reject("does not support sampler options")


def _check_guider(guider, comfy):
    kind = type(guider)
    if (not isinstance(guider, comfy.CFGGuider) or kind.predict_noise is not comfy.CFGGuider.predict_noise
            or kind.outer_sample is not comfy.CFGGuider.outer_sample
            or kind.inner_sample is not comfy.CFGGuider.inner_sample):
        _reject("requires ComfyUI's CFG guider")
    # Exactly 1.0: ComfyUI then skips the negative pass and returns the conditional output.
    if guider.cfg != 1.0:
        _reject(f"requires cfg 1.0, got {guider.cfg}")


def _check_options(model_options, comfy):
    extra = set(model_options) - _OPTION_KEYS
    transformer = model_options.get("transformer_options", {})
    extra |= set(transformer) - _TRANSFORMER_KEYS
    if extra:
        _reject("cannot apply model options " + ", ".join(sorted(map(str, extra))))
    allowed = {
        comfy.WrappersMP.DIFFUSION_MODEL: {WRAPPER_KEY},
        comfy.WrappersMP.OUTER_SAMPLE: {SAMPLER_KEY},
    }
    for kind, entries in transformer.get("wrappers", {}).items():
        active = {key for key, values in entries.items() if values} - allowed.get(kind, set())
        if active:
            _reject(f"cannot run {kind} wrappers " + ", ".join(sorted(map(str, active))))
    prepare = transformer.get("callbacks", {}).get(comfy.CallbacksMP.ON_PREPARE_STATE, {})
    if any(prepare.values()):
        _reject("cannot run per-step state callbacks")


def _check_model(inner, comfy):
    sampling = inner.model_sampling
    kind = type(sampling)
    methods = [(name, comfy.CONST) for name in (
        "calculate_input", "calculate_denoised", "noise_scaling", "inverse_noise_scaling")]
    methods.append(("timestep", comfy.Flow))
    if (not isinstance(sampling, comfy.CONST) or not isinstance(sampling, comfy.Flow)
            or any(getattr(kind, name) is not getattr(base, name) for name, base in methods)):
        _reject("requires the flow-matching CONST model sampling")
    if sampling.multiplier != 1.0 or getattr(sampling, "noise_scale", 1.0) != 1.0:
        _reject("requires model sampling multiplier and noise scale 1.0")
    if type(inner) is not comfy.Anima or any(
        getattr(getattr(inner, name), "__func__", None) is not getattr(comfy.BaseModel, name)
        for name in ("apply_model", "_apply_model", "process_timestep", "process_latent_in", "process_latent_out")
    ):
        _reject("requires ComfyUI's unmodified model call")
    fmt = inner.latent_format
    if (type(fmt) is not comfy.Wan21 or fmt.scale_factor != 1.0
            or "process_in" in vars(fmt) or "process_out" in vars(fmt)):
        _reject("requires the Wan21 latent format with scale factor 1.0")
    if inner.get_dtype_inference() != torch.float32:
        _reject("requires float32 inference on the CPU host")


def _context(conds):
    positive = conds.get("positive")
    if set(conds) - {"positive", "negative"} or positive is None or len(positive) != 1:
        _reject("requires exactly one positive conditioning")
    cond = positive[0]
    extra = set(cond) - _COND_KEYS
    if extra:
        _reject("cannot apply conditioning " + ", ".join(sorted(map(str, extra))))
    model_conds = cond.get("model_conds", {})
    value = model_conds.get("c_crossattn")
    if set(model_conds) != {"c_crossattn"} or type(value).__name__ != "CONDRegular":
        _reject("requires only the adapted text context as model conditioning")
    context = value.cond
    if (not isinstance(context, torch.Tensor) or tuple(context.shape) != (1, 512, 1024)
            or context.dtype not in (torch.float32, torch.bfloat16) or context.device.type != "cpu"):
        _reject("requires one CPU text context [1,512,1024]")
    # The model casts the context to float32; the resident blocks consume BF16.
    return context.to(torch.bfloat16).contiguous()


def _host_weights(diffusion):
    timesteps = diffusion.t_embedder[0]
    norm = diffusion.final_layer.layer_norm
    if (
        diffusion.patch_spatial != 2 or diffusion.patch_temporal != 1 or not diffusion.concat_padding_mask
        or diffusion.extra_per_block_abs_pos_emb or not diffusion.use_adaln_lora
        or diffusion.pos_emb_cls != "rope3d"
        or type(timesteps).__name__ != "Timesteps" or timesteps.num_channels != 2048
        or getattr(diffusion.t_embedding_norm, "eps", None) != 1e-6
        or getattr(norm, "elementwise_affine", True) or getattr(norm, "eps", None) != 1e-6
    ):
        _reject("requires the native Anima 2B pre/post layers")
    weights = {}
    for name in HOST_WEIGHTS:
        module = diffusion.get_submodule(name.rsplit(".", 1)[0])
        if (getattr(module, "bias", None) is not None or getattr(module, "weight_function", None)
                or getattr(module, "bias_function", None)):
            _reject(f"cannot apply bias or lazy weight patches on {name}")
        weights[name] = module.weight.detach().contiguous()
    return weights


def host_sinusoids(diffusion, sigmas):
    """Verification mode: the CPU features of the model call, one step at a time like ComfyUI."""
    with torch.no_grad():
        rows = [diffusion.t_embedder[0](sigma.view(1, 1)).reshape(2048) for sigma in sigmas[:-1]]
    return torch.stack(rows).contiguous()


def build_plan(sampler, guider, sigmas, device, callback, noise, latent_image, denoise_mask,
               seed=None, latent_shapes=None, comfy=None):
    comfy = comfy or _comfy()
    _check_sampler(sampler, comfy)
    _check_guider(guider, comfy)
    _check_options(guider.model_options, comfy)
    if denoise_mask is not None:
        _reject("does not support masks or inpainting")
    for name, value in (("noise", noise), ("latent", latent_image)):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != LATENT_SHAPE:
            _reject(f"requires a 512x512 batch-1 {name} {LATENT_SHAPE}")
    inner = guider.inner_model
    _check_model(inner, comfy)
    inner.latent_shapes = latent_shapes
    # Anima's text adapter needs no latent. Never supply a CPU model-space copy.
    guider.conds = comfy.process_conds(inner, noise, guider.conds, device, latent_image=None,
                                      denoise_mask=None, seed=seed, latent_shapes=latent_shapes)
    diffusion = inner.diffusion_model
    weights = _host_weights(diffusion)
    sinusoids = host_sinusoids(diffusion, sigmas) if chain.denoise_sinusoid == "host" else None
    return DenoisePlan(
        noise=noise, latent=latent_image, sigmas=sigmas, context=_context(guider.conds),
        latent_mean=inner.latent_format.latents_mean, latent_std=inner.latent_format.latents_std,
        rope=(), weights=weights, sinusoids=sinusoids, callback=callback,
    )


class AnimaXDNASamplerWrapper:
    """Scope the inner call to this guider, never the shared model or ComfyUI class."""

    def __init__(self, runtime=None):
        self.runtime = runtime

    def __call__(self, executor, *args, **kwargs):
        guider = executor.class_obj
        comfy = _comfy()
        if (not isinstance(guider, comfy.CFGGuider) or "inner_sample" in vars(guider)
                or "outer_sample" in vars(guider) or type(guider).outer_sample is not comfy.CFGGuider.outer_sample):
            _reject("cannot replace a custom guider's sampling methods")
        guider.inner_sample = partial(self._inner_sample, guider, comfy)
        try:
            return executor(*args, **kwargs)
        finally:
            del guider.inner_sample

    def _inner_sample(self, guider, comfy, noise, latent_image, device, sampler, sigmas, denoise_mask,
                      callback, disable_pbar, seed, latent_shapes=None):
        diffusion = guider.inner_model.diffusion_model
        runtime = self.runtime or getattr(diffusion, "xdna_active_runtime", None)
        if runtime is None:
            raise RuntimeError("Anima XDNA NPU denoising has no active runtime; run it through a ComfyUI sampler")
        try:
            plan = build_plan(sampler, guider, sigmas, device, callback, noise, latent_image, denoise_mask,
                              seed, latent_shapes, comfy)
            return runtime.denoise(diffusion, plan)
        except PrototypeError as error:
            runtime.diagnostics.last_error = str(error)
            raise RuntimeError(f"Anima XDNA NPU denoising failed: {error}") from error

    def to(self, _device):
        return self

    def cleanup(self, **_kwargs):
        pass
