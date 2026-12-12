"""Official-contract flow matching and joint video/action sampling.

FlowMatchScheduler mirrors upstream kairos/modules/schedulers/flow_match.py
(equations only; training-weight branches kept for fidelity).  KairosWAM
predict_action mirrors the official KairosEmbodiedWAMPipeline.infer_video_action_joint
real-only (non-co) path: each step runs one video DiT forward on the evolving
latents (per-token timestep, history pinned to first-frame latents) and one
real-only action forward that consumes that step's history-frame video K/V.
"""

import math

import torch

from .model import ActionDiT, VideoDiT


class FlowMatchScheduler:
    """Equation copy of the official FlowMatchScheduler (inference paths)."""

    def __init__(
        self,
        num_inference_steps: int = 100,
        num_train_timesteps: int = 1000,
        shift: float = 3.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.0,
        extra_one_step: bool = False,
        exponential_shift: bool = False,
        exponential_shift_mu: float | None = None,
        shift_terminal: float | None = None,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.extra_one_step = extra_one_step
        self.exponential_shift = exponential_shift
        self.exponential_shift_mu = exponential_shift_mu
        self.shift_terminal = shift_terminal

    def set_timesteps(
        self,
        num_inference_steps: int = 100,
        denoising_strength: float = 1.0,
        shift: float | None = None,
        dynamic_shift_len: int | None = None,
        num_frames: int = 1,
    ) -> None:
        if shift is not None:
            self.shift = shift
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1)[:-1]
        else:
            sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps)
        if self.exponential_shift:
            mu = self.calculate_shift(image_seq_len=dynamic_shift_len)
            self.shift = math.exp(mu) * math.sqrt(num_frames)
            sigmas = self.shift / (self.shift + (1 / sigmas - 1))
        else:
            sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        if self.shift_terminal is not None:
            one_minus_z = 1 - sigmas
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            sigmas = 1 - (one_minus_z / scale_factor)
        self.sigmas = sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps

    def step(self, model_output: torch.Tensor, progress_id: int, sample: torch.Tensor) -> torch.Tensor:
        sigma = self.sigmas[progress_id]
        if progress_id + 1 >= len(self.sigmas):
            sigma_next = 0.0
        else:
            sigma_next = self.sigmas[progress_id + 1]
        return sample + model_output * (sigma_next - sigma)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        timestep_id = torch.argmin((self.timesteps - timestep.detach().cpu()).abs())
        sigma = self.sigmas[timestep_id]
        return (1 - sigma) * original_samples + sigma * noise

    def training_target(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return noise - sample

    @staticmethod
    def calculate_shift(
        image_seq_len: int,
        base_seq_len: int = 256,
        max_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
    ) -> float:
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        return image_seq_len * m + b


class KairosWAM:
    """Joint video/action inference entry point over the checkpoint-shaped models."""

    def __init__(self, video: VideoDiT, action: ActionDiT, device: torch.device, dtype: torch.dtype = torch.float32):
        # No rope buffers to realize: both models rebuild RoPE tables per
        # forward, matching the official implementation.
        self.video = video.to(device=device, dtype=dtype).eval()
        self.action = action.to(device=device, dtype=dtype).eval()
        self.device = device
        self.dtype = dtype

    @torch.inference_mode()
    def predict_action(
        self,
        history_latents: torch.Tensor,
        future_noise: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        proprio: torch.Tensor,
        real_action_noise: torch.Tensor,
        num_steps: int = 5,
        benchmark: str | None = None,
        seed: int | None = None,
        cfg_scale: float = 1.0,
        negative_context: torch.Tensor | None = None,
        negative_context_mask: torch.Tensor | None = None,
        active_action_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Official joint loop (infer_video_action_joint), real-only semantics.

        Mirrors the official non-co-denoise path: the action DiT denoises the
        real (UAS-256) stream alone — no latent co-run — and each step runs
        one video DiT forward on the evolving latents (per-token timestep,
        history pinned to first-frame latents) followed by one action forward
        that consumes that step's video K/V restricted to history-frame
        tokens (official joint flags: video_attend_action=False,
        action_attend_video_mode='history').

        Video scheduler: shift=5, sigma_min=0, extra_one_step, exponential
        shift with mu=1.609 (official WAM constructor); its shift is then
        recomputed from tokens-per-frame and latent frame count inside
        set_timesteps.  Action scheduler: plain shift=5.0, sigma_min=0.
        History frames are re-pinned to first-frame latents after every video
        step, matching the official loop.

        `active_action_slots` ([256] bool on device) applies the official UAS
        input mask (_apply_uas_input_mask): inactive slots start at exactly 0
        and are re-zeroed after every solver step, matching checkpoints
        trained with uas_input_mask_cfg={'enabled': True}.

        CFG (cfg_scale != 1.0) mirrors the official non-merged branch: the
        negative pass is a pure-video forward on the SAME pre-step latents
        (mot_infer_pure_video_dit_once), the video velocity combines as
        nega + cfg_scale * (posi - nega), and the action velocity is NOT
        guided.  The negative context comes from the caller (official
        inputs_nega, typically the empty-prompt encoding).
        """
        if cfg_scale != 1.0 and negative_context is None:
            raise ValueError("cfg_scale != 1.0 requires negative_context (official inputs_nega)")
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            future_noise = torch.randn(future_noise.shape, device=self.device, dtype=self.dtype, generator=generator)
            real_noise = torch.randn(real_action_noise.shape, device=self.device, dtype=self.dtype, generator=generator)
        else:
            real_noise = real_action_noise
        if active_action_slots is not None:
            slot_mask = (~active_action_slots.to(self.device)).reshape(1, 1, -1)
            real_noise = real_noise.masked_fill(slot_mask, 0.0)

        history_frames = history_latents.shape[2]
        latents = torch.cat((history_latents, future_noise), dim=2)
        total_frames = latents.shape[2]
        latent_h, latent_w = latents.shape[3], latents.shape[4]
        patch_h, patch_w = self.video.patch_size[-2], self.video.patch_size[-1]
        tokens_per_frame = ((latent_h + patch_h - 1) // patch_h) * ((latent_w + patch_w - 1) // patch_w)
        video_history_tokens = history_frames * tokens_per_frame

        video_scheduler = FlowMatchScheduler(
            shift=5.0, sigma_min=0.0, extra_one_step=True,
            exponential_shift=True, exponential_shift_mu=1.609,
        )
        video_scheduler.set_timesteps(
            num_steps, denoising_strength=1.0,
            dynamic_shift_len=tokens_per_frame, num_frames=total_frames,
        )
        action_scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        action_scheduler.set_timesteps(num_steps, denoising_strength=1.0)

        real_a = real_noise
        # SWA/DSWA masks depend only on shapes; build once, reuse every step
        # (BlockMask on GPU, else dense bool).
        video_masks = self.video.build_masks(total_frames, tokens_per_frame, history_frames)
        for progress_id in range(num_steps):
            timestep = video_scheduler.timesteps[progress_id].to(device=self.device, dtype=self.dtype).unsqueeze(0)
            cache, video_velocity = self.video.forward_with_cache(
                latents, history_frames, context, context_mask, future_timestep=timestep,
                masks=video_masks,
            )
            if cfg_scale != 1.0:
                _, video_velocity_nega = self.video.forward_with_cache(
                    latents, history_frames, negative_context, negative_context_mask,
                    future_timestep=timestep,
                )
                video_velocity = video_velocity_nega + cfg_scale * (video_velocity - video_velocity_nega)
            latents = video_scheduler.step(video_velocity, progress_id, latents)
            latents[:, :, :history_frames] = history_latents

            timestep_action = action_scheduler.timesteps[progress_id].to(device=self.device, dtype=self.dtype).unsqueeze(0)
            real_velocity = self.action(
                real_a, timestep_action, context, context_mask, proprio, cache, benchmark,
                video_history_tokens,
            )
            real_a = action_scheduler.step(real_velocity, progress_id, real_a)
            if active_action_slots is not None:
                real_a = real_a.masked_fill(slot_mask, 0.0)
        return latents[:, :, history_frames:], real_a

    @torch.inference_mode()
    def predict_action_deploy(
        self,
        history_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        proprio: torch.Tensor,
        action_mask: torch.Tensor,
        benchmark: str,
        *,
        fps: float,
        action_fps: float,
        co_latent_fps: float | None = None,
        fps_rope_base_fps: float = 16.0,
        action_start_frame_offset: float = 1.0,
        latent_future_frames: int = 3,
        action_horizon: int = 36,
        co_latent_horizon: int = 36,
        num_steps: int = 5,
        seed: int | None = None,
        temporal_compression_factor: float = 4.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Official deployment loop: WanVideoPipelineACE.infer_action with
        SimpleWAM + mutual co-denoise (tools/closed_loop_benchmarks evaluation
        path, wam_infer_mode='action').

        Stage 1 -- ONE video DiT pass.  latents = [clean history | Gaussian
        future]; per-token timestep [0 | timesteps.max()] ("history clean,
        future kept at Gaussian noise and encoded once at the fully-noised
        endpoint"); its post-RoPE K/V (all layers) is cached and serves every
        action denoising step.  The video stream is never denoised.

        Stage 2 -- num_steps action steps.  The joint [UAS-256 | latent-32]
        sequence denoises together (mutual co-denoise, one shared action
        timestep): physical FPS RoPE puts UAS tokens on the action clock
        (offset 1: token j = transition to frame j+1) and latent tokens on
        the co_latent clock (offset 1), both in video latent-frame base
        units.  Action queries read every video token (all_history_causal)
        plus the full action sequence; GATED video layers contribute no
        cache so those layers run action-only attention.  After every solver
        step the UAS input mask re-zeros inactive slots (trained contract).

        Noise contract (official generate_noise / NoiseInitializer / use_co):
        fresh CPU fp32 generators -- video noise and action noise both from
        `seed`, co-latent noise from `seed + 1`.

        Returns (real actions [B, action_horizon, 256], co latents
        [B, co_latent_horizon, 32]).
        """
        if action_mask is None:
            raise ValueError("uas_input_mask_cfg is enabled: action_mask is required")
        history_frames = history_latents.shape[2]
        latent_h, latent_w = history_latents.shape[3], history_latents.shape[4]
        patch_h, patch_w = self.video.patch_size[-2], self.video.patch_size[-1]
        tokens_per_frame = ((latent_h + patch_h - 1) // patch_h) * ((latent_w + patch_w - 1) // patch_w)
        total_frames = history_frames + latent_future_frames

        # Scheduler setup mirrors the pipeline __call__: exponential-shift
        # video schedule (prefill timestep = its max), plain shift for actions.
        video_scheduler = FlowMatchScheduler(
            shift=5.0, sigma_min=0.0, extra_one_step=True,
            exponential_shift=True, exponential_shift_mu=1.609,
        )
        video_scheduler.set_timesteps(
            num_steps, denoising_strength=1.0,
            dynamic_shift_len=tokens_per_frame, num_frames=total_frames,
        )
        action_scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        action_scheduler.set_timesteps(num_steps, denoising_strength=1.0)

        # Noise (official: fresh CPU fp32 generators, rand_device='cpu').
        def noise(shape: tuple[int, ...], gen_seed: int) -> torch.Tensor:
            generator = torch.Generator("cpu").manual_seed(int(gen_seed))
            return torch.randn(shape, generator=generator, dtype=torch.float32).to(
                device=self.device, dtype=self.dtype)

        latents = noise((1, history_latents.shape[1], total_frames, latent_h, latent_w),
                        seed if seed is not None else 0)
        latents[:, :, :history_frames] = history_latents
        real_a = noise((1, action_horizon, 256), seed if seed is not None else 0)
        co_a = None
        if co_latent_horizon > 0:
            co_a = noise((1, co_latent_horizon, 32),
                         None if seed is None else int(seed) + 1)

        # UAS input mask: inactive slots are exactly 0 at input and after
        # every solver step (official _apply_uas_input_mask multiplies).
        slot_mask = action_mask.to(device=self.device, dtype=self.dtype)
        real_a = real_a * slot_mask

        # Stage 1: single video prefill at the fully-noised endpoint.
        prefill_timestep = video_scheduler.timesteps.max().reshape(1).to(
            device=self.device, dtype=self.dtype)
        cache = self.video.prefill(
            latents, history_frames, context, context_mask,
            future_timestep=prefill_timestep, fps=fps, base_fps=fps_rope_base_fps,
        )

        # Stage 2: joint action co-denoise against the cached video K/V.
        for progress_id in range(num_steps):
            timestep_action = action_scheduler.timesteps[progress_id].to(
                device=self.device, dtype=self.dtype).unsqueeze(0)
            pred_real, pred_co = self.action.forward_deploy(
                real_a, co_a, timestep_action, context, context_mask, proprio,
                cache, benchmark,
                action_fps=action_fps, co_latent_fps=co_latent_fps,
                base_fps=fps_rope_base_fps,
                temporal_compression_factor=temporal_compression_factor,
                start_frame_offset=action_start_frame_offset,
            )
            if co_a is not None:
                co_a = action_scheduler.step(pred_co, progress_id, co_a)
            real_a = action_scheduler.step(pred_real, progress_id, real_a)
            real_a = real_a * slot_mask
        return real_a, co_a
