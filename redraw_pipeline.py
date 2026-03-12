from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import cv2
import imageio_ffmpeg
import numpy as np
import requests

LogFn = Optional[Callable[[str], None]]
ProgressFn = Optional[Callable[[float, str], None]]


def _default_log(_: str) -> None:
    pass


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass
class RedrawPreset:
    label: str
    positive_prompt: str
    negative_prompt: str
    denoise_strength: float
    steps: int
    cfg_scale: float
    sampler_name: str
    temporal_strength: float
    pre_denoise_h: float
    pre_contrast_alpha: float
    pre_brightness_beta: float
    pre_saturation: float
    sharpen_amount: float


PRESETS: Dict[str, RedrawPreset] = {
    "cinematic-3d-redraw": RedrawPreset(
        label="Cinematic 3D Redraw",
        positive_prompt=(
            "reimagined as a modern high-end 3d animated feature film, cinematic composition, "
            "premium production design, global illumination, volumetric lighting, richer materials, "
            "more expressive faces, film-grade color design, strong depth, elegant camera language"
        ),
        negative_prompt=(
            "lowres, blurry, muddy textures, broken anatomy, duplicate face, deformed eyes, noisy edges, "
            "text, watermark, subtitle, logo, jpeg artifacts, oversharpen, flat lighting"
        ),
        denoise_strength=0.50,
        steps=28,
        cfg_scale=7.0,
        sampler_name="DPM++ 2M Karras",
        temporal_strength=0.18,
        pre_denoise_h=4.0,
        pre_contrast_alpha=1.05,
        pre_brightness_beta=2.0,
        pre_saturation=1.03,
        sharpen_amount=0.65,
    ),
    "toy-feature-remake": RedrawPreset(
        label="Toy Feature Remake",
        positive_prompt=(
            "reimagined as a premium stylized toy-feature 3d animation, big appealing shapes, modern cg, "
            "soft but rich materials, charming proportions, expressive lighting, polished family-film look"
        ),
        negative_prompt=(
            "photoreal human skin, horror, uncanny face, broken hands, extra limbs, plastic noise, low detail, text, watermark"
        ),
        denoise_strength=0.58,
        steps=30,
        cfg_scale=7.5,
        sampler_name="DPM++ 2M Karras",
        temporal_strength=0.20,
        pre_denoise_h=4.0,
        pre_contrast_alpha=1.04,
        pre_brightness_beta=2.0,
        pre_saturation=1.06,
        sharpen_amount=0.55,
    ),
    "neo-anime-cg": RedrawPreset(
        label="Neo Anime CG",
        positive_prompt=(
            "reimagined as modern anime-cg hybrid, premium 2.5d animation look, clean silhouette, dramatic rim light, "
            "vibrant but controlled color, cinematic anime staging, polished facial rendering"
        ),
        negative_prompt=(
            "old low-poly cg, muddy shading, bad proportions, noisy linework, broken face, extra fingers, text, watermark"
        ),
        denoise_strength=0.46,
        steps=26,
        cfg_scale=6.8,
        sampler_name="Euler a",
        temporal_strength=0.16,
        pre_denoise_h=3.0,
        pre_contrast_alpha=1.06,
        pre_brightness_beta=1.5,
        pre_saturation=1.07,
        sharpen_amount=0.60,
    ),
    "live-action-stylized-cg": RedrawPreset(
        label="Live Action Stylized CG",
        positive_prompt=(
            "reimagined with modern live-action cinematic language translated into stylized 3d animation, "
            "practical-looking lighting, stronger lensing, realistic staging, premium environment detail, cinematic depth of field"
        ),
        negative_prompt=(
            "cheap cg, soap-opera lighting, blurry details, bad anatomy, lowres, watermark, subtitle, logo, posterized shadows"
        ),
        denoise_strength=0.54,
        steps=32,
        cfg_scale=7.2,
        sampler_name="DPM++ SDE Karras",
        temporal_strength=0.22,
        pre_denoise_h=4.0,
        pre_contrast_alpha=1.03,
        pre_brightness_beta=1.0,
        pre_saturation=1.02,
        sharpen_amount=0.50,
    ),
    "toonyou-feature-remake": RedrawPreset(
        label="ToonYou Feature Remake",
        positive_prompt=(
            "reimagined as a premium stylized animated feature using the ToonYou aesthetic, appealing character design, "
            "soft cinematic lighting, polished anime-cg hybrid rendering, expressive faces, clean silhouette, toy-like charm, "
            "high-end remake energy, preserve character identity, stable facial design, stable costume details"
        ),
        negative_prompt=(
            "photoreal skin, gritty realism, horror, uncanny face, muddy shading, broken anatomy, extra fingers, deformed hands, "
            "text, subtitle, watermark, logo, oversharpen, noisy background, identity drift, inconsistent face, inconsistent hair"
        ),
        denoise_strength=0.35,
        steps=22,
        cfg_scale=6.5,
        sampler_name="Euler a",
        temporal_strength=0.22,
        pre_denoise_h=3.0,
        pre_contrast_alpha=1.04,
        pre_brightness_beta=1.5,
        pre_saturation=1.08,
        sharpen_amount=0.50,
    ),
}


def _resize(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame
    h, w = frame.shape[:2]
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)


def _apply_clahe(frame_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _adjust_color(frame_bgr: np.ndarray, saturation: float, contrast_alpha: float, brightness_beta: float) -> np.ndarray:
    adjusted = cv2.convertScaleAbs(frame_bgr, alpha=contrast_alpha, beta=brightness_beta)
    hsv = cv2.cvtColor(adjusted, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _unsharp_mask(frame_bgr: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return frame_bgr
    blurred = cv2.GaussianBlur(frame_bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(frame_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _encode_png_base64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("Failed to encode frame as PNG")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _decode_base64_image_to_bgr(payload: str) -> np.ndarray:
    if "," in payload:
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Failed to decode backend image output")
    return image


def _bgr_to_pil(frame_bgr: np.ndarray):
    from PIL import Image

    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def _pil_to_bgr(image) -> np.ndarray:
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _prepare_nvidia_runtime_paths() -> list[str]:
    added = []
    candidate_dirs = []

    for prefix in [Path(sys_prefix) if (sys_prefix := os.environ.get("CONDA_PREFIX")) else None, Path(sys.executable).parent if sys.executable else None]:
        if prefix is None:
            continue
        candidate_dirs.extend([
            prefix / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
            prefix / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
            prefix / "Lib" / "site-packages" / "nvidia" / "cuda_runtime" / "bin",
        ])

    seen = set()
    for path in candidate_dirs:
        if not path or not path.exists():
            continue
        resolved = str(path.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(resolved)
            except Exception:
                pass
        current_path = os.environ.get("PATH", "")
        path_items = current_path.split(os.pathsep) if current_path else []
        if resolved not in path_items:
            os.environ["PATH"] = resolved + os.pathsep + current_path if current_path else resolved
        added.append(resolved)
    return added


class A1111Img2ImgBackend:
    def __init__(
        self,
        base_url: str,
        checkpoint: Optional[str] = None,
        extra_payload: Optional[Dict[str, Any]] = None,
        timeout: int = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.checkpoint = checkpoint.strip() if checkpoint else None
        self.extra_payload = extra_payload or {}
        self.timeout = timeout

    def ping(self) -> dict:
        response = requests.get(f"{self.base_url}/sdapi/v1/options", timeout=30)
        response.raise_for_status()
        data = response.json()
        return {
            "backend_type": "forge_api",
            "base_url": self.base_url,
            "sd_model_checkpoint": data.get("sd_model_checkpoint"),
            "sd_vae": data.get("sd_vae"),
        }

    def redraw(
        self,
        frame_bgr: np.ndarray,
        *,
        prompt: str,
        negative_prompt: str,
        denoise_strength: float,
        steps: int,
        cfg_scale: float,
        sampler_name: str,
        seed: int = -1,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        payload: Dict[str, Any] = {
            "init_images": [_encode_png_base64(frame_bgr)],
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "denoising_strength": float(denoise_strength),
            "steps": int(steps),
            "cfg_scale": float(cfg_scale),
            "sampler_name": sampler_name,
            "seed": int(seed),
            "width": int(w),
            "height": int(h),
            "resize_mode": 0,
            "batch_size": 1,
            "n_iter": 1,
        }

        if self.checkpoint:
            payload["override_settings"] = {"sd_model_checkpoint": self.checkpoint}

        if self.extra_payload:
            payload = _deep_merge(payload, dict(self.extra_payload))

        response = requests.post(f"{self.base_url}/sdapi/v1/img2img", json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        images = data.get("images") or []
        if not images:
            raise RuntimeError("Backend returned no images")
        return _decode_base64_image_to_bgr(images[0])


class LocalOnnxSdTurboBackend:
    def __init__(
        self,
        model_dir: Union[str, Path],
        provider: str = "CUDAExecutionProvider",
        resize_max_side: int = 512,
        log_fn: LogFn = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.provider = provider
        self.resize_max_side = int(resize_max_side)
        self.log = log_fn or _default_log
        self._pipe = None

    def _ensure_pipeline(self):
        if self._pipe is not None:
            return self._pipe

        if not self.model_dir.exists():
            raise FileNotFoundError(self.model_dir)

        added_runtime_paths = _prepare_nvidia_runtime_paths()
        if added_runtime_paths:
            pass

        try:
            import onnxruntime as ort
            from diffusers import EulerDiscreteScheduler, OnnxStableDiffusionImg2ImgPipeline
        except Exception as exc:
            raise RuntimeError(
                "Local sd_turbo backend requires diffusers + transformers + onnxruntime-gpu + pillow. "
                f"Import failed: {exc}"
            ) from exc

        providers = ort.get_available_providers()
        chosen_provider = self.provider
        if chosen_provider not in providers:
            if "CUDAExecutionProvider" in providers:
                chosen_provider = "CUDAExecutionProvider"
            elif "CPUExecutionProvider" in providers:
                chosen_provider = "CPUExecutionProvider"
            else:
                raise RuntimeError(f"No usable ONNX Runtime provider found. Available: {providers}")

        pipe = OnnxStableDiffusionImg2ImgPipeline.from_pretrained(
            self.model_dir,
            provider=chosen_provider,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = EulerDiscreteScheduler.from_pretrained(self.model_dir, subfolder="scheduler")
        pipe.safety_checker = None
        self.provider = chosen_provider
        self._pipe = pipe
        return pipe

    def ping(self) -> dict:
        model_index_path = self.model_dir / "model_index.json"
        payload = {
            "backend_type": "local_sd_turbo_onnx",
            "model_dir": str(self.model_dir),
            "provider": self.provider,
            "resize_max_side": self.resize_max_side,
            "model_index_exists": model_index_path.exists(),
        }
        if model_index_path.exists():
            try:
                payload["model_index"] = json.loads(model_index_path.read_text(encoding="utf-8"))
            except Exception:
                payload["model_index"] = None
        return payload

    def redraw(
        self,
        frame_bgr: np.ndarray,
        *,
        prompt: str,
        negative_prompt: str,
        denoise_strength: float,
        steps: int,
        cfg_scale: float,
        sampler_name: str,
        seed: int = -1,
    ) -> np.ndarray:
        orig_h, orig_w = frame_bgr.shape[:2]
        working = frame_bgr
        if self.resize_max_side > 0:
            max_side = max(orig_h, orig_w)
            if max_side > self.resize_max_side:
                scale = self.resize_max_side / float(max_side)
                resized_w = max(64, int(round(orig_w * scale / 8) * 8))
                resized_h = max(64, int(round(orig_h * scale / 8) * 8))
                working = cv2.resize(frame_bgr, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
                self.log(f"Local sd_turbo resize: {orig_w}x{orig_h} -> {resized_w}x{resized_h}")

        def run_once() -> np.ndarray:
            pipe = self._ensure_pipeline()
            image = _bgr_to_pil(working)
            generator = np.random.RandomState(seed) if seed >= 0 else None
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image,
                strength=float(denoise_strength),
                num_inference_steps=int(steps),
                guidance_scale=float(cfg_scale),
                generator=generator,
            )
            return _pil_to_bgr(result.images[0])

        try:
            output = run_once()
        except Exception as exc:
            err = str(exc)
            if self.provider == "CUDAExecutionProvider" and any(token in err for token in ["CUBLAS_STATUS_EXECUTION_FAILED", "CUDA", "FusedMatMul", "onnxruntime"]):
                self.log("Local sd_turbo CUDA execution failed; falling back to CPUExecutionProvider for retry")
                self.provider = "CPUExecutionProvider"
                self._pipe = None
                output = run_once()
            else:
                raise RuntimeError(
                    "Local sd_turbo ONNX inference failed. If you are using CUDAExecutionProvider, "
                    "try CPUExecutionProvider or lower resolution / Max frames first.\n\n"
                    f"Original error: {exc}"
                ) from exc

        if output.shape[:2] != (orig_h, orig_w):
            output = cv2.resize(output, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        return output


class VideoRedrawConverter:
    def __init__(
        self,
        *,
        backend_type: str = "forge_api",
        backend_url: str = "http://127.0.0.1:7860",
        local_model_path: Optional[Union[str, Path]] = None,
        onnx_provider: str = "CUDAExecutionProvider",
        preset: str = "cinematic-3d-redraw",
        output_scale: float = 1.0,
        checkpoint: Optional[str] = None,
        prompt_suffix: str = "",
        negative_prompt_suffix: str = "",
        denoise_strength_override: Optional[float] = None,
        steps_override: Optional[int] = None,
        frame_stride: int = 1,
        temporal_strength_override: Optional[float] = None,
        extra_payload: Optional[Dict[str, Any]] = None,
        seed_mode: str = "increment",
        seed: int = 12345,
        log_fn: LogFn = None,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset: {preset}")
        if backend_type not in {"forge_api", "local_sd_turbo_onnx"}:
            raise ValueError("backend_type must be one of: forge_api, local_sd_turbo_onnx")
        if output_scale not in {1.0, 1.5, 2.0}:
            raise ValueError(f"Unsupported output_scale: {output_scale}")
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")
        if seed_mode not in {"increment", "fixed", "random"}:
            raise ValueError("seed_mode must be one of: increment, fixed, random")

        self.backend_type = backend_type
        self.backend_url = backend_url.strip()
        self.local_model_path = Path(local_model_path) if local_model_path else None
        self.onnx_provider = onnx_provider
        self.preset_name = preset
        self.preset = PRESETS[preset]
        self.output_scale = output_scale
        self.prompt_suffix = prompt_suffix.strip()
        self.negative_prompt_suffix = negative_prompt_suffix.strip()
        self.frame_stride = int(frame_stride)
        self.seed_mode = seed_mode
        self.seed = int(seed)
        self.log = log_fn or _default_log

        self.denoise_strength = float(denoise_strength_override) if denoise_strength_override is not None else self.preset.denoise_strength
        self.steps = int(steps_override) if steps_override is not None else self.preset.steps
        self.temporal_strength = (
            float(temporal_strength_override) if temporal_strength_override is not None else self.preset.temporal_strength
        )

        if self.backend_type == "forge_api":
            self.backend = A1111Img2ImgBackend(
                base_url=self.backend_url,
                checkpoint=checkpoint,
                extra_payload=extra_payload,
            )
        else:
            if not self.local_model_path:
                raise ValueError("local_model_path is required when backend_type=local_sd_turbo_onnx")
            self.backend = LocalOnnxSdTurboBackend(
                model_dir=self.local_model_path,
                provider=self.onnx_provider,
                resize_max_side=512,
                log_fn=self.log,
            )

        self._prev_input_gray: Optional[np.ndarray] = None
        self._prev_output: Optional[np.ndarray] = None

        self.log(f"Backend type: {self.backend_type}")
        if self.backend_type == "forge_api":
            self.log(f"Backend URL: {self.backend_url}")
        else:
            self.log(f"Local model path: {self.local_model_path}")
            self.log(f"ONNX provider: {self.onnx_provider}")
        self.log(f"Preset: {self.preset.label}")
        self.log(f"Output scale: {self.output_scale}x")
        self.log(f"Denoise strength: {self.denoise_strength}")
        self.log(f"Steps: {self.steps}")
        self.log(f"Frame stride: {self.frame_stride}")
        self.log(f"Seed mode: {self.seed_mode}")

    def ping_backend(self) -> dict:
        info = self.backend.ping()
        location = info.get("base_url") or info.get("model_dir") or self.backend_type
        self.log(f"Connected backend: {location}")
        return info

    def inspect_video(self, input_path: Union[str, Path]) -> VideoInfo:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {input_path}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()

        if fps <= 0:
            fps = 24.0
        return VideoInfo(width=width, height=height, fps=fps, frame_count=frame_count)

    def prepare_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        frame = _resize(frame_bgr, self.output_scale)
        p = self.preset

        if p.pre_denoise_h > 0:
            frame = cv2.fastNlMeansDenoisingColored(frame, None, p.pre_denoise_h, p.pre_denoise_h, 7, 21)

        frame = _apply_clahe(frame, clip_limit=2.0)
        frame = _adjust_color(frame, p.pre_saturation, p.pre_contrast_alpha, p.pre_brightness_beta)
        frame = _unsharp_mask(frame, p.sharpen_amount)
        return frame

    def build_prompts(self) -> tuple[str, str]:
        positive = self.preset.positive_prompt
        negative = self.preset.negative_prompt
        if self.prompt_suffix:
            positive = f"{positive}, {self.prompt_suffix}"
        if self.negative_prompt_suffix:
            negative = f"{negative}, {self.negative_prompt_suffix}"
        return positive, negative

    def _frame_seed(self, frame_index: int) -> int:
        if self.seed_mode == "fixed":
            return self.seed
        if self.seed_mode == "random":
            return -1
        return self.seed + frame_index

    def _warp_prev_output(self, current_input_gray: np.ndarray) -> Optional[np.ndarray]:
        if self._prev_input_gray is None or self._prev_output is None:
            return None
        if self._prev_input_gray.shape != current_input_gray.shape:
            return None
        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_input_gray,
                current_input_gray,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )
            h, w = current_input_gray.shape[:2]
            grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            map_x = grid_x - flow[..., 0]
            map_y = grid_y - flow[..., 1]
            warped = cv2.remap(
                self._prev_output,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            return warped
        except Exception:
            return None

    def _stabilize_output(self, output_bgr: np.ndarray, current_input_gray: np.ndarray) -> np.ndarray:
        warped_prev = self._warp_prev_output(current_input_gray)
        if warped_prev is None or self.temporal_strength <= 0:
            return output_bgr
        return cv2.addWeighted(output_bgr, 1.0 - self.temporal_strength, warped_prev, self.temporal_strength, 0)

    def _interpolate_frame(self, prepared_frame: np.ndarray, current_input_gray: np.ndarray) -> np.ndarray:
        warped_prev = self._warp_prev_output(current_input_gray)
        if warped_prev is None:
            return prepared_frame
        base = cv2.addWeighted(prepared_frame, 0.25, warped_prev, 0.75, 0)
        return base

    def convert_video(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        progress_fn: ProgressFn = None,
        keep_audio: bool = True,
        max_frames: Optional[int] = None,
    ) -> dict:
        input_path = Path(input_path)
        output_path = Path(output_path)
        progress = progress_fn or (lambda _ratio, _msg: None)

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        info = self.inspect_video(input_path)
        out_w = max(1, int(round(info.width * self.output_scale)))
        out_h = max(1, int(round(info.height * self.output_scale)))
        self.log(f"Input video: {info.width}x{info.height}, {info.fps:.3f} fps, {info.frame_count} frames")
        self.log(f"Output video: {out_w}x{out_h}")
        progress(0.01, "Reading video metadata")

        backend_info = self.ping_backend()
        progress(0.03, "Connected to redraw backend")

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="legacy_redraw_v4_") as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            temp_video = tmp_dir_path / "redrawn_video.mp4"
            temp_audio = tmp_dir_path / "audio.m4a"

            self._extract_audio(ffmpeg_exe, input_path, temp_audio, keep_audio)
            render_result = self._render_video_frames(
                input_path=input_path,
                temp_video=temp_video,
                info=info,
                progress=progress,
                output_size=(out_w, out_h),
                max_frames=max_frames,
            )
            self._finalize_output(ffmpeg_exe, temp_video, temp_audio, output_path)

        progress(1.0, "Done")
        self.log(f"Saved output: {output_path}")
        positive_prompt, negative_prompt = self.build_prompts()
        return {
            "input": str(input_path),
            "output": str(output_path),
            "preset": self.preset_name,
            "output_scale": self.output_scale,
            "backend": backend_info,
            "render": render_result,
            "prompts": {
                "positive": positive_prompt,
                "negative": negative_prompt,
            },
            "video": {
                "input_width": info.width,
                "input_height": info.height,
                "output_width": out_w,
                "output_height": out_h,
                "fps": info.fps,
                "frame_count": info.frame_count,
            },
        }

    def _render_video_frames(
        self,
        *,
        input_path: Path,
        temp_video: Path,
        info: VideoInfo,
        progress: Callable[[float, str], None],
        output_size: tuple[int, int],
        max_frames: Optional[int],
    ) -> dict:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {input_path}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(temp_video), fourcc, info.fps, output_size)
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Cannot create output video writer")

        positive_prompt, negative_prompt = self.build_prompts()
        total = info.frame_count if info.frame_count > 0 else 1
        if max_frames is not None:
            total = min(total, max_frames)

        actual_redraw_count = 0
        frame_index = 0
        self._prev_input_gray = None
        self._prev_output = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index += 1
                if max_frames is not None and frame_index > max_frames:
                    break

                prepared = self.prepare_frame(frame)
                current_input_gray = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
                should_redraw = (
                    self._prev_output is None or self.frame_stride <= 1 or (frame_index - 1) % self.frame_stride == 0
                )

                if should_redraw:
                    output = self.backend.redraw(
                        prepared,
                        prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        denoise_strength=self.denoise_strength,
                        steps=self.steps,
                        cfg_scale=self.preset.cfg_scale,
                        sampler_name=self.preset.sampler_name,
                        seed=self._frame_seed(frame_index),
                    )
                    actual_redraw_count += 1
                else:
                    output = self._interpolate_frame(prepared, current_input_gray)

                output = self._stabilize_output(output, current_input_gray)
                output = cv2.resize(output, output_size, interpolation=cv2.INTER_LANCZOS4)
                writer.write(output)

                self._prev_input_gray = current_input_gray
                self._prev_output = output.copy()

                if frame_index == 1 or frame_index % 5 == 0 or frame_index == total:
                    ratio = min(0.98, frame_index / max(total, 1))
                    progress(
                        ratio,
                        f"Rendering frame {frame_index}/{total} (model redraws: {actual_redraw_count})",
                    )
        finally:
            cap.release()
            writer.release()

        return {
            "processed_frames": frame_index,
            "actual_model_redraws": actual_redraw_count,
            "frame_stride": self.frame_stride,
        }

    def _extract_audio(self, ffmpeg_exe: str, input_path: Path, temp_audio: Path, keep_audio: bool) -> None:
        if not keep_audio:
            self.log("Audio retention disabled")
            return

        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(temp_audio),
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            self.log("No audio stream extracted (or audio extraction failed). Output will be video-only.")
        else:
            self.log("Audio extracted successfully")

    def _finalize_output(self, ffmpeg_exe: str, temp_video: Path, temp_audio: Path, output_path: Path) -> None:
        if temp_audio.exists() and temp_audio.stat().st_size > 0:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(temp_video),
                "-i",
                str(temp_audio),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(output_path),
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode == 0:
                self.log("Merged original audio into output video")
                return
            self.log("Audio merge failed; falling back to video-only output")

        shutil.copy2(temp_video, output_path)


def parse_extra_payload(extra_payload_json: str) -> Dict[str, Any]:
    raw = extra_payload_json.strip()
    if not raw:
        return {}
    return json.loads(raw)



def export_run_metadata(target_path: Union[str, Path], payload: dict) -> None:
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
