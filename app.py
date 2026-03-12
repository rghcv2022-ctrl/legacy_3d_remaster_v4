from __future__ import annotations

import argparse
import os
import queue
import threading
import traceback
from pathlib import Path
from typing import Optional, Union
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from redraw_pipeline import PRESETS, VideoRedrawConverter, export_run_metadata, parse_extra_payload


APP_TITLE = "Legacy 3D Remaster v4"
DEFAULT_OUTPUT_SUFFIX = "_redraw_v4.mp4"
SCALE_CHOICES = ["1.0", "1.5", "2.0"]
SEED_MODES = ["increment", "fixed", "random"]
BACKEND_TYPES = ["forge_api", "local_sd_turbo_onnx"]
ONNX_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
DEFAULT_LOCAL_MODEL_PATH = str(Path.home() / "AppData" / "Local" / "SDV2V" / "models" / "sd_turbo")
DEFAULT_TOONYOU_CHECKPOINT = "toonyou_beta6.safetensors"
TOONYOU_CONTROLNET_PAYLOAD = """{
  \"alwayson_scripts\": {
    \"ControlNet\": {
      \"args\": [
        {
          \"enabled\": true,
          \"module\": \"canny\",
          \"model\": \"control_v11p_sd15_canny [d14c016b]\",
          \"weight\": 0.72,
          \"resize_mode\": \"Just Resize\",
          \"processor_res\": 512,
          \"threshold_a\": 100,
          \"threshold_b\": 200,
          \"guidance_start\": 0.0,
          \"guidance_end\": 1.0,
          \"control_mode\": \"Balanced\",
          \"pixel_perfect\": true
        }
      ]
    }
  }
}"""

PRESET_UI_DEFAULTS = {
    "toonyou-feature-remake": {
        "backend_type": "forge_api",
        "checkpoint": DEFAULT_TOONYOU_CHECKPOINT,
        "scale": "1.0",
        "frame_stride": "1",
        "seed_mode": "fixed",
        "seed": "12345",
        "prompt_suffix": (
            "cute but premium remake, polished anime feature look, soft key light, appealing facial design, "
            "rounded forms, expressive eyes, toy-like charm, clean edges, preserve character identity, stable face design"
        ),
        "negative_prompt": (
            "photorealism, gritty realism, horror, ugly face, extra limbs, bad hands, lowres, muddy shading, text, watermark, "
            "identity drift, inconsistent face, inconsistent hair"
        ),
        "extra_payload": TOONYOU_CONTROLNET_PAYLOAD,
    }
}


class RedrawApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("980x860")

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: Optional[threading.Thread] = None

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.backend_type_var = tk.StringVar(value="forge_api")
        self.backend_url_var = tk.StringVar(value="http://127.0.0.1:7860")
        self.local_model_path_var = tk.StringVar(value=DEFAULT_LOCAL_MODEL_PATH)
        self.onnx_provider_var = tk.StringVar(value="CUDAExecutionProvider")
        self.checkpoint_var = tk.StringVar()
        self.preset_var = tk.StringVar(value="cinematic-3d-redraw")
        self.scale_var = tk.StringVar(value="1.0")
        self.denoise_var = tk.StringVar(value="0.50")
        self.steps_var = tk.StringVar(value="28")
        self.frame_stride_var = tk.StringVar(value="1")
        self.max_frames_var = tk.StringVar(value="")
        self.seed_mode_var = tk.StringVar(value="increment")
        self.seed_var = tk.StringVar(value="12345")
        self.keep_audio_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_ui()
        self.root.after(120, self._drain_events)
        self._load_preset_defaults(self.preset_var.get())

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root)
        outer.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(outer, highlightthickness=0)
        self.v_scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.v_scrollbar.set)

        self.v_scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        main = ttk.Frame(self.canvas, padding=16)
        self._canvas_window = self.canvas.create_window((0, 0), window=main, anchor="nw")

        main.bind("<Configure>", self._on_main_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        ttk.Label(main, text=APP_TITLE, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(
            main,
            text=(
                "这版走的是生成模型重绘路线：\n"
                "老片源负责提供镜头、动作、构图和角色参考，真正输出由模型重新绘画。"
            ),
            wraplength=900,
        ).pack(anchor="w", pady=(6, 14))

        form = ttk.Frame(main)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(form, text="Input video").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.input_var).grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        ttk.Button(form, text="Browse...", command=self.choose_input).grid(row=row, column=2, sticky="ew", pady=6)

        row += 1
        ttk.Label(form, text="Output video").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.output_var).grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        ttk.Button(form, text="Save as...", command=self.choose_output).grid(row=row, column=2, sticky="ew", pady=6)

        row += 1
        ttk.Label(form, text="Backend type").grid(row=row, column=0, sticky="w", pady=6)
        backend_box = ttk.Combobox(form, textvariable=self.backend_type_var, values=BACKEND_TYPES, state="readonly")
        backend_box.grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Label(form, text="Backend URL").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.backend_url_var).grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        ttk.Button(form, text="Ping Backend", command=self.ping_backend).grid(row=row, column=2, sticky="ew", pady=6)

        row += 1
        ttk.Label(form, text="Local ONNX model path").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.local_model_path_var).grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        ttk.Button(form, text="Browse model...", command=self.choose_local_model_dir).grid(row=row, column=2, sticky="ew", pady=6)

        row += 1
        ttk.Label(form, text="ONNX provider").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Combobox(form, textvariable=self.onnx_provider_var, values=ONNX_PROVIDERS, state="readonly").grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Label(form, text="Checkpoint (Forge only)").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.checkpoint_var).grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        ttk.Label(form, text="本地 sd_turbo 后端不需要这个").grid(row=row, column=2, sticky="w", pady=6)

        row += 1
        ttk.Label(form, text="Preset").grid(row=row, column=0, sticky="w", pady=6)
        preset_box = ttk.Combobox(form, textvariable=self.preset_var, values=list(PRESETS.keys()), state="readonly")
        preset_box.grid(row=row, column=1, sticky="w", padx=8, pady=6)
        preset_box.bind("<<ComboboxSelected>>", lambda _evt: self._load_preset_defaults(self.preset_var.get()))

        row += 1
        ttk.Label(form, text="Output scale").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Combobox(form, textvariable=self.scale_var, values=SCALE_CHOICES, state="readonly").grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Label(form, text="Denoise strength").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.denoise_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)
        ttk.Label(form, text="越高越像重新画一遍").grid(row=row, column=2, sticky="w", pady=6)

        row += 1
        ttk.Label(form, text="Steps").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.steps_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Label(form, text="Frame stride").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.frame_stride_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)
        ttk.Label(form, text="1 = 每帧都跑模型；2/3 = 隔帧重绘").grid(row=row, column=2, sticky="w", pady=6)

        row += 1
        ttk.Label(form, text="Max frames (optional)").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.max_frames_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)
        ttk.Label(form, text="先小样测试时很有用").grid(row=row, column=2, sticky="w", pady=6)

        row += 1
        ttk.Label(form, text="Seed mode").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Combobox(form, textvariable=self.seed_mode_var, values=SEED_MODES, state="readonly").grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Label(form, text="Seed").grid(row=row, column=0, sticky="w", pady=6)
        ttk.Entry(form, textvariable=self.seed_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)

        row += 1
        ttk.Checkbutton(form, text="Keep original audio", variable=self.keep_audio_var).grid(row=row, column=1, sticky="w", padx=8, pady=6)

        prompt_frame = ttk.LabelFrame(main, text="Prompt control", padding=10)
        prompt_frame.pack(fill="both", expand=False, pady=(14, 8))
        prompt_frame.columnconfigure(0, weight=1)

        ttk.Label(prompt_frame, text="Prompt suffix").grid(row=0, column=0, sticky="w")
        self.prompt_suffix_text = tk.Text(prompt_frame, height=4, wrap="word")
        self.prompt_suffix_text.grid(row=1, column=0, sticky="ew", pady=(4, 10))

        ttk.Label(prompt_frame, text="Negative prompt suffix").grid(row=2, column=0, sticky="w")
        self.negative_prompt_text = tk.Text(prompt_frame, height=3, wrap="word")
        self.negative_prompt_text.grid(row=3, column=0, sticky="ew", pady=(4, 10))

        ttk.Label(prompt_frame, text="Extra payload JSON (for ControlNet / IP-Adapter / scripts)").grid(row=4, column=0, sticky="w")
        self.extra_payload_text = tk.Text(prompt_frame, height=8, wrap="word")
        self.extra_payload_text.grid(row=5, column=0, sticky="ew", pady=(4, 0))

        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=(8, 10))
        ttk.Button(actions, text="Start Redraw", command=self.start_convert).pack(side="left")
        ttk.Button(actions, text="Open Output Folder", command=self.open_output_folder).pack(side="left", padx=8)

        ttk.Progressbar(main, variable=self.progress_var, maximum=100).pack(fill="x", pady=(4, 8))
        ttk.Label(main, textvariable=self.status_var).pack(anchor="w")

        log_frame = ttk.LabelFrame(main, text="Log", padding=8)
        log_frame.pack(fill="both", expand=True, pady=(14, 0))
        self.log_text = tk.Text(log_frame, height=18, wrap="word")
        self.log_text.pack(fill="both", expand=True)
        self.log_text.configure(state="disabled")

    def _on_main_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self._canvas_window, width=event.width)

    def _on_mousewheel(self, event) -> None:
        focused = self.root.focus_get()
        if isinstance(focused, tk.Text):
            return
        delta = 0
        if getattr(event, "delta", 0):
            delta = int(-event.delta / 120)
        elif getattr(event, "num", None) == 5:
            delta = 1
        elif getattr(event, "num", None) == 4:
            delta = -1
        if delta:
            self.canvas.yview_scroll(delta, "units")

    def _set_text_widget(self, widget: tk.Text, value: str) -> None:
        widget.delete("1.0", "end")
        if value:
            widget.insert("1.0", value)

    def _load_preset_defaults(self, preset_name: str) -> None:
        preset = PRESETS[preset_name]
        self.denoise_var.set(f"{preset.denoise_strength:.2f}")
        self.steps_var.set(str(preset.steps))

        ui_defaults = PRESET_UI_DEFAULTS.get(preset_name)
        if not ui_defaults:
            return

        if ui_defaults.get("backend_type"):
            self.backend_type_var.set(ui_defaults["backend_type"])
        if ui_defaults.get("checkpoint"):
            self.checkpoint_var.set(ui_defaults["checkpoint"])
        if ui_defaults.get("scale"):
            self.scale_var.set(ui_defaults["scale"])
        if ui_defaults.get("frame_stride"):
            self.frame_stride_var.set(ui_defaults["frame_stride"])
        if ui_defaults.get("seed_mode"):
            self.seed_mode_var.set(ui_defaults["seed_mode"])
        if ui_defaults.get("seed"):
            self.seed_var.set(ui_defaults["seed"])
        self._set_text_widget(self.prompt_suffix_text, ui_defaults.get("prompt_suffix", ""))
        self._set_text_widget(self.negative_prompt_text, ui_defaults.get("negative_prompt", ""))
        self._set_text_widget(self.extra_payload_text, ui_defaults.get("extra_payload", ""))

    def choose_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose input video",
            filetypes=[("Video Files", "*.mp4 *.mov *.avi *.mkv *.wmv"), ("All Files", "*.*")],
        )
        if not path:
            return
        self.input_var.set(path)
        if not self.output_var.get().strip():
            self.output_var.set(str(self._default_output_path(path)))

    def choose_output(self) -> None:
        initial = self.output_var.get().strip() or str(self._default_output_path(self.input_var.get().strip() or "output.mp4"))
        path = filedialog.asksaveasfilename(
            title="Choose output video",
            initialfile=Path(initial).name,
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4"), ("All Files", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def choose_local_model_dir(self) -> None:
        initial = self.local_model_path_var.get().strip() or str(Path.home())
        path = filedialog.askdirectory(title="Choose local ONNX model directory", initialdir=initial)
        if path:
            self.local_model_path_var.set(path)

    def _default_output_path(self, input_path: Union[str, Path]) -> Path:
        p = Path(input_path)
        if p.suffix:
            return p.with_name(p.stem + DEFAULT_OUTPUT_SUFFIX)
        return Path.cwd() / (p.name + DEFAULT_OUTPUT_SUFFIX)

    def open_output_folder(self) -> None:
        output = self.output_var.get().strip()
        if not output:
            messagebox.showinfo(APP_TITLE, "还没有输出路径。")
            return
        folder = Path(output).resolve().parent
        try:
            os.startfile(str(folder))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"无法打开目录：{exc}")

    def ping_backend(self) -> None:
        try:
            converter = self._build_converter()
            info = converter.ping_backend()
            lines = ["连接成功"]
            for key in ["backend_type", "base_url", "model_dir", "provider", "sd_model_checkpoint", "sd_vae"]:
                value = info.get(key)
                if value not in (None, "", []):
                    lines.append(f"{key}: {value}")
            text = "\n".join(lines)
            self._append_log(text)
            messagebox.showinfo(APP_TITLE, text)
        except Exception as exc:
            self._append_log(str(exc))
            messagebox.showerror(APP_TITLE, f"连接失败：{exc}")

    def _build_converter(self) -> VideoRedrawConverter:
        extra_payload = parse_extra_payload(self.extra_payload_text.get("1.0", "end").strip())
        return VideoRedrawConverter(
            backend_type=self.backend_type_var.get(),
            backend_url=self.backend_url_var.get().strip(),
            local_model_path=self.local_model_path_var.get().strip() or None,
            onnx_provider=self.onnx_provider_var.get(),
            preset=self.preset_var.get(),
            output_scale=float(self.scale_var.get()),
            checkpoint=self.checkpoint_var.get().strip() or None,
            prompt_suffix=self.prompt_suffix_text.get("1.0", "end").strip(),
            negative_prompt_suffix=self.negative_prompt_text.get("1.0", "end").strip(),
            denoise_strength_override=float(self.denoise_var.get().strip()),
            steps_override=int(self.steps_var.get().strip()),
            frame_stride=int(self.frame_stride_var.get().strip()),
            extra_payload=extra_payload,
            seed_mode=self.seed_mode_var.get(),
            seed=int(self.seed_var.get().strip()),
            log_fn=lambda msg: self.events.put(("log", msg)),
        )

    def start_convert(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo(APP_TITLE, "任务正在运行中。")
            return

        input_path = self.input_var.get().strip()
        output_path = self.output_var.get().strip()
        if not input_path:
            messagebox.showwarning(APP_TITLE, "请选择输入视频。")
            return
        if not output_path:
            output_path = str(self._default_output_path(input_path))
            self.output_var.set(output_path)

        self.progress_var.set(0)
        self.status_var.set("Starting...")
        self._append_log("=" * 60)
        self._append_log(f"Input : {input_path}")
        self._append_log(f"Output: {output_path}")
        self._append_log(f"Preset: {self.preset_var.get()}")
        self._append_log(f"Scale : {self.scale_var.get()}x")
        self._append_log(f"Backend type: {self.backend_type_var.get()}")
        if self.backend_type_var.get() == "forge_api":
            self._append_log(f"Backend URL: {self.backend_url_var.get()}")
        else:
            self._append_log(f"Local model: {self.local_model_path_var.get()}")
            self._append_log(f"ONNX provider: {self.onnx_provider_var.get()}")

        self.worker = threading.Thread(
            target=self._worker_convert,
            args=(input_path, output_path, self.keep_audio_var.get(), self.max_frames_var.get().strip()),
            daemon=True,
        )
        self.worker.start()

    def _worker_convert(self, input_path: str, output_path: str, keep_audio: bool, max_frames_raw: str) -> None:
        try:
            converter = self._build_converter()
            max_frames = int(max_frames_raw) if max_frames_raw else None
            result = converter.convert_video(
                input_path,
                output_path,
                progress_fn=lambda ratio, msg: self.events.put(("progress", (ratio, msg))),
                keep_audio=keep_audio,
                max_frames=max_frames,
            )
            export_run_metadata(Path(output_path).with_suffix(".json"), result)
            self.events.put(("done", result))
        except Exception as exc:
            tb = traceback.format_exc()
            user_message = str(exc)
            if self.backend_type_var.get() == "local_sd_turbo_onnx" and ("CUBLAS_STATUS_EXECUTION_FAILED" in tb or "FusedMatMul" in tb):
                user_message = (
                    "本地 sd_turbo GPU 推理失败。\n\n"
                    "我已经把本地后端改成会优先缩到 512 边长，并在 GPU 失败时尝试回退 CPU。\n"
                    "如果你还看到这个错误，先把：\n"
                    "- Output scale 保持 1.0\n"
                    "- Max frames 先设成 5~20\n"
                    "- ONNX provider 暂时改成 CPUExecutionProvider\n\n"
                    f"原始错误：{exc}"
                )
            self.events.put(("error", f"{user_message}\n\n{tb}"))

    def _drain_events(self) -> None:
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                self._append_log(str(payload))
            elif kind == "progress":
                ratio, msg = payload
                self.progress_var.set(max(0.0, min(100.0, float(ratio) * 100.0)))
                self.status_var.set(str(msg))
            elif kind == "done":
                self.progress_var.set(100.0)
                self.status_var.set("Done")
                output = payload.get("output") if isinstance(payload, dict) else None
                self._append_log("Finished successfully.")
                if output:
                    self._append_log(f"Saved to: {output}")
                messagebox.showinfo(APP_TITLE, "重绘完成。")
            elif kind == "error":
                self.status_var.set("Failed")
                self._append_log(str(payload))
                messagebox.showerror(APP_TITLE, str(payload))

        self.root.after(120, self._drain_events)

    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--input", help="Input video path")
    parser.add_argument("--output", help="Output video path")
    parser.add_argument("--backend-type", choices=BACKEND_TYPES, default="forge_api")
    parser.add_argument("--backend-url", default="http://127.0.0.1:7860", help="WebUI / Forge API base URL")
    parser.add_argument("--local-model-path", default=DEFAULT_LOCAL_MODEL_PATH, help="Local ONNX sd_turbo model directory")
    parser.add_argument("--onnx-provider", choices=ONNX_PROVIDERS, default="CUDAExecutionProvider")
    parser.add_argument("--checkpoint", help="Optional checkpoint override")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="cinematic-3d-redraw")
    parser.add_argument("--scale", type=float, choices=[1.0, 1.5, 2.0], default=1.0)
    parser.add_argument("--denoise", type=float, default=0.50)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--seed-mode", choices=SEED_MODES, default="increment")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--prompt-suffix", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--extra-payload-json", default="")
    parser.add_argument("--no-audio", action="store_true", help="Do not keep original audio")
    return parser



def run_cli(args: argparse.Namespace) -> int:
    if not args.input:
        raise SystemExit("--input is required in CLI mode")

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(input_path.stem + DEFAULT_OUTPUT_SUFFIX)

    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print(f"Preset: {args.preset}")
    print(f"Scale : {args.scale}x")
    print(f"Backend type: {args.backend_type}")
    if args.backend_type == "forge_api":
        print(f"Backend URL: {args.backend_url}")
    else:
        print(f"Local model: {args.local_model_path}")
        print(f"ONNX provider: {args.onnx_provider}")

    converter = VideoRedrawConverter(
        backend_type=args.backend_type,
        backend_url=args.backend_url,
        local_model_path=args.local_model_path,
        onnx_provider=args.onnx_provider,
        preset=args.preset,
        output_scale=args.scale,
        checkpoint=args.checkpoint,
        prompt_suffix=args.prompt_suffix,
        negative_prompt_suffix=args.negative_prompt,
        denoise_strength_override=args.denoise,
        steps_override=args.steps,
        frame_stride=args.frame_stride,
        extra_payload=parse_extra_payload(args.extra_payload_json),
        seed_mode=args.seed_mode,
        seed=args.seed,
        log_fn=lambda msg: print(msg, flush=True),
    )
    result = converter.convert_video(
        input_path,
        output_path,
        progress_fn=lambda ratio, msg: print(f"[{ratio * 100:6.2f}%] {msg}", flush=True),
        keep_audio=not args.no_audio,
        max_frames=args.max_frames,
    )
    export_run_metadata(output_path.with_suffix(".json"), result)
    print("Done")
    return 0



def run_gui() -> None:
    root = tk.Tk()
    RedrawApp(root)
    root.mainloop()


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.input:
        raise SystemExit(run_cli(args))
    run_gui()
