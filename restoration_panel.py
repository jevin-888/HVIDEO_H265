"""Restoration workspace; all Tk updates are delivered on the UI thread."""
from pathlib import Path
from queue import Queue, Empty
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

from inference_engine import ENGINE_CHOICES
from restoration_models import MODELS, MODEL_CHOICES, DEFAULT_MODEL
from video_restoration import (RestorationService, RestoreOptions, RestorationCancelled,
                               OUTPUT_CHOICES, DENOISE_CHOICES)


def build_restoration_panel(parent, app, initial_source=None):
    service = RestorationService(app)
    panel = ttk.Frame(parent, padding=12)
    panel.columnconfigure(1, weight=1)
    panel.rowconfigure(4, weight=1)
    source = tk.StringVar(value=initial_source or "")
    target = tk.StringVar()
    size = tk.StringVar(value="2 倍高清")
    denoise = tk.StringVar(value="关闭额外降噪")
    engine = tk.StringVar(value="自动")
    strength = tk.StringVar(value="100")
    model_choice = tk.StringVar(value=MODELS[DEFAULT_MODEL].label)
    model_hint = tk.StringVar(value=MODELS[DEFAULT_MODEL].description)
    deinterlace = tk.BooleanVar(value=False)
    seconds = tk.StringVar(value="0")
    status = tk.StringVar(value="选择视频后，先预览修复效果")
    actual_engine = tk.StringVar(value="待运行")
    detail_view = tk.BooleanVar(value=False)
    state = {"busy": False, "closed": False, "images": None, "photos": [], "after": None}
    cancel = threading.Event()
    events = Queue()
    controls = []

    def update_target(*_):
        if source.get().strip():
            path = Path(source.get())
            target.set(str(path.with_name(path.stem + "_restored.mp4")))
        state["images"] = None
        draw()

    def choose_source():
        path = filedialog.askopenfilename(parent=panel, title="选择待修复视频",
                                         filetypes=(("视频", " ".join("*"+x for x in sorted(app.VIDEO_EXTENSIONS))), ("所有文件", "*.*")))
        if path:
            source.set(path)

    def choose_target():
        path = filedialog.asksaveasfilename(parent=panel, title="保存修复视频", defaultextension=".mp4",
                                           initialfile=Path(target.get() or "restored.mp4").name, filetypes=(("MP4 视频", "*.mp4"),))
        if path:
            target.set(path)

    ttk.Label(panel, text="源视频").grid(row=0, column=0, sticky="w", pady=6)
    src_entry = ttk.Entry(panel, textvariable=source)
    src_entry.grid(row=0, column=1, sticky="ew", padx=8)
    src_button = ttk.Button(panel, text="选择视频", command=choose_source)
    src_button.grid(row=0, column=2)
    ttk.Label(panel, text="保存为").grid(row=1, column=0, sticky="w", pady=6)
    dst_entry = ttk.Entry(panel, textvariable=target)
    dst_entry.grid(row=1, column=1, sticky="ew", padx=8)
    dst_button = ttk.Button(panel, text="选择位置", command=choose_target)
    dst_button.grid(row=1, column=2)
    controls += [(w, "normal") for w in (src_entry, src_button, dst_entry, dst_button)]

    options = ttk.LabelFrame(panel, text="画质修复设置", padding=10)
    options.grid(row=2, column=0, columnspan=3, sticky="ew", pady=8)
    for column, (label, variable, choices) in enumerate((("输出尺寸", size, OUTPUT_CHOICES), ("额外降噪", denoise, DENOISE_CHOICES), ("AI 引擎", engine, ENGINE_CHOICES))):
        ttk.Label(options, text=label).grid(row=0, column=column*2, padx=(0, 5), sticky="w")
        combo = ttk.Combobox(options, textvariable=variable, values=tuple(choices), state="readonly", width=20 if column == 0 else 14)
        combo.grid(row=0, column=column*2+1, padx=(0, 12), sticky="w")
        controls.append((combo, "readonly"))
    ttk.Label(options, text="修复强度 %").grid(row=1, column=0, pady=(12, 0), sticky="w")
    spin = ttk.Spinbox(options, from_=0, to=100, increment=10, textvariable=strength, width=8)
    spin.grid(row=1, column=1, pady=(12, 0), sticky="w")
    interlace = ttk.Checkbutton(options, text="老片去隔行（梳齿画面）", variable=deinterlace)
    interlace.grid(row=1, column=2, columnspan=4, pady=(12, 0), sticky="w")
    controls += [(spin, "normal"), (interlace, "normal")]
    ttk.Label(options, text="修复模型").grid(row=2, column=0, pady=(10, 0), sticky="w")
    model_selector = ttk.Combobox(options, textvariable=model_choice, values=tuple(MODEL_CHOICES), state="readonly", width=24)
    model_selector.grid(row=2, column=1, columnspan=2, pady=(10, 0), sticky="w")
    controls.append((model_selector, "readonly"))
    ttk.Label(options, textvariable=model_hint, wraplength=370).grid(row=2, column=3, columnspan=3, pady=(10, 0), sticky="w")

    def invalidate_preview(*_):
        state["images"] = None
        model_hint.set(MODELS[MODEL_CHOICES[model_choice.get()]].description)
        actual_engine.set("待运行")
        status.set("设置已改变，请重新预览")
        draw()

    preview_bar = ttk.Frame(panel)
    preview_bar.grid(row=3, column=0, columnspan=3, sticky="ew", pady=6)
    ttk.Label(preview_bar, text="预览时间（秒）").pack(side="left")
    time_entry = ttk.Entry(preview_bar, textvariable=seconds, width=9)
    time_entry.pack(side="left", padx=8)
    controls.append((time_entry, "normal"))
    preview_button = ttk.Button(preview_bar, text="预览修复", command=lambda: start(True))
    preview_button.pack(side="left")
    controls.append((preview_button, "normal"))
    ttk.Checkbutton(preview_bar, text="100% 中心细节", variable=detail_view, command=lambda: draw()).pack(side="left", padx=16)
    ttk.Label(options, textvariable=actual_engine).grid(row=3, column=0, columnspan=6, sticky="w", pady=(6, 0))

    preview_area = ttk.Frame(panel)
    preview_area.grid(row=4, column=0, columnspan=3, sticky="nsew")
    preview_area.rowconfigure(1, weight=1)
    canvases = []
    for column, label in enumerate(("原画面（按输出尺寸显示）", "修复后")):
        preview_area.columnconfigure(column, weight=1, uniform="preview")
        ttk.Label(preview_area, text=label, anchor="center").grid(row=0, column=column, sticky="ew", pady=5)
        canvas = tk.Canvas(preview_area, background="#161b22", highlightthickness=0, width=300, height=210)
        canvas.grid(row=1, column=column, sticky="nsew", padx=3)
        canvases.append(canvas)

    def draw(*_):
        state["photos"] = []
        for i, canvas in enumerate(canvases):
            canvas.delete("all")
            if state["images"] is None:
                continue
            image = state["images"][i]
            width, height = max(1, canvas.winfo_width()-8), max(1, canvas.winfo_height()-8)
            if detail_view.get():
                crop_w, crop_h = min(width, image.width), min(height, image.height)
                left, top = (image.width-crop_w)//2, (image.height-crop_h)//2
                image = image.crop((left, top, left+crop_w, top+crop_h))
            else:
                image = image.copy()
                image.thumbnail((width, height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            state["photos"].append(photo)
            canvas.create_image(canvas.winfo_width()/2, canvas.winfo_height()/2, image=photo)

    for canvas in canvases:
        canvas.bind("<Configure>", draw)
    ttk.Label(panel, text="适合低清、噪点与轻度模糊；严重失焦细节无法保证还原。逐帧 AI 可能产生闪烁，请先预览。",
              wraplength=740).grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 3))
    actions = ttk.Frame(panel)
    actions.grid(row=6, column=0, columnspan=3, sticky="ew", pady=8)
    actions.columnconfigure(1, weight=1)
    run_button = ttk.Button(actions, text="开始修复", command=lambda: stop() if state["busy"] else start(False))
    run_button.grid(row=0, column=0, padx=(0, 14))
    progress = ttk.Progressbar(actions, maximum=100)
    progress.grid(row=0, column=1, sticky="ew")
    ttk.Label(panel, textvariable=status, wraplength=760).grid(row=7, column=0, columnspan=3, sticky="w")

    def set_busy(value):
        state["busy"] = value
        for widget, normal in controls:
            widget.configure(state="disabled" if value else normal)
        run_button.configure(text="停止修复" if value else "开始修复", state="normal")

    def start(preview):
        if state["busy"]:
            return
        try:
            app.require_registration()
            path = Path(source.get().strip())
            if not path.is_file():
                raise ValueError("请选择有效的视频文件")
            settings = RestoreOptions(size=OUTPUT_CHOICES[size.get()], denoise=DENOISE_CHOICES[denoise.get()],
                                      deinterlace=deinterlace.get(), strength=float(strength.get())/100,
                                      engine=ENGINE_CHOICES[engine.get()], model=MODEL_CHOICES[model_choice.get()])
            settings.validate()
            position = float(seconds.get()) if preview else 0.0
            output = Path(target.get().strip())
            if not preview and (output.suffix.lower() != ".mp4" or output.resolve() == path.resolve()):
                raise ValueError("请选择独立的 MP4 输出路径，不能覆盖源视频")
            overwrite = not preview and output.exists()
            if overwrite and not messagebox.askyesno("覆盖已有结果", f"替换现有文件？\n{output}", parent=panel):
                return
        except Exception as exc:
            messagebox.showerror("无法开始修复", str(exc), parent=panel)
            return
        cancel.clear()
        progress["value"] = 0
        state["images"] = None
        draw()
        set_busy(True)
        status.set("正在加载模型并预览…" if preview else "正在加载模型并修复…")

        def worker():
            try:
                report_engine = lambda label: events.put(("engine", label))
                if preview:
                    images = service.preview(path, settings, position, cancel_event=cancel, engine_callback=report_engine)
                    if not cancel.is_set():
                        events.put(("preview", images))
                    else:
                        events.put(("stopped", None))
                else:
                    service.export(path, output, settings, overwrite=overwrite, cancel_event=cancel,
                                   engine_callback=report_engine,
                                   progress_callback=lambda fraction, message: events.put(("progress", (fraction, message))))
                    events.put(("saved", output))
            except RestorationCancelled:
                events.put(("stopped", None))
            except Exception as exc:
                events.put(("stopped", None) if cancel.is_set() else ("error", str(exc)))
            finally:
                events.put(("done", None))
        threading.Thread(target=worker, daemon=True).start()

    def stop():
        cancel.set()
        run_button.configure(text="正在停止…", state="disabled")
        status.set("正在停止，等待当前推理块结束…")

    def poll():
        if state["closed"]:
            return
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == "engine":
                    actual_engine.set(payload)
                elif kind == "progress":
                    progress["value"] = payload[0]*100
                    status.set(payload[1])
                elif kind == "preview":
                    if cancel.is_set():
                        status.set("已停止预览")
                    else:
                        state["images"] = payload
                        draw()
                        status.set(f"预览完成 · 输出 {payload[1].width}×{payload[1].height}，可查看 100% 细节")
                elif kind == "saved":
                    status.set(f"修复完成：{payload}")
                    messagebox.showinfo("画质修复完成", f"已保存：\n{payload}", parent=panel)
                elif kind == "stopped":
                    status.set("已停止，未保存未完成结果")
                elif kind == "error":
                    status.set("画质修复失败，可调整设置后重试")
                    messagebox.showerror("画质修复失败", payload, parent=panel)
                elif kind == "done":
                    set_busy(False)
        except Empty:
            pass
        state["after"] = panel.after(100, poll)

    def shutdown():
        state["closed"] = True
        cancel.set()
        if state["after"]:
            panel.after_cancel(state["after"])

    source.trace_add("write", update_target)
    for variable in (model_choice, size, denoise, strength, deinterlace, seconds, engine):
        variable.trace_add("write", invalidate_preview)
    if initial_source:
        update_target()
    poll()
    return app.WatermarkPanel(panel, lambda: state["busy"], lambda: None, shutdown)
