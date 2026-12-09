"""Tk panel for generating a second instrumental audio track in MP4."""
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from accompaniment import (
    BS_ROFORMER_MODEL_FILE,
    AccompanimentOptions,
    AccompanimentService,
    plan_jobs,
)

ENGINE_CHOICES = ('自动', 'CPU', 'GPU')
MODEL_CHOICES = ('BS-RoFormer 高质量', 'MDX Inst HQ 5 快速')


@dataclass(frozen=True)
class AccompanimentPanel:
    widget: object
    is_busy: object
    suspend: object
    shutdown: object


def build_accompaniment_panel(parent, app, initial_source=None):
    panel = ttk.Frame(parent, padding=12)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(4, weight=1)
    source_paths = []
    events = Queue()
    cancel = threading.Event()
    state = {'busy': False, 'closed': False, 'after': None}
    service = AccompanimentService(app)

    output_dir_var = tk.StringVar(value='')
    engine_var = tk.StringVar(value='自动')
    model_var = tk.StringVar(value=MODEL_CHOICES[0] if app.find_resource(BS_ROFORMER_MODEL_FILE) else MODEL_CHOICES[1])
    track_var = tk.IntVar(value=1)
    denoise_var = tk.BooleanVar(value=False)
    recursive_var = tk.BooleanVar(value=True)
    overwrite_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value='选择视频后生成伴奏，输出为 _karaoke.mp4')
    actual_engine = tk.StringVar(value='AI引擎：待运行')
    progress = ttk.Progressbar(panel, maximum=100)
    controls = []

    ttk.Label(panel, text='伴奏生成（音轨1原唱 / 音轨2伴奏）', font=('Microsoft YaHei UI', 12, 'bold')).grid(row=0, column=0, sticky='w')
    ttk.Label(panel, text='BS-RoFormer 高质量模式适合 GTX 1070 8GB，MDX Inst HQ 5 为快速模式；画面复制，不重新编码。高质量模式首次运行会加载约 639MB 权重，请先试听。', wraplength=760).grid(row=1, column=0, sticky='w', pady=(4, 10))

    input_frame = ttk.LabelFrame(panel, text='输入视频')
    input_frame.grid(row=2, column=0, sticky='ew', pady=5)
    input_frame.columnconfigure(0, weight=1)
    listbox = tk.Listbox(input_frame, height=6, selectmode=tk.EXTENDED)
    listbox.grid(row=0, column=0, rowspan=3, sticky='nsew', padx=8, pady=8)
    scrollbar = ttk.Scrollbar(input_frame, orient='vertical', command=listbox.yview)
    scrollbar.grid(row=0, column=1, rowspan=3, sticky='ns', pady=8)
    listbox.configure(yscrollcommand=scrollbar.set)

    def refresh_list():
        listbox.delete(0, tk.END)
        for path in source_paths:
            listbox.insert(tk.END, str(path))

    def add_paths(paths):
        for path in paths:
            if path and path not in source_paths:
                source_paths.append(path)
        refresh_list()

    def add_files():
        add_paths(filedialog.askopenfilenames(parent=panel, title='选择视频', filetypes=(('视频', '*.mp4 *.mkv *.mov *.m4v *.ts *.m2ts'), ('所有文件', '*.*'))))

    def add_folder():
        path = filedialog.askdirectory(parent=panel, title='选择视频目录')
        if path:
            add_paths((path,))

    ttk.Button(input_frame, text='添加文件', command=add_files).grid(row=0, column=2, padx=8, pady=(8, 3), sticky='ew')
    ttk.Button(input_frame, text='添加目录', command=add_folder).grid(row=1, column=2, padx=8, pady=3, sticky='ew')
    ttk.Button(input_frame, text='清空列表', command=lambda: (source_paths.clear(), refresh_list())).grid(row=2, column=2, padx=8, pady=(3, 8), sticky='ew')

    if initial_source:
        add_paths((initial_source,))

    options = ttk.LabelFrame(panel, text='伴奏设置')
    options.grid(row=3, column=0, sticky='ew', pady=5)
    ttk.Label(options, text='分离模型').grid(row=0, column=0, padx=8, pady=8, sticky='w')
    model_combo = ttk.Combobox(options, textvariable=model_var, values=MODEL_CHOICES, state='readonly', width=22)
    model_combo.grid(row=0, column=1, padx=4, pady=8, sticky='w')
    ttk.Label(options, text='AI引擎').grid(row=0, column=2, padx=(18, 4), pady=8, sticky='e')
    engine_combo = ttk.Combobox(options, textvariable=engine_var, values=ENGINE_CHOICES, state='readonly', width=12)
    engine_combo.grid(row=0, column=3, padx=4, pady=8, sticky='w')
    ttk.Label(options, text='原唱音轨').grid(row=0, column=4, padx=(18, 4), pady=8, sticky='e')
    track_spin = ttk.Spinbox(options, from_=1, to=99, textvariable=track_var, width=7)
    track_spin.grid(row=0, column=5, padx=4, pady=8, sticky='w')
    ttk.Checkbutton(options, text='模型降噪（更慢）', variable=denoise_var).grid(row=0, column=6, padx=12, pady=8, sticky='w')
    ttk.Checkbutton(options, text='扫描子目录', variable=recursive_var).grid(row=1, column=0, columnspan=2, padx=8, pady=(0, 8), sticky='w')
    ttk.Checkbutton(options, text='覆盖已有 _karaoke.mp4', variable=overwrite_var).grid(row=1, column=2, columnspan=3, padx=8, pady=(0, 8), sticky='w')
    ttk.Label(options, text='统一输出目录（留空则保存到源文件旁）').grid(row=2, column=0, columnspan=2, padx=8, pady=(0, 8), sticky='w')
    output_entry = ttk.Entry(options, textvariable=output_dir_var)
    output_entry.grid(row=2, column=2, columnspan=2, padx=4, pady=(0, 8), sticky='ew')
    options.columnconfigure(2, weight=1)
    ttk.Button(options, text='浏览...', command=lambda: output_dir_var.set(filedialog.askdirectory(parent=panel, title='选择输出目录') or output_dir_var.get())).grid(row=2, column=4, padx=8, pady=(0, 8))
    controls.extend((model_combo, engine_combo, track_spin, output_entry))
    for container in (input_frame, options):
        for widget in container.winfo_children():
            if isinstance(widget, (ttk.Button, ttk.Checkbutton)):
                controls.append(widget)

    queue_frame = ttk.LabelFrame(panel, text='处理状态')
    queue_frame.grid(row=4, column=0, sticky='nsew', pady=5)
    queue_frame.columnconfigure(0, weight=1)
    queue_frame.rowconfigure(0, weight=1)
    tree = ttk.Treeview(queue_frame, columns=('source', 'target', 'status'), show='headings', height=8)
    for key, title, width in (('source', '源文件', 330), ('target', '输出文件', 330), ('status', '状态', 180)):
        tree.heading(key, text=title)
        tree.column(key, width=width, anchor='w')
    tree.grid(row=0, column=0, sticky='nsew', padx=8, pady=8)
    def show_failure(event):
        item = tree.identify_row(event.y)
        if item:
            values = tree.item(item, 'values')
            if len(values) > 2 and values[2].startswith('失败：'):
                messagebox.showerror('伴奏失败详情', values[2], parent=panel)
    tree.bind('<Double-1>', show_failure)

    def set_busy(value):
        state['busy'] = value
        for widget in controls:
            widget.configure(state='disabled' if value else ('readonly' if isinstance(widget, ttk.Combobox) else 'normal'))
        start.configure(text='停止生成' if value else '开始生成', state='normal')

    def start():
        if state['busy']:
            cancel.set()
            start.configure(text='正在停止...', state='disabled')
            return
        try:
            app.require_registration()
            inputs = app.expand_inputs(source_paths, recursive_var.get())
            inputs = [p for p in inputs if '_karaoke' not in p.stem.lower()]
            if not inputs:
                raise ValueError('没有待处理的源视频；已生成的 _karaoke 文件会自动跳过')
            jobs = plan_jobs(inputs, output_dir_var.get().strip() or None)
            settings = AccompanimentOptions(
                engine={'自动': 'auto', 'CPU': 'cpu', 'GPU': 'gpu'}[engine_var.get()],
                audio_track=int(track_var.get()),
                denoise=denoise_var.get(),
                model='bs_roformer' if model_var.get() == MODEL_CHOICES[0] else 'mdx',
            )
            settings.validate()
            overwrite = overwrite_var.get()
            if overwrite and any(target.exists() for _, target in jobs) and not messagebox.askyesno('覆盖已有结果', '替换已有的 _karaoke.mp4？原视频保留。', parent=panel):
                return
            for row in tree.get_children():
                tree.delete(row)
            for source, target in jobs:
                tree.insert('', tk.END, iid=str(source), values=(str(source), str(target), '等待'))
        except Exception as exc:
            messagebox.showerror('无法开始伴奏生成', str(exc), parent=panel)
            return
        cancel.clear()
        set_busy(True)
        progress['value'] = 0
        status_var.set(f'准备处理 {len(jobs)} 个视频...')
        def worker():
            completed, failed = 0, 0
            for index, (source, target) in enumerate(jobs, 1):
                if cancel.is_set():
                    break
                events.put(('row', (str(source), '处理中')))
                try:
                    service.export(source, target, settings, overwrite=overwrite, cancel_event=cancel,
                                  engine_callback=lambda label: events.put(('engine', label)),
                                  progress_callback=lambda fraction, message: events.put(('progress', ((index-1+fraction)/len(jobs)*100, message))))
                    events.put(('row', (str(source), '完成')))
                    completed += 1
                except Exception as exc:
                    if cancel.is_set():
                        events.put(('row', (str(source), '已停止')))
                        break
                    failed += 1
                    detail = '失败：' + str(exc)
                    if service.last_log_path:
                        detail += '\n完整日志：' + str(service.last_log_path)
                    events.put(('row', (str(source), detail)))
            events.put(('done', (completed, failed, cancel.is_set())))
        threading.Thread(target=worker, daemon=True).start()

    start = ttk.Button(panel, text='开始生成', command=start)
    start.grid(row=5, column=0, sticky='w', pady=(8, 4))
    progress.grid(row=5, column=0, sticky='ew', padx=(110, 0), pady=(8, 4))
    ttk.Label(panel, textvariable=actual_engine).grid(row=6, column=0, sticky='w')
    ttk.Label(panel, textvariable=status_var, wraplength=780).grid(row=7, column=0, sticky='w', pady=(3, 0))

    def poll():
        if state['closed']:
            return
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == 'engine':
                    actual_engine.set('AI引擎：' + payload)
                elif kind == 'progress':
                    progress['value'] = payload[0]
                    status_var.set(payload[1])
                elif kind == 'row':
                    source, status = payload
                    for item in tree.get_children():
                        if tree.item(item, 'values')[0] == source:
                            values = list(tree.item(item, 'values'))
                            values[2] = status
                            tree.item(item, values=values)
                            break
                elif kind == 'done':
                    set_busy(False)
                    completed, failed, stopped = payload
                    status_var.set(f'{"已停止" if stopped else "处理结束"} · 成功 {completed} / 失败 {failed}；'
                                   + ('双击失败行查看详情和日志路径' if failed else '音轨1原唱 / 音轨2伴奏'))
        except Empty:
            pass
        state['after'] = panel.after(100, poll)

    def suspend():
        panel.grid_remove()

    def shutdown():
        state['closed'] = True
        cancel.set()
        if state['after']:
            panel.after_cancel(state['after'])

    poll()
    return AccompanimentPanel(panel, lambda: state['busy'], suspend, shutdown)
