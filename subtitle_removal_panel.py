"""Tk panel for removing soft subtitle streams."""

from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from subtitle_removal import SubtitleRemovalService, plan_jobs


@dataclass(frozen=True)
class SubtitleRemovalPanel:
    widget: object
    is_busy: object
    suspend: object
    shutdown: object


def build_subtitle_removal_panel(parent, app, initial_source=None):
    panel = ttk.Frame(parent, padding=12)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(4, weight=1)
    source_paths = []
    events = Queue()
    cancel = threading.Event()
    state = {'busy': False, 'closed': False, 'after': None}
    service = SubtitleRemovalService(app)

    output_dir_var = tk.StringVar(value='')
    recursive_var = tk.BooleanVar(value=True)
    overwrite_var = tk.BooleanVar(value=False)
    scope_var = tk.StringVar(value='仅 ASS/SSA')
    status_var = tk.StringVar(value='选择含软字幕的视频，输出为同名 _nosub 文件')
    controls = []

    ttk.Label(panel, text='移除字幕轨道', font=('Microsoft YaHei UI', 12, 'bold')).grid(row=0, column=0, sticky='w')
    hint = ttk.Label(panel, text='移除视频中可开关的软字幕。画面和全部音轨直接复制，硬字幕保持原样。', wraplength=730)
    hint.grid(row=1, column=0, sticky='w', pady=(4, 10))

    input_frame = ttk.LabelFrame(panel, text='输入视频')
    input_frame.grid(row=2, column=0, sticky='ew', pady=5)
    input_frame.columnconfigure(0, weight=1)
    listbox = tk.Listbox(input_frame, height=5, selectmode=tk.EXTENDED)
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
        add_paths(filedialog.askopenfilenames(parent=panel, title='选择含字幕的视频', filetypes=(('视频', '*.mkv *.mp4 *.mov *.m4v *.ts *.m2ts'), ('所有文件', '*.*'))))

    def add_folder():
        path = filedialog.askdirectory(parent=panel, title='选择视频目录')
        if path:
            add_paths((path,))

    ttk.Button(input_frame, text='添加文件', command=add_files).grid(row=0, column=2, padx=8, pady=(8, 3), sticky='ew')
    ttk.Button(input_frame, text='添加目录', command=add_folder).grid(row=1, column=2, padx=8, pady=3, sticky='ew')
    ttk.Button(input_frame, text='清空列表', command=lambda: (source_paths.clear(), refresh_list())).grid(row=2, column=2, padx=8, pady=(3, 8), sticky='ew')
    if initial_source:
        add_paths((initial_source,))

    options = ttk.LabelFrame(panel, text='输出设置')
    options.grid(row=3, column=0, sticky='ew', pady=5)
    ttk.Checkbutton(options, text='扫描子目录', variable=recursive_var).grid(row=0, column=0, padx=8, pady=8, sticky='w')
    ttk.Checkbutton(options, text='覆盖已有 _nosub 文件', variable=overwrite_var).grid(row=0, column=1, padx=8, pady=8, sticky='w')
    ttk.Label(options, text='移除范围').grid(row=1, column=0, padx=8, pady=8, sticky='w')
    scope_combo = ttk.Combobox(options, textvariable=scope_var, values=('仅 ASS/SSA', '全部软字幕'), state='readonly', width=18)
    scope_combo.grid(row=1, column=1, padx=4, pady=8, sticky='w')
    ttk.Label(options, text='输出目录（留空保存到源文件旁）').grid(row=2, column=0, padx=8, pady=(0, 8), sticky='w')
    output_entry = ttk.Entry(options, textvariable=output_dir_var)
    output_entry.grid(row=2, column=1, padx=4, pady=(0, 8), sticky='ew')
    options.columnconfigure(1, weight=1)
    browse = ttk.Button(options, text='浏览...', command=lambda: output_dir_var.set(filedialog.askdirectory(parent=panel, title='选择输出目录') or output_dir_var.get()))
    browse.grid(row=2, column=2, padx=8, pady=(0, 8))
    controls.extend((scope_combo, output_entry, listbox))
    for widget in input_frame.winfo_children():
        if isinstance(widget, (ttk.Button, ttk.Checkbutton)):
            controls.append(widget)
    for widget in options.winfo_children():
        if isinstance(widget, (ttk.Button, ttk.Checkbutton)):
            controls.append(widget)

    queue_frame = ttk.LabelFrame(panel, text='处理状态')
    queue_frame.grid(row=4, column=0, sticky='nsew', pady=5)
    queue_frame.columnconfigure(0, weight=1)
    queue_frame.rowconfigure(0, weight=1)
    tree = ttk.Treeview(queue_frame, columns=('source', 'target', 'status'), show='headings', height=5)
    for key, title, width in (('source', '源文件', 330), ('target', '输出文件', 330), ('status', '状态', 200)):
        tree.heading(key, text=title)
        tree.column(key, width=width, anchor='w')
    tree.grid(row=0, column=0, sticky='nsew', padx=(8, 0), pady=8)
    queue_scroll = ttk.Scrollbar(queue_frame, orient='vertical', command=tree.yview)
    queue_scroll.grid(row=0, column=1, sticky='ns', padx=(0, 8), pady=8)
    tree.configure(yscrollcommand=queue_scroll.set)

    def set_busy(value):
        state['busy'] = value
        for widget in controls:
            widget.configure(state='disabled' if value else ('readonly' if isinstance(widget, ttk.Combobox) else 'normal'))
        start.configure(text='停止处理' if value else '开始移除', state='normal')

    def start_task():
        if state['busy']:
            cancel.set()
            start.configure(text='正在停止...', state='disabled')
            return
        try:
            app.require_registration()
            inputs = [p for p in app.expand_inputs(source_paths, recursive_var.get()) if '_nosub' not in p.stem.lower()]
            if not inputs:
                raise ValueError('没有待处理的视频文件')
            overwrite = overwrite_var.get()
            jobs = plan_jobs(inputs, output_dir_var.get().strip() or None, overwrite=overwrite)
            remove_all = scope_var.get() == '全部软字幕'
            if overwrite and any(target.exists() for _, target in jobs) and not messagebox.askyesno('覆盖已有结果', '替换已有的 _nosub 文件？原视频保留。', parent=panel):
                return
            for row in tree.get_children():
                tree.delete(row)
            for source, target in jobs:
                tree.insert('', tk.END, iid=str(source), values=(str(source), str(target), '等待'))
        except Exception as exc:
            messagebox.showerror('无法开始移除字幕', str(exc), parent=panel)
            return
        cancel.clear()
        set_busy(True)
        progress['value'] = 0
        status_var.set(f'准备处理 {len(jobs)} 个视频...')

        def worker():
            completed = failed = 0
            for index, (source, target) in enumerate(jobs, 1):
                if cancel.is_set():
                    break
                events.put(('row', (str(source), '处理中')))
                try:
                    service.export(source, target, remove_all=remove_all, overwrite=overwrite, cancel_event=cancel,
                                  progress_callback=lambda fraction, message: events.put(('progress', ((index - 1 + fraction) / len(jobs) * 100, message))))
                    events.put(('row', (str(source), '完成')))
                    completed += 1
                except Exception as exc:
                    if cancel.is_set():
                        events.put(('row', (str(source), '已停止')))
                        break
                    failed += 1
                    events.put(('row', (str(source), '失败：' + str(exc)[-160:])))
            events.put(('done', (completed, failed, cancel.is_set())))

        threading.Thread(target=worker, daemon=True).start()

    start = ttk.Button(panel, text='开始移除', command=start_task)
    start.grid(row=5, column=0, sticky='w', pady=(8, 4))
    progress = ttk.Progressbar(panel, maximum=100)
    progress.grid(row=5, column=0, sticky='ew', padx=(110, 0), pady=(8, 4))
    status_label = ttk.Label(panel, textvariable=status_var, wraplength=730)
    status_label.grid(row=6, column=0, sticky='ew', pady=(3, 0))
    panel.bind('<Configure>', lambda event: (hint.configure(wraplength=max(300, event.width-30)), status_label.configure(wraplength=max(300, event.width-30))))

    def poll():
        if state['closed']:
            return
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == 'progress':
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
                    status_var.set(f'{"已停止" if stopped else "处理结束"} · 成功 {completed} / 失败 {failed}；硬字幕不会被删除')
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
    return SubtitleRemovalPanel(panel, lambda: state['busy'], suspend, shutdown)
