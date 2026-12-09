"""Catalog-first batch selection UI. Tk state is only read on its main thread."""
from copy import deepcopy
import json
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from song_catalog import read_catalog
from pipeline_batch import (reconcile_catalog, run_catalog_batch,
                            run_lyrics_catalog_batch, scan_lyrics_catalog)
from firered_lyrics import ASR_MODELS

SETTINGS = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Hvideo-H265' / 'pipeline-batch.json'
STATUS = {'queued': '等待', 'running': '处理中', 'review': '待审核',
          'failed': '失败', 'skipped': '已跳过', 'cancelled': '已停止',
          'matched': '已匹配', 'unmatched': '未匹配', 'ambiguous': '有歧义'}
PAGE_SIZE = 15
WORKFLOWS = ('已制作视频 → 识别 ASS（推荐）', '完整自动制作 MV')


class AutoPipelinePanel:
    def __init__(self, parent, app, initial=None):
        self.app = app
        self.widget = ttk.Frame(parent)
        self.widget.columnconfigure(0, weight=3)
        self.widget.columnconfigure(1, weight=2)
        self.widget.rowconfigure(0, weight=1)
        self.events = Queue()
        self.cancel_event = threading.Event()
        self.running = False
        self.loading = False
        self.closed = False
        self.rows = []
        self.filtered = []
        self.checked = set()
        self.results = {}
        self.page = 1
        self.batch_ids = []
        self.report_path = None
        self.catalog_path = None
        self.catalog_source_rows = None
        self.video_matches = {}
        self.scan_report = None
        self.directory_refresh_id = None
        self.controls = []
        settings = {}
        try:
            settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        if not isinstance(settings, dict):
            settings = {}
        self._build(settings, initial)
        for var in (self.library_var, self.output_var):
            var.trace_add('write', self._directories_changed)
        self.poll_id = self.widget.after(100, self._poll)
        self.widget.after_idle(lambda: self._load_catalog(None))

    def _button(self, parent, text, command, **grid):
        button = ttk.Button(parent, text=text, command=command)
        button.grid(**grid)
        self.controls.append(button)
        return button

    def _build(self, settings, initial):
        catalog = ttk.LabelFrame(self.widget, text='第一步：选择歌曲数据（勾选歌曲或全选）')
        catalog.grid(row=0, column=0, padx=(12, 6), pady=(8, 4), sticky='nsew')
        catalog.columnconfigure(0, weight=1)
        catalog.rowconfigure(2, weight=1)
        bar = ttk.Frame(catalog)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', padx=6, pady=4)
        bar.columnconfigure(2, weight=1)
        self._button(bar, '内置歌曲数据', lambda: self._load_catalog(None), row=0, column=0, padx=3)
        self._button(bar, '选择数据表…', self._choose_sheet, row=0, column=1, padx=3)
        self._button(bar, '重新核对歌库', lambda: self._load_catalog(self.catalog_path, preserve=True), row=0, column=3, padx=3)
        self.catalog_var = tk.StringVar(value='正在加载内置歌曲数据…')
        ttk.Label(bar, textvariable=self.catalog_var).grid(row=0, column=2, sticky='w', padx=8)
        search = ttk.Frame(catalog)
        search.grid(row=1, column=0, columnspan=2, sticky='ew', padx=8, pady=4)
        search.columnconfigure(1, weight=1)
        ttk.Label(search, text='编号 / 歌名 / 歌手').grid(row=0, column=0)
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(search, textvariable=self.search_var)
        self.search_entry.grid(row=0, column=1, sticky='ew', padx=6)
        self.search_entry.bind('<Return>', lambda e: self._filter())
        self.controls.append(self.search_entry)
        self._button(search, '搜索', self._filter, row=0, column=2, padx=3)
        self.select_button = self._button(search, '全选', self._select_all, row=0, column=3, padx=3)
        self._button(search, '取消全部勾选', self._clear, row=0, column=4, padx=3)
        self.tree = ttk.Treeview(catalog, columns=('check', 'code', 'title', 'artist', 'clicks', 'status'),
                                 show='headings', height=PAGE_SIZE, selectmode='extended')
        for name, title, width in [('check', '勾选', 50), ('code', '歌曲编号', 105),
                                    ('title', '歌名 / 版本', 230), ('artist', '歌手', 130),
                                    ('clicks', '点播次数 ↓', 95), ('status', '处理结果', 180)]:
            self.tree.heading(name, text=title)
            self.tree.column(name, width=width, minwidth=45, stretch=name in ('title', 'artist', 'status'))
        self.tree.grid(row=2, column=0, padx=(8, 0), sticky='nsew')
        self.scroll = ttk.Scrollbar(catalog, orient='vertical', command=self.tree.yview)
        self.scroll.grid(row=2, column=1, padx=(0, 8), sticky='ns')
        self.tree.configure(yscrollcommand=self.scroll.set)
        for key in ('Up', 'Down', 'Prior', 'Next', 'Home', 'End'):
            self.tree.bind('<' + key + '>', self._navigate)
        self.tree.bind('<Button-1>', self._click)
        self.tree.bind('<space>', self._space)
        self.tree.bind('<<TreeviewSelect>>', self._show_detail)
        footer = ttk.Frame(catalog)
        footer.grid(row=3, column=0, columnspan=2, sticky='ew', padx=8, pady=4)
        footer.columnconfigure(0, weight=1)
        self.count_var = tk.StringVar()
        ttk.Label(footer, textvariable=self.count_var).grid(row=0, column=0, sticky='w')
        self.range_var = tk.StringVar()
        ttk.Label(footer, textvariable=self.range_var).grid(row=1, column=0, sticky='w')
        self._button(footer, '首页', lambda: self._set_page(1), row=1, column=1, padx=2)
        self._button(footer, '上一页', lambda: self._set_page(self.page - 1), row=1, column=2, padx=2)
        self.page_var = tk.StringVar(value='1')
        self.page_entry = ttk.Entry(footer, textvariable=self.page_var, width=6, justify='center')
        self.page_entry.grid(row=1, column=3, padx=3)
        self.page_entry.bind('<Return>', self._jump_to_page)
        self.controls.append(self.page_entry)
        self.page_total_var = tk.StringVar(value=' / 1')
        ttk.Label(footer, textvariable=self.page_total_var).grid(row=1, column=4, sticky='w')
        self._button(footer, '下一页', lambda: self._set_page(self.page + 1), row=1, column=5, padx=2)
        self._button(footer, '末页', self._last_page, row=1, column=6, padx=2)
        self.jump_button = self._button(footer, '跳转', self._jump_to_page, row=1, column=7, padx=2)
        for child in footer.winfo_children():
            if isinstance(child, ttk.Button):
                child.configure(width=6)
        self.detail_var = tk.StringVar(value='每页显示 15 首歌曲；勾选状态在翻页和搜索后保留。')
        ttk.Label(catalog, textvariable=self.detail_var, wraplength=850).grid(row=4, column=0, columnspan=2, sticky='w', padx=8, pady=3)

        settings_frame = ttk.LabelFrame(self.widget, text='目录设置（首次设置，之后自动记住）')
        settings_frame.grid(row=1, column=0, columnspan=2, padx=12, pady=4, sticky='ew')
        settings_frame.columnconfigure(1, weight=1)
        default_workflow = settings.get('workflow', 'direct')
        self.workflow_var = tk.StringVar(value=WORKFLOWS[0] if default_workflow == 'direct' else WORKFLOWS[1])
        ttk.Label(settings_frame, text='处理流程').grid(row=0, column=0, padx=8, pady=3)
        self.workflow_combo = ttk.Combobox(settings_frame, textvariable=self.workflow_var,
                                           values=WORKFLOWS, state='readonly', width=45)
        self.workflow_combo.grid(row=0, column=1, sticky='w', padx=4, pady=3)
        self.workflow_combo.bind('<<ComboboxSelected>>', lambda _: self._workflow_changed())
        self.controls.append(self.workflow_combo)
        saved_library = str(settings.get('library', '')).strip()
        if not saved_library or (saved_library.startswith('\\\\') and saved_library.casefold().rstrip('\\').endswith('\\karaoke')):
            saved_library = r'D:\karaoke'
        self.library_var = tk.StringVar(value=str(Path(initial).parent) if initial else saved_library)
        self.output_var = tk.StringVar(value=settings.get('output', ''))
        for i, (label, var) in enumerate([('视频文件夹 / 原歌库', self.library_var), ('成品保存目录', self.output_var)], 1):
            ttk.Label(settings_frame, text=label).grid(row=i, column=0, padx=8, pady=3)
            entry = ttk.Entry(settings_frame, textvariable=var)
            entry.grid(row=i, column=1, sticky='ew', padx=4, pady=3)
            self.controls.append(entry)
            self._button(settings_frame, '选择目录…', lambda v=var: self._choose_folder(v), row=i, column=2, padx=8, pady=3)
        selected = settings.get('asr_model', 'qwen')
        self.model_var = tk.StringVar(value=next((k for k,v in ASR_MODELS.items() if v==selected), next(iter(ASR_MODELS))))
        ttk.Label(settings_frame, text='歌词识别模型').grid(row=3,column=0,padx=8,pady=3)
        self.model_combo = ttk.Combobox(settings_frame,textvariable=self.model_var,values=tuple(ASR_MODELS),state='readonly',width=45)
        self.model_combo.grid(row=3,column=1,sticky='w',padx=4,pady=3)
        self.model_combo.bind('<<ComboboxSelected>>',lambda _: self._save_settings())
        self.controls.append(self.model_combo)

        actions = ttk.Frame(self.widget)
        actions.grid(row=2, column=0, columnspan=2, padx=12, pady=6, sticky='ew')
        actions.columnconfigure(1, weight=1)
        self.start_button = ttk.Button(actions, text='开始处理已勾选歌曲（0）', command=self._toggle)
        self.start_button.grid(row=0, column=0, padx=(0, 8))
        self.progress = ttk.Progressbar(actions, maximum=100)
        self.progress.grid(row=0, column=1, sticky='ew')
        self.open_button = ttk.Button(actions, text='打开成品目录', command=self._open_output)
        self.open_button.grid(row=0, column=2, padx=(8, 0))
        self.status_var = tk.StringVar(value='先勾选需要处理的歌曲数据。')
        ttk.Label(actions, textvariable=self.status_var, wraplength=850).grid(row=1, column=0, columnspan=3, sticky='w', pady=4)
        self.log = tk.Text(self.widget, height=1, state='disabled', wrap='word')
        self.log.grid(row=3, column=0, columnspan=2, padx=12, pady=(0, 8), sticky='ew')

        video_frame = ttk.LabelFrame(self.widget, text='右侧：视频文件夹匹配结果')
        video_frame.grid(row=0, column=1, padx=(6, 12), pady=(8, 4), sticky='nsew')
        video_frame.columnconfigure(0, weight=1); video_frame.rowconfigure(1, weight=1)
        self.video_dir_var = tk.StringVar(value='未扫描视频文件夹')
        ttk.Label(video_frame, textvariable=self.video_dir_var, wraplength=300).grid(row=0, column=0, sticky='ew', padx=8, pady=5)
        self.video_list = tk.Listbox(video_frame, height=PAGE_SIZE, exportselection=False)
        self.video_list.grid(row=1, column=0, sticky='nsew', padx=(8, 0), pady=4)
        video_scroll = ttk.Scrollbar(video_frame, orient='vertical', command=self.video_list.yview)
        video_scroll.grid(row=1, column=1, sticky='ns', padx=(0, 8), pady=4)
        self.video_list.configure(yscrollcommand=video_scroll.set)
        video_buttons = ttk.Frame(video_frame); video_buttons.grid(row=2, column=0, columnspan=2, sticky='ew', padx=8, pady=5)
        self._button(video_buttons, '选择视频文件夹…', lambda: self._choose_folder(self.library_var), row=0, column=0, padx=2)
        self._button(video_buttons, '扫描并匹配', lambda: self._load_catalog(self.catalog_path, preserve=True), row=0, column=1, padx=2)
        self._button(video_buttons, '全选已匹配', self._select_matched, row=0, column=2, padx=2)

    def _choose_sheet(self):
        path = filedialog.askopenfilename(parent=self.widget, title='选择歌曲数据表',
            filetypes=(('歌曲数据表', '*.xlsx *.xlsm *.csv'),))
        if path:
            self._load_catalog(path)

    def _workflow_key(self):
        return 'direct' if self.workflow_var.get() == WORKFLOWS[0] else 'full'

    def _workflow_changed(self):
        self._save_settings()
        self._load_catalog(self.catalog_path, preserve=True)

    def _select_matched(self):
        if self.loading or self.running:
            return
        self.checked.update(i for i, result in self.results.items()
                            if result.get('status') == 'matched')
        self._render()

    def _directories_changed(self, *args):
        if self.closed:
            return
        if self.directory_refresh_id is not None:
            self.widget.after_cancel(self.directory_refresh_id)
        self.directory_refresh_id = self.widget.after(500, self._refresh_directory)

    def _refresh_directory(self):
        self.directory_refresh_id = None
        if self.closed:
            return
        if self.loading or self.running:
            self.directory_refresh_id = self.widget.after(500, self._refresh_directory)
            return
        self._save_settings()
        self._load_catalog(self.catalog_path, preserve=True)

    def _directory_snapshot(self):
        library = self.library_var.get().strip()
        output = self.output_var.get().strip() or (str(Path(library) / '自动替换结果') if library else '')
        return library, output

    def _load_catalog(self, path, *, preserve=False, start_after=False):
        if self.running or self.loading:
            return
        if self.directory_refresh_id is not None:
            self.widget.after_cancel(self.directory_refresh_id)
            self.directory_refresh_id = None
        directories = self._directory_snapshot()
        workflow = self._workflow_key()
        selected = {self.rows[i]['song_no'] for i in self.checked} if preserve else set()
        cached = self.catalog_source_rows if preserve else None
        self.cancel_event.clear()
        self.loading = True
        self._lock(True)
        self.status_var.set('正在读取数据并匹配视频文件…')
        def load():
            try:
                original = cached if cached is not None else list(read_catalog(path))
                if directories[0] and workflow == 'direct':
                    if not Path(directories[0]).is_dir():
                        raise ValueError('视频文件夹不存在：' + directories[0])
                    report = scan_lyrics_catalog(original, directories[0], cancel_event=self.cancel_event)
                    matched_codes = set(report['row_sources'])
                    rows = [row for row in original
                            if str(row.get('song_no', '')).strip().casefold() in matched_codes]
                elif directories[0] and Path(directories[0]).is_dir():
                    rows, report = (reconcile_catalog(original, *directories, cancel_event=self.cancel_event)
                                    )
                else:
                    rows, report = original, None
                self.events.put(('catalog', rows, original, path, directories, selected, report, start_after,
                                 workflow))
            except Exception as exc:
                self.events.put(('catalog_error', str(exc)))
        threading.Thread(target=load, daemon=True).start()

    def _filter(self):
        if self.running or self.loading:
            return
        terms = self.search_var.get().casefold().split()
        self.filtered = [i for i, row in enumerate(self.rows) if all(term in
            ' '.join(str(row.get(k, '')) for k in ('song_no', 'song_name', 'singer_name')).casefold() for term in terms)]
        self.page = 1
        self.select_button.configure(text='全选筛选结果' if terms else '全选')
        self._render()

    def _values(self, i):
        row = self.rows[i]
        result = self.results.get(i, {})
        return ('☑' if i in self.checked else '☐', row.get('song_no', ''), row.get('song_name', ''),
                row.get('singer_name', ''), f"{row['click_time']:,}" if 'click_time' in row else '',
                STATUS.get(result.get('status'), '未开始'))

    def _render(self):
        total = len(self.filtered)
        page_count = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        self.page = max(1, min(self.page, page_count))
        selected = self.tree.selection()
        focused = self.tree.focus()
        self.tree.delete(*self.tree.get_children())
        start = (self.page - 1) * PAGE_SIZE
        end = min(total, start + PAGE_SIZE)
        for i in self.filtered[start:end]:
            self.tree.insert('', 'end', iid=str(i), values=self._values(i))
        self.tree.selection_set([i for i in selected if self.tree.exists(i)])
        if focused and self.tree.exists(focused):
            self.tree.focus(focused)
        self.tree.yview_moveto(0)
        self.page_var.set(str(self.page))
        self.page_total_var.set(f' / {page_count}')
        self.range_var.set(f'当前显示第 {start + 1 if total else 0}–{end} 条 / 共 {total} 条')
        self._counts()

    def _set_page(self, page):
        if self.loading or self.running:
            return
        page_count = max(1, (len(self.filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
        self.page = max(1, min(int(page), page_count))
        self._render()

    def _last_page(self):
        self._set_page(max(1, (len(self.filtered) + PAGE_SIZE - 1) // PAGE_SIZE))

    def _jump_to_page(self, event=None):
        value = self.page_var.get().strip()
        if len(value) > 10 or not value.isdecimal() or int(value) < 1:
            self.page_var.set(str(self.page))
        else:
            self._set_page(int(value))
        return 'break'

    def _navigate(self, event):
        if not self.filtered or self.loading:
            return 'break'
        focused = self.tree.focus()
        position = self.filtered.index(int(focused)) if focused else (self.page - 1) * PAGE_SIZE
        key = event.keysym
        if key in ('Home', 'End'):
            position = 0 if key == 'Home' else len(self.filtered) - 1
        else:
            step = PAGE_SIZE if key in ('Prior', 'Next') else 1
            position += step * (-1 if key in ('Up', 'Prior') else 1)
        position = max(0, min(len(self.filtered) - 1, position))
        self.page = position // PAGE_SIZE + 1
        self._render()
        item = str(self.filtered[position])
        self.tree.selection_set(item)
        self.tree.focus(item)
        self.tree.see(item)
        return 'break'

    def _counts(self):
        self.count_var.set(f'数据 {len(self.rows)} 首 · 当前筛选 {len(self.filtered)} 首 · 已勾选 {len(self.checked)} 首')
        if not self.running:
            label = '识别 ASS 并输出编号 MKV' if self._workflow_key() == 'direct' else '开始处理已勾选歌曲'
            self.start_button.configure(text=f'{label}（{len(self.checked)}）')

    def _select_all(self):
        if not self.running and not self.loading:
            self.checked.update(self.filtered)
            self._render()

    def _clear(self):
        if not self.running and not self.loading:
            self.checked.clear()
            self._render()

    def _check(self, ids):
        if self.running or self.loading:
            return
        for item in ids:
            i = int(item)
            if i in self.checked:
                self.checked.remove(i)
            else:
                self.checked.add(i)
            self.tree.item(item, values=self._values(i))
        self._counts()

    def _click(self, event):
        if self.tree.identify_column(event.x) == '#1':
            item = self.tree.identify_row(event.y)
            if item:
                self._check([item])
                return 'break'

    def _space(self, event):
        self._check(self.tree.selection())
        return 'break'

    def _show_detail(self, event=None):
        selected = self.tree.selection()
        if selected:
            result = self.results.get(int(selected[0]), {})
            self.detail_var.set(result.get('message', '点击勾选列选择歌曲。') + ('  ' + result['output'] if result.get('output') else ''))

    def _choose_folder(self, var):
        path = filedialog.askdirectory(parent=self.widget, title='选择目录')
        if path:
            var.set(path)
            if var is self.library_var and not self.output_var.get().strip():
                self.output_var.set(str(Path(path) / '自动替换结果'))
            self._save_settings()

    def _save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps(dict(library=self.library_var.get().strip(),
                output=self.output_var.get().strip(), workflow=self._workflow_key(),
                asr_model=ASR_MODELS[self.model_var.get()]), ensure_ascii=False), encoding='utf-8')
        except OSError as exc:
            self._append(f'目录设置保存失败：{exc}')

    def _open_output(self):
        path = self.output_var.get().strip()
        if path and Path(path).is_dir():
            os.startfile(path)

    def _toggle(self):
        if self.running:
            self.cancel_event.set()
            self.status_var.set('正在停止；剩余歌曲不会启动。')
            self.start_button.configure(state='disabled')
            return
        if self.loading:
            return
        if not self.checked:
            messagebox.showwarning('选择歌曲', '请先勾选歌曲数据，或点击全选。', parent=self.widget)
            return
        library = self.library_var.get().strip()
        if not library:
            self._choose_folder(self.library_var)
            library = self.library_var.get().strip()
            if not library:
                return
        output = self.output_var.get().strip() or str(Path(library) / '自动替换结果')
        self.output_var.set(output)
        self._save_settings()
        # The direct lyric workflow uses the scan mapping already shown at the
        # right; the legacy MV workflow rechecks exact numbered sources.
        if self._workflow_key() == 'direct':
            self._begin_batch()
            return
        # Re-scan just before submission as videos may have been moved since
        # import. Preserve selection by song number, never by old row index.
        self.cancel_event.clear()
        self._load_catalog(self.catalog_path, preserve=True, start_after=True)

    def _begin_batch(self):
        if not self.checked:
            self.status_var.set('勾选歌曲均没有原视频，已移除，没有启动任务。')
            return
        library, output = self._directory_snapshot()
        self.batch_ids = sorted(self.checked)
        rows = deepcopy([self.rows[i] for i in self.batch_ids])
        for i in self.batch_ids:
            self.results[i] = dict(status='queued', message='等待处理')
        self.running = True
        self.cancel_event.clear()
        self._lock(True)
        self.start_button.configure(state='normal', text='停止批量处理')
        self.progress.configure(value=0)
        direct = self._workflow_key() == 'direct'
        self.status_var.set(f"开始{'歌词识别' if direct else '自动处理'} {len(rows)} 首歌曲…")
        self._render()
        self._append(self.status_var.get())
        threading.Thread(target=self._worker, args=(rows, library, output, ASR_MODELS[self.model_var.get()], direct), daemon=True).start()

    def _worker(self, rows, library, output, asr_model='qwen', direct=False):
        try:
            runner = run_lyrics_catalog_batch if direct else run_catalog_batch
            report, jobs = runner(self.app, rows, library, output,
                asr_model=asr_model, cancel_event=self.cancel_event,
                notify=lambda *args: self.events.put(args))
            self.events.put(('done', report, jobs))
        except Exception as exc:
            self.events.put(('error', str(exc)))

    def _lock(self, locked):
        for control in self.controls:
            control.configure(state='disabled' if locked else ('readonly' if isinstance(control,ttk.Combobox) else 'normal'))
        self.start_button.configure(state='disabled' if locked else 'normal')

    def _append(self, message):
        self.log.configure(state='normal')
        self.log.insert('end', str(message).rstrip() + '\n')
        if int(self.log.index('end-1c').split('.')[0]) > 500:
            self.log.delete('1.0', '100.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _poll(self):
        try:
            for _ in range(100):
                event = self.events.get_nowait()
                kind = event[0]
                if kind == 'catalog':
                    rows, original, path, directories, selected, report, start_after = event[1:8]
                    workflow = event[8] if len(event) > 8 else 'full'
                    self.loading = False
                    if directories != self._directory_snapshot():
                        # A programmatic directory edit must not publish stale results.
                        self.catalog_source_rows = original
                        self.catalog_path = path
                        self._lock(False)
                        self._directories_changed()
                        continue
                    self.rows = rows
                    self.catalog_source_rows = original
                    self.catalog_path = path
                    self.scan_report = report if workflow == 'direct' else None
                    self.video_matches = (report.get('row_sources', {}) if workflow == 'direct' and report else {})
                    self.checked = {i for i, row in enumerate(rows) if row['song_no'] in selected}
                    self.results.clear()
                    if workflow == 'direct' and report:
                        ambiguous = {code.casefold() for code in report.get('ambiguous_codes', ())}
                        for index, row in enumerate(rows):
                            code = str(row.get('song_no', '')).strip()
                            paths = report.get('by_code', {}).get(code.casefold(), ())
                            if code.casefold() in ambiguous:
                                self.results[index] = dict(status='ambiguous', message='匹配到多个视频，请保留一个')
                            elif len(paths) == 1:
                                self.results[index] = dict(status='matched', source=str(paths[0]), message='已匹配成品视频')
                            else:
                                self.results[index] = dict(status='unmatched', message='视频目录中未找到匹配文件')
                        self.video_list.delete(0, 'end')
                        for source in report.get('files', ()):
                            self.video_list.insert('end', Path(source).name)
                        self.video_dir_var.set(f"{directories[0]} · {len(report.get('files', ())) } 个视频 · 已匹配 {report.get('matched', 0)} 首")
                    else:
                        self.video_list.delete(0, 'end')
                        self.video_dir_var.set(directories[0] or '未扫描视频文件夹')
                    self.search_var.set('')
                    self._lock(False)
                    name = str(path or '内置歌曲数据')
                    self.catalog_var.set(name + (' · 点播次数从高到低' if any('click_time' in row for row in self.rows) else ''))
                    self._filter()
                    if report is not None and workflow == 'direct':
                        summary = (f"视频 {len(report.get('files', ())) } 个 · 已匹配 {report.get('matched', 0)} 首 · "
                                   f"未匹配 {len(report.get('missing_codes', ())) } 首 · "
                                   f"歧义 {len(report.get('ambiguous_codes', ())) } 首")
                        self.status_var.set(summary)
                        self.detail_var.set(summary + '；点击“全选已匹配”后开始识别 ASS。')
                        self._append(summary)
                    elif report is not None:
                        summary = f"原表 {report['total']} 首 · 找到原视频 {report['matched']} 首 · 已移除无原视频 {report['removed']} 首"
                        if report['ambiguous_codes']:
                            summary += f" · {len(report['ambiguous_codes'])} 首有多个原视频，需核对"
                        self.status_var.set(summary)
                        self.detail_var.set(summary)
                        self._append(summary)
                    else:
                        self.status_var.set('请设置视频文件夹；数据表只用于匹配歌曲并生成编号文件名。')
                    if start_after and directories[0]:
                        self._begin_batch()
                elif kind == 'catalog_error':
                    self.loading = False
                    self._lock(False)
                    self.catalog_var.set('数据加载失败')
                    self.status_var.set('数据读取失败：' + event[1])
                    self._append(self.status_var.get())
                elif kind == 'stage':
                    self.status_var.set(event[1])
                    self._append(event[1])
                elif kind == 'progress':
                    n, fraction, message = event[1:]
                    self.progress.configure(value=(n + min(1, max(0, fraction))) / len(self.batch_ids) * 100)
                    self.status_var.set(f'{n + 1}/{len(self.batch_ids)} · {message}')
                elif kind == 'job':
                    n, job = event[1:]
                    i = self.batch_ids[n]
                    self.results[i] = job
                    if self.tree.exists(str(i)):
                        self.tree.item(str(i), values=self._values(i))
                    self._append(f"{job['row']['song_no']} · {STATUS[job['status']]} · {job['message']}")
                elif kind == 'done':
                    self.report_path, jobs = event[1:]
                    counts = {s: sum(j['status'] == s for j in jobs) for s in ('review', 'failed', 'skipped', 'cancelled')}
                    self.progress.configure(value=100 if not self.cancel_event.is_set() else self.progress['value'])
                    self.status_var.set('批量处理结束：' + '，'.join(f'{STATUS[s]} {n} 首' for s, n in counts.items()))
                    self._append(self.status_var.get() + '\n批次报告：' + str(self.report_path))
                    self._idle()
                elif kind == 'error':
                    for i in self.batch_ids:
                        if self.results[i]['status'] in ('queued', 'running'):
                            self.results[i] = dict(status='failed', message=event[1])
                    self.status_var.set('批次无法执行：' + event[1])
                    self._append(self.status_var.get())
                    self._idle()
                    self._render()
        except Empty:
            pass
        if not self.closed:
            self.poll_id = self.widget.after(100, self._poll)

    def _idle(self):
        self.running = False
        self._lock(False)
        self._counts()

    def is_busy(self):
        return self.running or self.loading

    def suspend(self):
        pass

    def shutdown(self):
        self.closed = True
        self.cancel_event.set()
        self.widget.after_cancel(self.poll_id)
        if self.directory_refresh_id is not None:
            self.widget.after_cancel(self.directory_refresh_id)


def build_auto_pipeline_panel(parent, app, initial=None):
    return AutoPipelinePanel(parent, app, initial)
