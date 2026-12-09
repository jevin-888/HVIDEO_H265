"""Tk lyric panel: directory output, visible local models and queued worker events."""
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Queue
import os
import time
from datetime import datetime
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from lyrics_log import LyricsTaskLog

from lyrics import (LyricsOptions, LyricsService, lyrics_assets, lyrics_paths,
                    lyrics_runtime_status, lyrics_target, next_lyrics_target, load_project,
                    verification_summary, verification_text)
from lyrics_reference import (PROVIDERS, candidate_rank, candidate_text, load_lyric_lines,
                              parse_lyric_lines, search_lyrics)
from song_catalog import display_song_name, match_song, read_catalog, singer_names, update_catalog
from lyrics_languages import QWEN_LANGUAGE_OPTIONS
from firered_lyrics import ASR_MODELS

ENGINES = {'自动': 'auto', 'CPU': 'cpu', 'GPU（NVIDIA CUDA）': 'gpu'}
VOCAL_SEPARATION = {'自动（推荐）': 'auto', '始终开启': 'on', '关闭': 'off'}
ASR_LANGUAGES = {label: code for label, code, _ in QWEN_LANGUAGE_OPTIONS}
VIDEO_SUFFIXES = {'.mp4', '.mkv', '.mov', '.m4v', '.avi', '.ts', '.webm'}


def collect_video_files(folder):
    """Collect supported videos recursively from a selected folder."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('视频文件夹不存在：' + str(root))
    return sorted((path for path in root.rglob('*')
                   if path.is_file() and path.suffix.casefold() in VIDEO_SUFFIXES),
                  key=lambda path: (str(path.parent).casefold(), path.name.casefold()))

@dataclass(frozen=True)
class LyricsPanel:
    widget: object
    is_busy: object
    suspend: object
    shutdown: object


def build_lyrics_panel(parent, app, initial_source=None):
    panel = ttk.Frame(parent, padding=12)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(3, weight=1)
    state = {'busy': False, 'closed': False, 'after': None, 'auto_search_after': None,
             'check': 0, 'auto_name': '', 'catalog_matched': False, 'last_auto_key': None,
             'reference_lines': None, 'reference_name': '', 'search': 0, 'searching': False,
             'setting_reference': False, 'verification': {}, 'catalog_updating': False,
             'catalog_row': None, 'catalog_loading': False,
             'log_path': None, 'search_cancel': threading.Event(), 'search_auto': False,
             'batch_sources': [], 'rows': {}, 'started_at': None, 'active_source': '',
             'last_detail': '', 'active_stage': '等待开始', 'run_counts': (0, 0, 0),
             'task_started': None}
    cancel = threading.Event()
    events = Queue()
    controls = []
    runtime, models = lyrics_paths()
    source_var = tk.StringVar(value=str(initial_source or ''))
    project_var = tk.StringVar()
    output_dir_var = tk.StringVar(value=str(Path(initial_source).parent) if initial_source else '')
    filename_var = tk.StringVar()
    runtime_var = tk.StringVar(value=str(runtime))
    models_var = tk.StringVar(value=str(models))
    sheet_var = tk.StringVar()
    song_no_var = tk.StringVar(value='未匹配歌曲编号')
    title_var, artist_var = tk.StringVar(), tk.StringVar()
    engine_var = tk.StringVar(value='自动')
    model_var = tk.StringVar(value=next(iter(ASR_MODELS)))
    vocal_separation_var = tk.StringVar(value='自动（推荐）')
    asr_language_var = tk.StringVar(value='印尼语（id）')
    provider_var = tk.StringVar(value='自动备用（5 个来源）')
    overwrite_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value='选择双音轨视频并导入 LRC/TXT 歌词行；模型重新生成时间，输出 MKV、ASS 和歌词工程。现成 ASS 可直接封装。')
    destination_var = tk.StringVar()
    model_status_var = tk.StringVar()
    runtime_status_var = tk.StringVar(value='检查运行库…')
    log_status_var = tk.StringVar(value='每次生成会保留完整日志，包括失败原因。')
    current_var = tk.StringVar(value='当前歌曲：等待开始')
    stage_var = tk.StringVar(value='当前步骤：等待开始')
    elapsed_var = tk.StringVar(value='总耗时 00:00 · 本首 00:00')
    count_var = tk.StringVar(value='完成 0 · 失败 0 · 跳过 0')
    total_percent_var = tk.StringVar(value='0%')
    song_percent_var = tk.StringVar(value='0%')

    def append_detail(message):
        detail.configure(state='normal')
        detail.insert('end', message.rstrip() + '\n')
        # Keep UI memory bounded; complete logs remain on disk.
        line_count = int(detail.index('end-1c').split('.')[0])
        if line_count > 3000:
            detail.delete('1.0', f'{line_count - 2500}.0')
        detail.see('end')
        detail.configure(state='disabled')

    def observe_log(stage, text, path):
        # The full child transcript is retained on disk; streaming it again
        # into Tk duplicates every model line and can stall long batch runs.
        if stage == '子进程完整 stdout / stderr':
            return
        events.put(('detail', (stage, text, str(path))))

    def set_task_row(source, status='等待', percent='0%', output='', song=''):
        key = str(Path(source).resolve())
        item = state['rows'].get(key)
        if item is None:
            item = task_tree.insert('', 'end', values=(Path(source).name, song, status, percent, output))
            state['rows'][key] = item
        else:
            values = list(task_tree.item(item, 'values'))
            values[2:4] = [status, percent]
            if output: values[4] = output
            if song: values[1] = song
            task_tree.item(item, values=values)
        tag = 'success' if status == '完成' else 'error' if status == '失败' else 'muted' if status in ('跳过', '已停止') else 'active' if status != '等待' else ''
        task_tree.item(item, tags=(tag,))
        return item

    def begin_run(sources):
        task_tree.delete(*task_tree.get_children())
        state['rows'].clear()
        state['started_at'] = time.monotonic()
        state['task_started'] = None
        state['run_counts'] = (0, 0, 0)
        count_var.set('完成 0 · 失败 0 · 跳过 0')
        song_progress['value'] = progress['value'] = 0
        for source in sources: set_task_row(source)
        append_detail(f'\n[{datetime.now():%H:%M:%S}] 开始执行 · {len(sources)} 个视频')

    def show_task_progress(source, total, percent, message):
        progress['value'] = total
        total_percent_var.set(f'{total:.1f}%')
        song_progress['value'] = percent
        song_percent_var.set(f'{percent:.1f}%')
        stage_var.set('当前步骤：' + message)
        state['active_stage'] = message
        item = set_task_row(source, message, f'{percent:.1f}%')
        task_tree.see(item)
        task_tree.selection_set(item)

    def show_log():
        path = state['log_path']
        if not path or not Path(path).is_file():
            messagebox.showinfo('运行日志', '尚未开始生成，没有任务日志。', parent=panel)
            return
        window = tk.Toplevel(panel)
        window.title('歌词完整运行日志')
        window.geometry('1000x650')
        ttk.Label(window, text=str(path), wraplength=960).pack(fill='x', padx=12, pady=8)
        text = ScrolledText(window, wrap='word', font=('Consolas', 10))
        text.pack(fill='both', expand=True, padx=12, pady=6)
        def refresh():
            text.configure(state='normal')
            text.delete('1.0', 'end')
            text.insert('end', Path(path).read_text(encoding='utf-8-sig', errors='replace'))
            text.configure(state='disabled')
            text.see('end')
        buttons = ttk.Frame(window)
        buttons.pack(fill='x', padx=12, pady=8)
        ttk.Button(buttons, text='刷新', command=refresh).pack(side='left')
        ttk.Button(buttons, text='打开日志文件', command=lambda: os.startfile(str(path))).pack(side='left', padx=8)
        ttk.Button(buttons, text='打开日志文件夹', command=lambda: os.startfile(str(Path(path).parent))).pack(side='left')
        refresh()

    def refresh_destination(*_):
        try:
            if not source_var.get().strip():
                destination_var.set('输出位置：请选择视频和输出文件夹')
                return
            requested = lyrics_target(source_var.get(), output_dir_var.get(), filename_var.get(), allow_source_collision=True)
            same_source = requested.resolve() == Path(source_var.get()).expanduser().resolve()
            if same_source and overwrite_var.get():
                overwrite_var.set(False)
            overwrite.configure(state='disabled' if same_source or state['busy'] else 'normal')
            target = next_lyrics_target(source_var.get(), output_dir_var.get(), filename_var.get(), overwrite=overwrite_var.get())
            destination_var.set('输出位置：' + str(target))
        except ValueError as exc:
            destination_var.set(str(exc))

    def invalidate_reference(*_):
        state['verification'] = {}
        state['search'] += 1
        state['searching'] = False
        state['search_cancel'].set()
        state['search_cancel'] = threading.Event()
        state['reference_lines'] = None; state['reference_name'] = ''
        project_var.set('')
        # Manual search remains available while the large built-in catalog is
        # loading; the search worker validates the title/artist fields.
        search_button.configure(state='disabled' if state['busy'] else 'normal')

    def reference_changed(*_):
        if state['setting_reference']:
            return
        state['verification'] = {}
        state['search'] += 1
        state['searching'] = False
        state['search_cancel'].set()
        state['search_cancel'] = threading.Event()
        state['reference_lines'] = None; state['reference_name'] = ''
        search_button.configure(state='disabled' if state['busy'] else 'normal')

    def auto_search_key():
        return (source_var.get().strip(), title_var.get().strip(), artist_var.get().strip(),
                provider_var.get().strip())

    def schedule_auto_search(*_):
        if state['closed'] or state['busy'] or not state['catalog_matched']:
            return
        if state['auto_search_after']:
            try:
                panel.after_cancel(state['auto_search_after'])
            except tk.TclError:
                pass
        state['auto_search_after'] = panel.after(350, auto_search_if_ready)

    def auto_search_if_ready():
        state['auto_search_after'] = None
        if ASR_MODELS[model_var.get()] == 'firered':
            return
        if state['closed'] or state['busy'] or state['searching'] or not state['catalog_matched']:
            return
        title_value, artist_value = title_var.get().strip(), artist_var.get().strip()
        if not title_value or not artist_value or project_var.get().strip():
            return
        key = auto_search_key()
        if key == state['last_auto_key']:
            return
        state['last_auto_key'] = key
        search_public_lyrics(auto=True)

    def source_changed(*_):
        invalidate_reference()
        state['catalog_matched'] = False
        state['catalog_row'] = None
        state['last_auto_key'] = None
        value = source_var.get().strip()
        if not value:
            song_no_var.set('未匹配歌曲编号'); title_var.set(''); artist_var.set('')
            return
        suggested = Path(value).stem + '_lyrics.mkv'
        if not filename_var.get() or filename_var.get() == state['auto_name']:
            filename_var.set(suggested)
        state['auto_name'] = suggested
        song_no_var.set('未匹配歌曲编号'); title_var.set(''); artist_var.set('')
        if not output_dir_var.get():
            output_dir_var.set(str(Path(value).parent))
        try:
            catalog_source = sheet_var.get().strip() or None
            if catalog_source:
                apply_catalog_rows(read_catalog(catalog_source), value)
            elif not state['catalog_loading']:
                state['catalog_loading'] = True
                status_var.set('正在后台加载内置歌曲总库，请稍候…')
                source_snapshot = value
                def load_default_catalog():
                    try:
                        events.put(('catalog_ready', (source_snapshot, read_catalog(None))))
                    except Exception as exc:
                        events.put(('catalog_load_error', str(exc)))
                threading.Thread(target=load_default_catalog, daemon=True).start()
        except Exception:
            pass
        refresh_destination()

    def choose_source():
        value = filedialog.askopenfilename(parent=panel, title='选择双音轨视频', filetypes=(('视频', '*.mp4 *.mkv *.mov'), ('所有文件', '*.*')))
        if value: source_var.set(value)

    def choose_batch_folder():
        folder = filedialog.askdirectory(parent=panel, title='选择要批量导入的视频文件夹', mustexist=True)
        if not folder:
            return
        try:
            values = collect_video_files(folder)
        except ValueError as exc:
            messagebox.showerror('批量导入失败', str(exc), parent=panel)
            return
        if not values:
            messagebox.showinfo('批量导入视频', '所选文件夹及子文件夹中没有支持的视频文件。', parent=panel)
            return
        queue = state['batch_sources']
        for value in values:
            path = str(value)
            if path not in queue:
                queue.append(path)
        batch_count_var.set(f'批量队列：{len(queue)} 个视频')
        for value in values: set_task_row(value)
        status_var.set(f'已从文件夹导入 {len(values)} 个视频（去重后队列 {len(queue)} 个）；将按歌曲总库自动匹配、搜索歌词并生成编号 MKV。')

    def clear_batch_sources():
        state['batch_sources'].clear()
        batch_count_var.set('批量队列：0 个视频')
        task_tree.delete(*task_tree.get_children())
        state['rows'].clear()
        status_var.set('批量队列已清空。')

    def choose_project():
        value = filedialog.askopenfilename(parent=panel, title='选择歌词工程、LRC 或现成 ASS', filetypes=(('歌词工程 / LRC / ASS', '*.json *.lrc *.txt *.ass'), ('所有文件', '*.*')))
        if value:
            invalidate_reference()
            project_var.set(value)

    def edit_reference_lines():
        """Let the user correct public lyrics without leaving the lyric panel."""
        lines = state['reference_lines']
        if not lines:
            value = project_var.get().strip()
            if value and Path(value).suffix.lower() in ('.lrc', '.txt'):
                try:
                    lines = load_lyric_lines(value)
                except (OSError, ValueError) as exc:
                    messagebox.showerror('无法编辑歌词', str(exc), parent=panel)
                    return
        if not lines:
            messagebox.showinfo('编辑歌词行', '请先自动搜索公共歌词或导入 LRC/TXT。', parent=panel)
            return
        window = tk.Toplevel(panel)
        window.title('编辑歌词行（每行一句）')
        window.geometry('760x560')
        text = ScrolledText(window, wrap='word', font=('Consolas', 11))
        text.pack(fill='both', expand=True, padx=10, pady=10)
        text.insert('1.0', '\n'.join(lines))
        def save():
            try:
                edited = parse_lyric_lines(text.get('1.0', 'end'))
                folder = Path(output_dir_var.get().strip() or Path(source_var.get()).parent)
                folder.mkdir(parents=True, exist_ok=True)
                stem = song_no_var.get().strip() if song_no_var.get().startswith('YN') else Path(source_var.get()).stem
                target = folder / (stem + '_lyrics_manual.lrc')
                index = 2
                while target.exists():
                    target = folder / (stem + f'_lyrics_manual_{index}.lrc')
                    index += 1
                target.write_text('\n'.join(edited) + '\n', encoding='utf-8')
                state['setting_reference'] = True
                try:
                    project_var.set(str(target))
                finally:
                    state['setting_reference'] = False
                state['reference_lines'], state['reference_name'] = edited, target.name
                status_var.set(f'已保存手动校正歌词 {len(edited)} 行：{target}')
                window.destroy()
            except (OSError, ValueError) as exc:
                messagebox.showerror('歌词格式错误', str(exc), parent=window)
        ttk.Button(window, text='保存为 LRC', command=save).pack(side='right', padx=10, pady=(0, 10))

    def search_public_lyrics(auto=False):
        if state['busy'] or state['searching']: return
        title_value, artist_value = title_var.get().strip(), artist_var.get().strip()
        if not title_value or not artist_value:
            if not auto:
                messagebox.showerror('无法搜索', '请先填写歌名和歌手，或导入歌曲数据表。', parent=panel)
            return
        if state['auto_search_after']:
            try:
                panel.after_cancel(state['auto_search_after'])
            except tk.TclError:
                pass
            state['auto_search_after'] = None
        invalidate_reference()
        revision = state['search']
        state['searching'] = True
        state['search_auto'] = auto
        search_cancel = state['search_cancel']
        search_button.configure(state='disabled')
        source_value = source_var.get().strip()
        catalog_row = state.get('catalog_row')
        artist_aliases = (singer_names(catalog_row)[1:] if catalog_row and
                          display_song_name(catalog_row['song_name']) == title_value and
                          catalog_row['singer_name'] == artist_value else [])
        providers = PROVIDERS if provider_var.get().startswith('自动备用') else (provider_var.get(),)
        status_var.set('正在搜索公共歌词…')
        def worker():
            try:
                matches = search_lyrics(title_value, artist_value, artist_aliases=artist_aliases, providers=providers,
                    cancel_event=search_cancel,
                    progress_callback=lambda message: events.put(('search_progress', (revision, message))))
                source_duration = 0.0
                try: source_duration = float(LyricsService(app).probe(source_value)['format'].get('duration') or 0)
                except Exception: pass
                matches.sort(key=lambda row: candidate_rank(row, source_duration))
                row = matches[0]
                lines = parse_lyric_lines(candidate_text(row))
                events.put(('reference', (revision, (lines, row['provider'] + ':' + str(row.get('id', '')), row))))
            except Exception as exc:
                events.put(('reference_error', (revision, str(exc))))
        threading.Thread(target=worker, daemon=True).start()

    def use_public_lyrics(payload):
        lines, name, row = payload
        provider = row['provider']
        state['setting_reference'] = True
        try:
            project_var.set(provider + ' · ' + str(row.get('trackName', '')) + ' / ' + str(row.get('artistName', '')))
        finally:
            state['setting_reference'] = False
        state['reference_lines'], state['reference_name'] = lines, name
        status_var.set(f'已载入 {provider} 歌词行 {len(lines)} 行；平台时间戳将忽略，由原唱音轨重新逐字对齐。')

    def choose_sheet():
        value = filedialog.askopenfilename(parent=panel, title='选择歌曲数据表', filetypes=(('Excel / CSV', '*.xlsx *.xlsm *.csv'), ('所有文件', '*.*')))
        if value:
            sheet_var.set(value)
            update_master_catalog()

    def update_master_catalog():
        source = sheet_var.get().strip()
        if not source:
            messagebox.showerror('无法更新总库', '请先选择 Excel/CSV 数据表。', parent=panel)
            return
        if state['busy'] or state['catalog_updating']:
            return
        state['catalog_updating'] = True
        status_var.set('正在增量更新内置歌曲总库，请等待…')
        update_button.configure(state='disabled')
        def worker():
            try:
                result = update_catalog(source)
                events.put(('catalog_updated', result))
            except Exception as exc:
                events.put(('catalog_update_error', str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def apply_catalog_rows(rows, source_value=''):
        row = match_song(rows, source_value) if source_value else None
        state['catalog_matched'] = bool(row)
        state['catalog_row'] = row
        if row:
            song_no_var.set(row['song_no']); title_var.set(display_song_name(row['song_name'])); artist_var.set(row['singer_name'])
            if source_value:
                filename_var.set(row['song_no'] + '.mkv'); state['auto_name'] = filename_var.get()
            status_var.set('歌曲总库：' + str(len(rows)) + ' 首；当前歌曲：' + row['song_no'])
            schedule_auto_search()
        else:
            song_no_var.set('未匹配歌曲编号'); title_var.set(''); artist_var.set('')
        refresh_destination()

    def load_sheet():
        try:
            rows = read_catalog(sheet_var.get().strip() or None)
            apply_catalog_rows(rows, source_var.get().strip())
        except Exception as exc:
            messagebox.showerror('数据表读取失败', str(exc), parent=panel)

    def catalog_source_changed(*_):
        """Apply a newly selected sheet to the already loaded video.

        Selecting/importing a table used to update the cache in the
        background, but the current source was not rematched afterwards.
        That left ``catalog_matched`` false and therefore suppressed the
        automatic lyric search until the user selected the video again.
        """
        if state['closed'] or state['setting_reference']:
            return
        if source_var.get().strip():
            load_sheet()

    def choose_directory(variable, title):
        current = variable.get().strip()
        value = filedialog.askdirectory(parent=panel, title=title,
                                        initialdir=current if current and Path(current).is_dir() else None,
                                        mustexist=True)
        if value: variable.set(value)

    def options():
        return LyricsOptions(engine=ENGINES[engine_var.get()], runtime_dir=runtime_var.get().strip(),
                             asr_model=ASR_MODELS[model_var.get()],
                             model_dir=models_var.get().strip(), title=title_var.get().strip(), artist=artist_var.get().strip(),
                             asr_language=ASR_LANGUAGES[asr_language_var.get()],
                             vocal_separation=VOCAL_SEPARATION[vocal_separation_var.get()])

    def show_verification():
        report = state['verification']
        if not report and Path(project_var.get()).suffix.lower() == '.json':
            try:
                report = load_project(project_var.get()).lyric_verification
            except (OSError, ValueError):
                pass
        window = tk.Toplevel(panel)
        window.title('歌词识别与核对结果')
        window.geometry('850x620')
        window.rowconfigure(0, weight=1); window.columnconfigure(0, weight=1)
        text = tk.Text(window, wrap='word', padx=12, pady=12)
        text.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(window, orient='vertical', command=text.yview)
        scroll.grid(row=0, column=1, sticky='ns'); text.configure(yscrollcommand=scroll.set)
        text.insert('1.0', verification_text(report)); text.configure(state='disabled')

    def check_models(*_):
        if state['closed']: return
        state['check'] += 1
        revision = state['check']
        opts = options()
        _, _, rows = lyrics_assets(opts)
        model_status_var.set('    '.join(('识别：' if i == 0 else '对齐：') + name + ' · ' + status
                                       for i, (name, status, _) in enumerate(rows)))
        runtime_status_var.set('检查运行库…')
        def worker():
            ready, message = lyrics_runtime_status(opts, app._hidden_process_options())
            events.put(('runtime', (revision, message)))
        threading.Thread(target=worker, daemon=True).start()

    # All settings live in bounded notebook pages. Execution stays visible
    # below them, rather than being pushed off-screen by long model paths.
    style = ttk.Style(panel)
    style.configure('Lyrics.Title.TLabel', font=('Microsoft YaHei UI', 16, 'bold'), foreground='#18344d')
    style.configure('Lyrics.Sub.TLabel', foreground='#63758a')
    style.configure('Lyrics.Treeview', rowheight=28)
    style.configure('Lyrics.Treeview.Heading', font=('Microsoft YaHei UI', 10, 'bold'))
    heading = ttk.Frame(panel)
    heading.grid(row=0, column=0, sticky='ew', pady=(0, 8))
    ttk.Label(heading, text='歌词制作', style='Lyrics.Title.TLabel').pack(side='left')
    ttk.Label(heading, text='原唱识别 · 逐字对齐 · 双音轨 MKV', style='Lyrics.Sub.TLabel').pack(side='left', padx=16)

    actions = ttk.Frame(panel)
    actions.grid(row=1, column=0, sticky='ew', pady=(0, 8))
    start_button = ttk.Button(actions, text='生成歌词 MKV')
    start_button.pack(side='left')
    batch_button = ttk.Button(actions, text='批量生成歌词 MKV')
    batch_button.pack(side='left', padx=8)
    controls.append(batch_button)
    ttk.Button(actions, text='查看完整日志', command=show_log).pack(side='right')
    batch_count_var = tk.StringVar(value='批量队列：0 个视频')
    ttk.Label(actions, textvariable=batch_count_var, style='Lyrics.Sub.TLabel').pack(side='left', padx=8)

    config = ttk.Notebook(panel)
    config.grid(row=2, column=0, sticky='ew', pady=(0, 10))
    input_frame = ttk.Frame(config, padding=10)
    model_frame = ttk.Frame(config, padding=10)
    song_frame = ttk.Frame(config, padding=10)
    config.add(input_frame, text='  视频与输出  ')
    config.add(model_frame, text='  模型与运行库  ')
    config.add(song_frame, text='  歌曲与识别设置  ')
    for frame in (input_frame, model_frame, song_frame):
        frame.columnconfigure(1, weight=1)

    def add_entry(frame, row, label, variable, name, command=None, button_text='浏览'):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', pady=4)
        entry = ttk.Entry(frame, name=name, textvariable=variable, width=25)
        entry.grid(row=row, column=1, sticky='ew', padx=(10, 8), pady=4)
        controls.append(entry)
        if command:
            button = ttk.Button(frame, text=button_text, command=command)
            button.grid(row=row, column=2, sticky='ew', pady=4)
            controls.append(button)

    add_entry(input_frame, 0, '单个视频', source_var, 'source', choose_source)
    add_entry(input_frame, 1, '歌曲更新表', sheet_var, 'sheet', choose_sheet, '导入更新表')
    add_entry(input_frame, 2, '歌词 / 工程', project_var, 'reference', choose_project)
    add_entry(input_frame, 3, '输出文件夹', output_dir_var, 'output',
              lambda: choose_directory(output_dir_var, '选择歌词输出文件夹'), '选择文件夹')
    add_entry(input_frame, 4, '单曲输出名称', filename_var, 'filename')
    tools = ttk.Frame(input_frame)
    tools.grid(row=5, column=0, columnspan=3, sticky='ew', pady=(6, 0))
    batch_add_button = ttk.Button(tools, text='选择视频文件夹', command=choose_batch_folder)
    batch_add_button.pack(side='left')
    batch_clear_button = ttk.Button(tools, text='清空队列', command=clear_batch_sources)
    batch_clear_button.pack(side='left', padx=6)
    overwrite = ttk.Checkbutton(tools, text='覆盖已有结果', variable=overwrite_var)
    overwrite.pack(side='right')
    controls.extend((batch_add_button, batch_clear_button, overwrite))
    ttk.Label(input_frame, textvariable=destination_var, wraplength=740, style='Lyrics.Sub.TLabel').grid(
        row=6, column=0, columnspan=3, sticky='w', pady=(4, 0))

    add_entry(model_frame, 0, '模型目录', models_var, 'models',
              lambda: choose_directory(models_var, '选择模型目录'), '选择文件夹')
    add_entry(model_frame, 1, '运行库目录', runtime_var, 'runtime',
              lambda: choose_directory(runtime_var, '选择运行库目录'), '选择文件夹')
    ttk.Label(model_frame, textvariable=model_status_var, wraplength=740).grid(row=2, column=0, columnspan=3, sticky='w', pady=10)
    ttk.Label(model_frame, textvariable=runtime_status_var, wraplength=740, style='Lyrics.Sub.TLabel').grid(row=3, column=0, columnspan=3, sticky='w')
    check_button = ttk.Button(model_frame, text='检查模型 / 运行库', command=check_models)
    check_button.grid(row=4, column=0, columnspan=3, sticky='w', pady=10)
    controls.append(check_button)

    add_entry(song_frame, 0, '歌名', title_var, 'title')
    add_entry(song_frame, 1, '歌手', artist_var, 'artist')
    choices = (
        ('识别模型', model_var, tuple(ASR_MODELS)),
        ('识别语言', asr_language_var, tuple(ASR_LANGUAGES)),
        ('运算设备', engine_var, tuple(ENGINES)),
        ('识别前去伴奏', vocal_separation_var, tuple(VOCAL_SEPARATION)),
        ('歌词来源', provider_var, (provider_var.get(),) + PROVIDERS),
    )
    for row, (label, variable, values) in enumerate(choices, 2):
        ttk.Label(song_frame, text=label).grid(row=row, column=0, sticky='w', pady=4)
        choice = ttk.Combobox(song_frame, textvariable=variable, values=values, state='readonly', width=25)
        choice.grid(row=row, column=1, sticky='ew', padx=(10, 8), pady=4)
        controls.append(choice)
    song_actions = ttk.Frame(song_frame)
    song_actions.grid(row=7, column=0, columnspan=3, sticky='ew', pady=(8, 0))
    search_button = ttk.Button(song_actions, text='搜索公共歌词', command=search_public_lyrics)
    search_button.pack(side='left')
    edit_button = ttk.Button(song_actions, text='编辑歌词行', command=edit_reference_lines)
    edit_button.pack(side='left', padx=6)
    report_button = ttk.Button(song_actions, text='歌词核对结果', command=show_verification)
    report_button.pack(side='left')
    update_button = ttk.Button(song_actions, text='增量更新总库', command=update_master_catalog)
    update_button.pack(side='right')
    controls.extend((search_button, edit_button, report_button, update_button))
    ttk.Label(song_frame, textvariable=song_no_var, style='Lyrics.Sub.TLabel').grid(row=0, column=2, sticky='w')

    monitor = ttk.LabelFrame(panel, text='执行详情', padding=10)
    monitor.grid(row=3, column=0, sticky='nsew')
    monitor.columnconfigure(1, weight=1)
    monitor.rowconfigure(4, weight=1)
    ttk.Label(monitor, textvariable=current_var, font=('Microsoft YaHei UI', 10, 'bold')).grid(row=0, column=0, columnspan=2, sticky='w')
    ttk.Label(monitor, textvariable=elapsed_var, style='Lyrics.Sub.TLabel').grid(row=0, column=2, sticky='e')
    ttk.Label(monitor, text='整体进度').grid(row=1, column=0, sticky='w', pady=4)
    progress = ttk.Progressbar(monitor, maximum=100)
    progress.grid(row=1, column=1, sticky='ew', padx=8)
    ttk.Label(monitor, textvariable=total_percent_var, width=8, anchor='e').grid(row=1, column=2)
    ttk.Label(monitor, text='本首进度').grid(row=2, column=0, sticky='w')
    song_progress = ttk.Progressbar(monitor, maximum=100)
    song_progress.grid(row=2, column=1, sticky='ew', padx=8)
    ttk.Label(monitor, textvariable=song_percent_var, width=8, anchor='e').grid(row=2, column=2)
    ttk.Label(monitor, textvariable=stage_var, wraplength=650).grid(row=3, column=0, columnspan=2, sticky='w', pady=6)
    ttk.Label(monitor, textvariable=count_var, style='Lyrics.Sub.TLabel').grid(row=3, column=2, sticky='e')
    views = ttk.Notebook(monitor)
    views.grid(row=4, column=0, columnspan=3, sticky='nsew')
    queue_view = ttk.Frame(views)
    log_view = ttk.Frame(views)
    views.add(queue_view, text='  逐首任务状态  ')
    views.add(log_view, text='  实时详细日志  ')
    queue_view.columnconfigure(0, weight=1)
    queue_view.rowconfigure(0, weight=1)
    task_tree = ttk.Treeview(queue_view, columns=('source', 'song', 'stage', 'percent', 'output'), show='headings', height=6, style='Lyrics.Treeview')
    for key, label, width in (('source', '视频文件', 160), ('song', '歌名 / 歌手', 175),
                              ('stage', '当前步骤 / 结果', 255), ('percent', '进度', 70), ('output', '输出文件', 175)):
        task_tree.heading(key, text=label)
        task_tree.column(key, width=width, minwidth=50, stretch=key != 'percent')
    task_tree.grid(row=0, column=0, sticky='nsew')
    scroll = ttk.Scrollbar(queue_view, command=task_tree.yview)
    scroll.grid(row=0, column=1, sticky='ns')
    xscroll = ttk.Scrollbar(queue_view, orient='horizontal', command=task_tree.xview)
    xscroll.grid(row=1, column=0, sticky='ew')
    task_tree.configure(yscrollcommand=scroll.set, xscrollcommand=xscroll.set)
    for tag, color in (('success', '#157347'), ('error', '#b42318'), ('muted', '#667085'), ('active', '#175cd3')):
        task_tree.tag_configure(tag, foreground=color)
    detail = ScrolledText(log_view, height=7, wrap='word', state='disabled', font=('Consolas', 10),
                          background='#f7f9fc', foreground='#263548', relief='flat', padx=10, pady=8)
    detail.pack(fill='both', expand=True)
    ttk.Label(panel, textvariable=status_var, wraplength=850, style='Lyrics.Sub.TLabel').grid(row=4, column=0, sticky='ew', pady=(8, 0))
    ttk.Label(panel, textvariable=log_status_var, wraplength=850, style='Lyrics.Sub.TLabel').grid(row=5, column=0, sticky='ew', pady=(2, 0))

    def set_busy(value):
        state['busy'] = value
        for widget in controls:
            widget.configure(state='disabled' if value else ('readonly' if isinstance(widget, ttk.Combobox) else 'normal'))
        start_button.configure(text='停止生成' if value else '生成歌词 MKV', state='normal')
        update_button.configure(state='disabled' if value or state['catalog_updating'] else 'normal')
        refresh_destination()

    def start():
        if state['busy']:
            cancel.set()
            start_button.configure(text='正在停止…', state='disabled')
            return
        try:
            if state['searching']:
                raise ValueError('正在搜索歌词，请等待搜索完成')
            app.require_registration()
            source = source_var.get().strip()
            if not source or not Path(source).is_file(): raise ValueError('请选择有效的双音轨视频')
            requested_name = filename_var.get()
            overwrite = overwrite_var.get()
            target = next_lyrics_target(source, output_dir_var.get().strip(), requested_name, overwrite=overwrite)
            if target.name != requested_name.strip():
                filename_var.set(target.name)
                refresh_destination()
                status_var.set('输出文件已自动顺延为：' + target.name)
            opts = options(); opts.validate()
            extra = project_var.get().strip()
            ass = extra if extra and Path(extra).suffix.lower() == '.ass' else None
            reference_lines = state['reference_lines'] or (load_lyric_lines(extra) if extra and Path(extra).suffix.lower() in ('.lrc', '.txt') else None)
            project = load_project(extra) if extra and not ass and not reference_lines else None
            if opts.asr_model == 'qwen' and not ass and not project and not reference_lines:
                raise ValueError('请先导入 LRC/TXT 歌词行或搜索公共歌词，再生成逐行字幕')
            existing = [target] if ass else [target, target.with_suffix('.ass'), target.with_suffix('.lyrics.json')]
            if any(path.exists() for path in existing):
                if not overwrite: raise FileExistsError('已有结果，请更改输出文件名，或选择“覆盖已有结果”')
                if not messagebox.askyesno('覆盖已有结果', '替换此文件名的 MKV / ASS / 歌词工程？', parent=panel): return
            task_log = LyricsTaskLog(target.with_suffix('.lyrics.log'), observer=observe_log)
            state['log_path'] = task_log.path
            log_status_var.set('完整日志：' + str(task_log.path))
            task_log.write('任务参数', f'输入：{source}\n输出：{target}\n歌曲：{title_var.get()} / {artist_var.get()}\n模型目录：{opts.model_dir}\n运行库目录：{opts.runtime_dir}\n引擎：{opts.engine}\n语言：{opts.asr_language}')
        except Exception as exc:
            messagebox.showerror('无法开始', str(exc), parent=panel)
            return
        cancel.clear(); set_busy(True); progress['value'] = 0
        begin_run([source])
        state['active_source'] = str(source)
        state['task_started'] = time.monotonic()
        current_var.set('当前歌曲：' + (opts.title or Path(source).name))
        set_task_row(source, '准备', output=str(target))
        status_var.set('正在处理…')
        def worker():
            try:
                service = LyricsService(app, task_log=task_log)
                current = project
                if not ass:
                    current = service.recognize(source, opts, project=current, reference_lines=reference_lines,
                                                reference_name=state['reference_name'] or (Path(extra).name if reference_lines else ''), cancel_event=cancel,
                                                progress_callback=lambda f, m: events.put(('progress', (f * 80, m))))
                events.put(('verification', current.lyric_verification if current and not ass else {}))
                service.export(source, target, project=current, ass_path=ass, options=opts,
                               overwrite=overwrite, cancel_event=cancel,
                               progress_callback=lambda f, m: events.put(('progress', (80 + f * 20, m))))
                events.put(('done', '完成：' + str(target) + ('；' + verification_summary(current.lyric_verification) if current and not ass else '')))
            except Exception as exc:
                task_log.exception('任务失败（完整 traceback）')
                lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
                summary = lines[-1][:350] if lines else type(exc).__name__
                events.put(('done', ('已停止' if cancel.is_set() else '失败：' + summary)
                            + '；点击“查看完整日志”。'))
        threading.Thread(target=worker, daemon=True).start()

    def start_batch():
        if state['busy']:
            cancel.set()
            batch_button.configure(text='正在停止…', state='disabled')
            return
        try:
            if state['searching']:
                raise ValueError('正在搜索单曲歌词，请等待搜索完成')
            app.require_registration()
            sources = [Path(value).resolve() for value in state['batch_sources']
                       if Path(value).is_file() and Path(value).suffix.casefold() in VIDEO_SUFFIXES]
            if not sources:
                raise ValueError('请先点击“选择视频文件夹”导入双音轨视频')
            rows = read_catalog(sheet_var.get().strip() or None)
            jobs = []
            unmatched = []
            for source in sources:
                row = match_song(rows, source.name)
                if row is None:
                    unmatched.append(source)
                    continue
                target = next_lyrics_target(source, output_dir_var.get().strip(), row['song_no'] + '.mkv', overwrite=overwrite_var.get())
                jobs.append((source, row, target))
            if not jobs:
                names = '、'.join(path.name for path in unmatched[:5])
                raise ValueError('歌曲总库无法匹配批量队列中的视频：' + names)
            if overwrite_var.get() and any(target.exists() for _, _, target in jobs):
                if not messagebox.askyesno('覆盖已有结果', f'批量任务中有 {sum(target.exists() for _, _, target in jobs)} 个已有结果，继续覆盖？', parent=panel):
                    return
            base = options(); base.validate()
        except Exception as exc:
            messagebox.showerror('无法开始批量歌词', str(exc), parent=panel)
            return
        # Capture Tk values on the UI thread, before starting the worker.
        providers = PROVIDERS if provider_var.get().startswith('自动备用') else (provider_var.get(),)
        overwrite_batch = overwrite_var.get()
        cancel.clear(); set_busy(True); progress['value'] = 0
        begin_run(sources)
        for source, row, target in jobs:
            set_task_row(source, output=str(target), song=display_song_name(row['song_name']) + ' / ' + row['singer_name'])
        skipped_count = len(unmatched)
        status_var.set(f'批量任务开始：{len(jobs)} 个视频；自动搜索公共歌词…' +
                       (f' 已跳过 {skipped_count} 个未匹配文件。' if skipped_count else ''))

        def worker():
            completed = 0
            failed = 0
            for skipped in unmatched:
                events.put(('task_result', (str(skipped), '跳过', '歌曲总库未匹配')))
            for index, (source, row, target) in enumerate(jobs, 1):
                if cancel.is_set():
                    break
                title_value = display_song_name(row['song_name'])
                artist_value = row['singer_name']
                task_log = LyricsTaskLog(target.with_suffix('.lyrics.log'), observer=observe_log)
                service = LyricsService(app, task_log=task_log)
                events.put(('task_start', (str(source), f'[{index}/{len(jobs)}] {title_value} / {artist_value}', str(task_log.path))))
                def task_progress(fraction, message):
                    events.put(('task_progress', (str(source), (index - 1 + fraction) / len(jobs) * 100,
                                                  fraction * 100, message)))
                try:
                    task_log.write('批量任务参数', f'输入：{source}\n输出：{target}\n歌曲：{title_value} / {artist_value}')
                    duration = float(service.probe(source)['format'].get('duration') or 0)
                    reference_lines, reference_name = None, ''
                    if base.asr_model == 'qwen':
                        task_progress(0, '搜索歌词：' + title_value)
                        matches = search_lyrics(title_value, artist_value, artist_aliases=singer_names(row)[1:],
                                                providers=providers, cancel_event=cancel,
                                                progress_callback=lambda message: task_log.write('歌词搜索', message))
                        matches.sort(key=lambda item: candidate_rank(item, duration))
                        selected = matches[0]
                        reference_lines = parse_lyric_lines(candidate_text(selected))
                        reference_name = selected['provider'] + ':' + str(selected.get('id', ''))
                        task_log.write('歌词来源', f'{reference_name} · {len(reference_lines)} 行 · 视频 {duration:.2f} 秒')
                    opts = replace(base, title=title_value, artist=artist_value)
                    current = service.recognize(source, opts, reference_lines=reference_lines,
                        reference_name=reference_name, cancel_event=cancel,
                        progress_callback=lambda fraction, message: task_progress(fraction * .8, message))
                    events.put(('verification', current.lyric_verification))
                    service.export(source, target, project=current, options=opts, overwrite=overwrite_batch, cancel_event=cancel,
                        progress_callback=lambda fraction, message: task_progress(.8 + fraction * .2, message))
                    completed += 1
                    task_log.write('批量任务完成', str(target))
                    events.put(('task_result', (str(source), '完成', str(target))))
                except Exception as exc:
                    failed += 1
                    task_log.exception('批量任务失败')
                    events.put(('task_result', (str(source), '已停止' if cancel.is_set() else '失败', str(exc)[-700:])))
            events.put(('batch_done', (completed, failed, skipped_count, cancel.is_set())))
        threading.Thread(target=worker, daemon=True).start()

    def poll():
        if state['closed']: return
        try:
            for _ in range(100):
                kind, payload = events.get_nowait()
                if kind == 'detail':
                    stage, text, path = payload
                    state['log_path'] = Path(path)
                    log_status_var.set('完整日志：' + path)
                    append_detail(f'[{datetime.now():%H:%M:%S}] {stage}\n{text}')
                    if stage == '模型 / 子进程实时输出' and state['active_source']:
                        for line in text.splitlines():
                            if line.startswith(('Qwen 识别片段', 'FireRed 片段', '加载', '逐字对齐开始', 'CTC 声学', '识别模型')):
                                stage_var.set('当前步骤：' + line)
                                set_task_row(state['active_source'], line, f'{float(song_progress["value"]):.1f}%')
                elif kind == 'task_start':
                    source, name, path = payload
                    state['active_source'] = source
                    state['task_started'] = time.monotonic()
                    state['log_path'] = Path(path)
                    current_var.set('当前歌曲：' + name)
                    song_progress['value'] = 0
                    song_percent_var.set('0%')
                    stage_var.set('当前步骤：准备')
                    log_status_var.set('完整日志：' + path)
                elif kind == 'task_progress':
                    source, total, percent, message = payload
                    show_task_progress(source, total, percent, message)
                    status_var.set(message)
                elif kind == 'task_result':
                    source, result, message = payload
                    set_task_row(source, result, '100%' if result == '完成' else '0%' if result == '跳过' else f'{float(song_progress["value"]):.1f}%')
                    counts = list(state['run_counts'])
                    if result in ('完成', '失败', '跳过'):
                        counts[('完成', '失败', '跳过').index(result)] += 1
                    state['run_counts'] = tuple(counts)
                    count_var.set(f'完成 {counts[0]} · 失败 {counts[1]} · 跳过 {counts[2]}')
                    append_detail(f'[{datetime.now():%H:%M:%S}] {Path(source).name} · {result}\n{message}')
                elif kind == 'runtime':
                    revision, message = payload
                    if revision == state['check']: runtime_status_var.set(message)
                elif kind in ('reference', 'reference_error', 'search_progress'):
                    revision, value = payload
                    if revision != state['search']:
                        continue
                    if kind == 'search_progress':
                        status_var.set(value)
                        append_detail(f'[{datetime.now():%H:%M:%S}] 歌词搜索 · {value}')
                    else:
                        state['searching'] = False
                        search_button.configure(state='disabled' if state['busy'] else 'normal')
                        if kind == 'reference':
                            use_public_lyrics(value)
                        else:
                            status_var.set(('自动搜索歌词失败，可手动导入 LRC/TXT 或点击搜索重试：'
                                           if state['search_auto'] else '公共歌词搜索失败：') + value)
                elif kind == 'progress':
                    progress['value'] = payload[0]; status_var.set(payload[1])
                    show_task_progress(state['active_source'], payload[0], payload[0], payload[1])
                elif kind == 'verification':
                    state['verification'] = payload
                elif kind == 'catalog_updated':
                    state['catalog_updating'] = False
                    update_button.configure(state='normal' if not state['busy'] else 'disabled')
                    load_sheet()
                    status_var.set('总库已更新：新增 {added} 首，修改 {changed} 首，共 {total} 首；已刷新当前歌曲匹配'.format(**payload))
                elif kind == 'catalog_update_error':
                    state['catalog_updating'] = False
                    update_button.configure(state='normal' if not state['busy'] else 'disabled')
                    status_var.set('总库更新失败：' + str(payload))
                elif kind == 'catalog_ready':
                    source, rows = payload
                    state['catalog_loading'] = False
                    if (source == source_var.get().strip() and not sheet_var.get().strip()
                            and not title_var.get().strip() and not artist_var.get().strip()):
                        apply_catalog_rows(rows, source)
                elif kind == 'catalog_load_error':
                    state['catalog_loading'] = False
                    status_var.set('内置歌曲总库加载失败：' + str(payload))
                elif kind == 'done':
                    set_busy(False); status_var.set(payload)
                    result = '完成' if payload.startswith('完成') else '已停止' if cancel.is_set() else '失败'
                    set_task_row(state['active_source'], result, '100%' if result == '完成' else song_percent_var.get())
                    count_var.set(f'完成 {int(result == "完成")} · 失败 {int(result == "失败")} · 跳过 0')
                    stage_var.set('当前步骤：' + result)
                    append_detail(payload)
                elif kind == 'batch_done':
                    set_busy(False)
                    completed, failed, skipped, stopped = payload
                    batch_button.configure(text='批量生成歌词 MKV')
                    status_var.set(f'{"已停止" if stopped else "批量处理结束"} · 成功 {completed} / 失败 {failed} / 跳过 {skipped}')
                    stage_var.set('当前步骤：' + ('已停止' if stopped else '批量处理结束'))
                    for key, item in state['rows'].items():
                        if task_tree.item(item, 'values')[2] == '等待':
                            set_task_row(key, '已停止', '0%')
                    append_detail(status_var.get())
        except Empty:
            pass
        if state['started_at'] is not None and state['busy']:
            elapsed = int(time.monotonic() - state['started_at'])
            current = int(time.monotonic() - state['task_started']) if state['task_started'] else 0
            elapsed_var.set(f'总耗时 {elapsed // 60:02d}:{elapsed % 60:02d} · 本首 {current // 60:02d}:{current % 60:02d}')
        state['after'] = panel.after(100, poll)

    def suspend(): panel.grid_remove()
    def shutdown():
        state['closed'] = True; cancel.set(); state['search_cancel'].set()
        if state['auto_search_after']:
            try:
                panel.after_cancel(state['auto_search_after'])
            except tk.TclError:
                pass
        if state['after']: panel.after_cancel(state['after'])
    def start_or_batch():
        # A folder import intentionally leaves the single-video field empty.
        # The main action must still start the queued batch; otherwise users
        # receive the single-file validation error shown in older builds.
        if state['batch_sources'] and not source_var.get().strip():
            start_batch()
        else:
            start()

    start_button.configure(command=start_or_batch)
    batch_button.configure(command=start_batch)
    source_var.trace_add('write', source_changed)
    sheet_var.trace_add('write', catalog_source_changed)
    project_var.trace_add('write', reference_changed)
    def song_fields_changed(*_):
        invalidate_reference()
        schedule_auto_search()

    title_var.trace_add('write', song_fields_changed)
    artist_var.trace_add('write', song_fields_changed)
    provider_var.trace_add('write', song_fields_changed)
    output_dir_var.trace_add('write', refresh_destination)
    filename_var.trace_add('write', refresh_destination)
    overwrite_var.trace_add('write', refresh_destination)
    asr_language_var.trace_add('write', check_models)
    def model_changed(*_):
        if ASR_MODELS[model_var.get()] == 'firered' and ASR_LANGUAGES[asr_language_var.get()] not in ('auto','zh','yue','en'):
            asr_language_var.set(next(k for k,v in ASR_LANGUAGES.items() if v=='auto'))
        check_models()
    model_var.trace_add('write', model_changed)
    models_var.trace_add('write', check_models)
    source_changed(); refresh_destination(); check_models(); poll()
    return LyricsPanel(panel, lambda: state['busy'], suspend, shutdown)
