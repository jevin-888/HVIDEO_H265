# RK3566 H.265 转码工具

当前版本：**1.7.1**。主窗口标题、首页、命令行 `--version`、EXE 文件属性及构建清单使用同一版本号。

1.7.1 修复 FireRed 末尾短片段 CTC 帧不足导致整首任务失败的问题：有限扩大上下文重试，仍无原生时间时跳过该片段并保留已完成歌词；过滤 `<unk>` 和相邻的单字母解码噪声，避免它们进入 ASS。

1.7.0 修复 FireRed 分段交界丢失共享词时整首任务失败的问题：按核心边界保留原生时间并丢弃冲突上下文，继续生成 ASS；输入视频存在非零或不一致音画起点时保留源时间轴并记录警告，继续进行严格的 MKV 流校验。

1.6.99 优化 FireRed 歌曲识别：8–12 秒核心窗口、左右各 2 秒上下文；保留 beam=3 和全精度。标点模型按预测概率选择较短句界（预算 18，英文半权重），完整中英文短语辅助分行，逐字时间不因排版改变。重叠拼接保留模型已提供的英文空格；仍然保留原始 JSON，不按歌曲名替换错字、不猜测粘连英文单词的时间。旧结果须重新识别才会应用新策略。

空识别片段在音频能量足够时使用两个重叠短窗口有限重试，日志保留初次及重试原始结果。纯前奏也可能触发，因此 CPU 处理可能较慢；此策略不能保证所有歌曲无漏字、错字或时间偏差。

1.6.98 在所有模块共用的 ASS 导出入口去掉每行首个歌词单词前的空格，保留句内空格、模型原文与时间码。

1.6.81 优化批量队列：队列默认显示更多视频，提供独立的上下和水平滚动条，显示已添加数量，鼠标滚轮停留在队列上时只滚动队列；切换视频时自动保持当前行可见。预览画面支持空格键播放/暂停，编辑时间和路径输入框时空格仍可正常输入。

伴奏模块新增 BS-RoFormer-Viperx-1297 高质量模型选项。模型使用独立 lyrics-runtime 推理，权重放在 models\model_bs_roformer_ep_317_sdr_12.9755.ckpt，不会嵌入主 EXE；GTX 1070 8GB 建议选择 GPU、单任务运行。MDX Inst HQ 5 仍作为快速模式保留。BS-RoFormer 需要额外约 639MB 权重，CPU 模式会非常慢，建议先处理短片试听。

1.6.80 将“画修复区域”和“画黑色遮罩”设为持续的绘制工具。点击“画黑色遮罩”后可连续画多个黑色遮罩，确认、选中已有修复框或清除选区不会自动切回修复；上方文字和按下的按钮持续提示当前绘制类型。下方下拉框只修改已选中的矩形，不改变上方绘制工具；未选中矩形时设置下一个框。两类区域仍可同时添加、分别定时、一起导出。

修复确认选区后丢失列表选中状态、随后切换类型可能未保存的问题。切换已有矩形类型立即写入配置并要求重新确认；切换视频恢复选区时同步显示其实际类型和时间。遮罩时间内没有视频帧时导出直接提示；性能日志新增坐标、秒数、实际帧范围与不透明黑色配置。

黑色遮罩编辑时显示半透明填充、高对比边框及四角标记，当前选中或正在绘制的遮罩还显示原视频像素尺寸，便于核对范围。预览处理结果和实际导出仍为完全不透明的纯黑覆盖。

1.6.78 修复定时去水印将相邻参考帧中的同位置水印重新复制回选区的问题；参考帧同步遮住选区。羽化边缘改为连续过渡，避免矩形边界透明度跳变。使用 BY2《爱丫爱丫》原视频片段完成真实 STTN / CPU 导出验证，右上角图标及文字已去除；复杂背景仍可能有 AI 重建纹理，建议先预览。旧结果请从原视频重新处理。

视频去水印窗口右侧“3 保存”新增“视频编码”：可选择 H.264 或 H.265，默认 H.265，同一批次使用所选编码。“AI 引擎”的自动 / CPU / GPU 选择同时决定编码设备；自动尝试对应硬件编码，无法使用时回退该格式的 CPU 编码。H.264 通常更适合优先速度的 CPU 导出；输出均为 MP4 并保留音轨。

1.6.76 修复去水印羽化将原始文字混回选区的问题：选区内部完全使用修复结果，仅向外羽化衔接背景。旧输出需要从原视频重新处理；AI 重建背景仍可能存在涂抹感，建议先预览确认。

视频去水印支持“批量添加”，点击队列中的视频可分别确认选区；同画幅可复用并按分辨率缩放，单个文件失败继续后续文件。切换到“矩形”后可连续框选多个区域，在列表中逐一选择，设置“AI 修复”或“纯黑遮罩”以及开始/结束秒数，点击“应用设置”，最后点击“确认选区”。结束留空表示到片尾，时间包含开始、不包含结束。纯黑遮罩用于盖住黑边文字，不羽化、不调用 AI；可与 AI 修复矩形混用。高级设置中的跳过片头仅约束 AI 修复，遮罩按自己的时间生效。选区在当前窗口会话中保存；更换类型或时间后须重新确认。

本次增量程序：`dist\1.6.80\hvideo-h265-1.6.80.exe`，本机可直接使用 `dist\hvideo-h265-1.6.80.exe`。更新到已有完整发布目录时，保留原有 `lyrics-runtime`、`models` 和许可证。

2026-10-14 构建环境：使用专用 `D:\dev\environment\python-h265\Scripts\python.exe`，关闭全局安装包继承；固定包清单为 `D:\dev\environment\python-h265-requirements.lock.txt`。公共入口 `Build-Python.ps1 -Project h265` 默认构建增量EXE，需保留现有 `lyrics-runtime`、`models` 和许可证；显式 `-FullRelease` 才复制完整发布资源。模型导出脚本另需匹配的PyTorch/ONNX环境，不属于主程序打包依赖；不要为运行导出脚本重新开启全局包继承。验证记录见 `D:\HVIDEO\records\20261014-dependency-normalization\CHANGE_RECORD.md`。

1.6.29 将歌词设置分为三个页面，执行区显示逐首状态、各阶段进度、耗时与实时模型日志。跳过、失败、完成分别统计。印尼语 CTC 使用真实卷积帧时钟，并按独立 Qwen 音频片段约束单词位置；行间允许间奏背景，减少词尾跨间奏错位。CTC 原始峰值与唱声持续时间分开记录，空白用 ASS 暂停标签表达，不把长空白作为持续高亮。新结果仍需试听核对，结构校验不能保证每字准确；旧字幕需要重新生成。

歌词生成会在输出目录保留同名 `.lyrics.log` 完整日志，例如 `60000581.lyrics.log`。日志包含所有进度、FFmpeg/Qwen 子进程的完整 stdout/stderr、请求参数和完整 Python traceback；GUI 的“查看完整日志”可以实时打开。若输出目录不可写，会退回 `%LOCALAPPDATA%\Hvideo-H265\logs`。

1.6.17 新增内置歌曲总库索引（343,650 首）和“增量更新总库”。首次发布后歌词窗口直接从压缩索引匹配编号、歌名和歌手；选择新的 Excel/CSV 后点击增量更新，只把新增和修改记录写入本机用户缓存，避免每次重新解析总表。

更新表必须包含 `song_no`（歌曲编号）、`song_name`（歌名）、`singer_name`（歌手）三列，也支持对应中文列名。相同编号更新歌名和歌手，新编号追加；表中未出现的编号保留。导入更新表会自动后台合并，并显示新增、修改、总计；仅第一次解析这张更新表。更新后的完整索引保存在 `%LOCALAPPDATA%\Hvideo-H265\song_catalog.json.gz`，更换主程序不会丢失。迁移已更新的总库到其他机器时，还需复制该缓存到目标用户的相同位置。

1.6.19 在“歌词核对结果”中列出每行起止、每字 CTC 原始识别峰、实际滚动终点、低置信度和行末阈值敏感范围。新工程将滚动终点明确保存；分离人声中连续低能量停顿会停止前一个字的滚动，不再一直扫到下一字。模型起点保留。行末仍是声学估计，所有行默认未经逐字试听确认，不能把结构检查、文本相似度或模型一致当成精度保证。人工校正工程可设 `timing="reviewed-unit"`，ASS 会保留逐字结束时间，不再强行拉到下一字起点。

中文对齐使用 MMS 中文 CTC，需 `models\lyrics\mms-1b-all\adapter.cmn-script_simplified.safetensors`（31.67 MB）。Qwen 1.7B 用于独立识别核对歌词。粤语 Qwen 返回零时长会报错，不会凭空补 10 毫秒滚动时间。

歌词识别默认会先用伴奏分离模型处理原唱音轨，再把人声残留送入 ASR/对齐模型；这只影响临时识别音频，不会修改输出视频的原唱音轨。界面“识别前去伴奏”可选自动、始终开启或关闭；开启时模型缺失会明确报错，关闭后适合使用已经分离好的人声。

如果歌词窗口出现 `Module use of python314.dll conflicts with this version`，说明使用的是旧版主程序。关闭程序后替换为 1.6.18 EXE；Python 3.12 歌词运行库和模型无需更换。

### 增量更新

歌词运行库和原有模型约 12 GB，版本更新时不需要重复复制。关闭旧程序后，把 `hvideo-h265-1.6.29-incremental.zip` 解压到已有完整发布目录，保留 `lyrics-runtime`、`models`、`tools` 和 `licenses`。首次使用 1.6.15 多语言对齐，还需将约 5.97 GB 的 `hvideo-h265-1.6.15-multilingual-models.zip` 解压到同一目录，补充 `models\lyrics\Qwen3-ForcedAligner-0.6B` 和 `models\lyrics\mms-1b-all`。1.6.18 增量包另外带有 31.67 MB 的中文 CTC `adapter.cmn-script_simplified.safetensors`，解压时保持包内 `models\lyrics\mms-1b-all` 路径。模型文件未变化时，以后仍只更新增量程序包。

歌词界面需导入 `.lrc` / `.txt` 作为参考行，也可点击“搜索公共歌词”从 LRCLIB、网易云、QQ音乐、酷狗和 Lyrics.ovh 自动备用获取歌词，或使用已有歌词工程 / ASS。参考文件中的时间戳会被忽略；程序重新读取音轨 1，按所选语言的对齐模型生成逐字或逐词时间戳，再输出 ASS 逐字高亮。

“识别语言”包含 Qwen3-ASR 支持的 30 种语言及自动检测。识别与对齐是两个步骤：先用 Qwen 独立识别核对参考歌词，不把参考文本放进提示词，再根据语言对齐。中文用 MMS 中文 CTC，粤语用 Qwen3-ForcedAligner 逐字对齐；印尼语保留原有印尼语 CTC；英语、日语、韩语、泰语、越南语等其余 27 种语言用 MMS-1B 对应适配器生成实际字符时间戳，再按参考歌词行和空格重建单词。不会把整个单词时间均分成字母时间。自动检测根据 Qwen 返回的语言选择对齐器，混合/未知语种要求手动选择。Qwen 长歌曲按独立识别窗口匹配文字锚点；MMS 按 20 秒窗口提取 CTC，并保留模型的卷积帧时钟。歌词语种、字典或时间轴不匹配时拒绝导出。MMS 权重来自 `facebook/mms-1b-all`，许可证为 CC-BY-NC 4.0，限非商业使用。

这是一个适用于 Windows 10/11 的图形化转码工具。发布包中的 `hvideo-h265-1.6.3.exe` 不需要安装 Python，双击后直接显示操作界面。格式转换会将视频编码转为 HEVC（H.265），同时保留原封装格式和扩展名：MKV 输入输出 MKV，MP4 输入输出 MP4。默认使用 **Main、8-bit、4:2:0**；MP4/MOV/M4V 写入 `hvc1` 标记。默认复制原音轨，MP4/MOV/M4V 中不兼容的音轨会转 AAC。

## 移除字幕轨道（1.6.11 新增）

首页选择“移除字幕轨道” → 添加文件/目录 → 选择输出目录和移除范围 → 点击“开始移除”。默认仅删除 ASS/SSA 软字幕，也可选择“全部软字幕”；画面中的硬字幕保持原样。视频和全部音频码流直接复制，保留原封装格式、元数据和章节，不需要 GPU 或歌词模型。默认另存为 `<原名>_nosub.<原扩展名>`，输出重名自动顺延 `_1`、`_2`；源文件不覆盖。扫描目录时跳过名称中带 `_nosub` 的结果。独立 `.ass` 和 `.lyrics.json` 文件保留。

```powershell
.\hvideo-h265-1.6.11.exe remove-subtitles D:\MV -r -o D:\MV\nosub
.\hvideo-h265-1.6.11.exe remove-subtitles input.mkv --all
```

无软字幕或仅存在其他格式字幕时会明确提示，避免把硬字幕误报为已移除。停止或失败时保留旧结果，成功校验输出轨道后才发布新文件。

## 伴奏生成（1.5.0 新增）

首页选择“伴奏生成”，添加 MP4/MKV/MOV/M4V/TS/M2TS 视频或目录，选择原唱音轨序号和自动/CPU/GPU 引擎，点击“开始生成”。程序使用本地 `UVR-MDX-NET-Inst_HQ_5` 模型分离伴奏，输出源文件旁的 `<文件名>_karaoke.mp4`；视频码流直接复制，音轨1为原唱，音轨2为伴奏，原视频不会被覆盖。可用命令行执行同一功能：

```powershell
.\hvideo-h265-1.6.3.exe accompaniment .\input -r --engine gpu
```

GPU模式使用ONNX Runtime DirectML，可在有Intel、AMD或NVIDIA显卡的电脑上运行；自动模式会优先GPU，初始化失败才使用CPU。伴奏分离属于AI估计，可能残留人声、和声或产生音乐伪影，正式批量处理前应先试听；`--denoise`会提高分离计算量。模型随EXE打包，构建校验SHA-256：`811CB24095D865763752310848B7EC86AEEDE0626CB05749AB35350E46897000`。

## 视频画质修复（1.4.0 新增）

首页选择“视频画质修复” → 选择视频 → 设置输出尺寸与降噪 → “预览修复” → “开始修复”。默认 2 倍、关闭额外降噪、100% 模型强度，自动选择可用 GPU，CPU 同样可运行。可指定预览时间，并查看左右对照或 100% 中心细节。修复强度是 AI 结果与缩放后的输入画面的混合比例，不是模型降噪参数；选择“关闭额外降噪”时，模型自身仍会降噪。

- 内置三种 Real-ESRGAN 模型，可在“修复模型”下拉框选择：`RealESRGAN_x4plus` 细节增强（默认，适合真人 MV/老电影）、`RealESRNet_x4plus` 自然保真、`realesr-general-x4v3` 快速通用。它们用于真实画面的超分辨率、噪点/压缩损伤及轻度模糊改善。原尺寸增强、2 倍、4 倍、1080p 保持比例；1080p 按横屏 1920×1080 或竖屏 1080×1920 范围适配，不拉伸、不裁剪。模型原生 4 倍，其他尺寸重采样；输出上限 4K（像素总数不超过 3840×2160、单边不超过 4096），HEVC 输出取偶数尺寸。
- FFmpeg `hqdn3d` 提供关闭/轻度/强度额外时空降噪；有梳齿的老片可开启 `bwdif` 去隔行。输出统一 MP4/H.265 Main 8-bit 4:2:0，保留全部音轨，不兼容 MP4 的音频转 AAC，默认另存源文件旁的 `_restored.mp4`。
- 模型在本地 ONNX Runtime CPU/DirectML 推理；按模型使用 96/192 像素分块和 32/34 像素上下文处理，控制内存并避免块边接缝。明确选择 GPU 失败时提示，不静默切换。预览和导出共用 `RestoreOptions`、相同模型和预处理设置；预览额外读取前一秒用于时域降噪，时域状态与整段处理可能略有差异。
- 支持常见 90° 旋转、非方形像素和可变帧率输入；VFR 以平均帧率转为恒定帧率。当前支持 SDR、1–120 fps；HDR/BT.2020、无法确定时长或音画起始偏移超过 0.1 秒时明确拒绝，避免错误颜色或音画错位。字幕流不复制。
- 这是逐帧通用修复，不保证运动画面无闪烁，也不能保证还原严重失焦、人脸、文字或已经丢失的细节；不包含黑白上色、补帧和自动划痕检测。先预览实际素材再导出，速度取决于源尺寸和硬件。
- 单按钮开始/停止；运行中锁定设置和功能切换，取消或失败清理临时文件，保留源文件及已有结果。导出成功前校验模型、编码、尺寸、音轨与时长。模型与许可证随 EXE 打包，无需额外下载。

模型来源及 SHA-256 见 `licenses/MODEL-SOURCES.txt`。需要重建模型时，从记录的官方发布地址取得权重后运行：

```powershell
& 'D:\dev\environment\python-h265\Scripts\python.exe' -B export_realesrgan_onnx.py <realesr-general-x4v3.pth路径> models/realesr_general_x4v3.onnx
```

回归测试：`python -B -m unittest test_registration test_image_processing test_video_restoration -v`。设置 `$env:H265_RESTORE_INTEGRATION='1'` 后增加真实模型 CPU/GPU 对照、分块接缝、预览/双音轨导出/取消/失败清理，以及旋转、非方形像素、无音轨和 VFR 测试；真实测试需要本机 GPU 和 FFmpeg。



### 修复模型选择

1. **细节增强 · x4plus（默认）**：RealESRGAN_x4plus，适合真人 MV、老电影和明显低清；纹理增强最强，也最容易生成少量假细节，速度最慢。
2. **自然保真 · ESRNet**：RealESRNet_x4plus，适合压缩严重但希望画面自然的真人素材；细节更克制，速度与 x4plus 接近。
3. **快速通用 · x4v3**：原版本 `realesr-general-x4v3`，适合轻度低清和速度优先。

现在可以在“修复模型”下拉框切换模型。默认关闭额外降噪、修复强度 100%，避免额外滤镜和原画混合把模型恢复的纹理冲掉。强降噪只在原片噪点明显时使用；模型越强不等于所有片源都更好，真人脸部严重模糊仍需要专门的人脸模型，当前版本不会擅自改变身份细节。

## 软件注册与下载

本次本地构建：`dist/1.4.0/hvideo-h265-1.4.0.exe`。云端下载页面：http://60.205.127.117:8080/h265 ，云端版本以页面显示为准，本次没有自动上传发布。

启动后联网登记机器码；点击底部“软件注册”可复制机器码和刷新状态。管理员在云端后台的“H.265 软件”页选择电脑，设置永久或限期授权，也可停用。未授权时可选择视频和标记区域，转换、AI 预览和导出均需有效授权，命令行同样检查。

客户端每分钟刷新签名授权，网络暂时断开时当前授权最多维持五分钟；每次重新启动需联网验证。停用或到期后阻止新任务，正在处理的视频允许完成。授权响应由云端 Ed25519 私钥签名，客户端只包含公钥并核对机器码、随机请求编号和有效期。

## 安装

直接使用发布包时无需安装 Python。若从源码运行或自行构建：

1. 安装 Python 3.10 或更高版本（安装器中勾选 **Add Python to PATH**），然后运行 `python -m pip install "cryptography>=46,<49"` 安装授权签名验证依赖。
2. 从 [FFmpeg Windows builds](https://www.gyan.dev/ffmpeg/builds/) 下载 `ffmpeg-release-essentials.zip`。
3. 将 `ffmpeg.exe` 和 `ffprobe.exe` 放入本目录的 `tools` 子目录，或者将 FFmpeg 的 `bin` 目录加入 PATH。构建脚本可用 `-DownloadFfmpeg` 自动下载。

## 使用

双击 `hvideo-h265-1.4.0.exe`，在首页顶部选择“格式转换”“视频去水印”“图片去水印”或“视频画质修复”。格式转换支持添加多个视频或混合格式目录，各文件保留自己的封装格式；去水印模式直接在同一主窗口中显示视频画布、选区、预览和输出设置，处理后输出 MP4/H.265 并保留音轨。切换功能会保留各自设置和已确认蒙版；正在预览或导出时需先停止或等待完成。默认勾选“与输入文件同文件夹”，每个视频的输出分别保存到其源文件旁；点击“浏览...”可以改为统一输出目录，重新勾选可恢复默认。点击“开始转码”，队列会显示每个文件的进度与结果。新版 exe 已隐藏 FFmpeg 子进程窗口，不会额外弹出可误关闭的 CMD。

程序同时保留命令行调用方式：

单个文件：

```powershell
py -3 .\rk3566_h265_transcoder.py .\1001.mp4
```

批量处理一个目录（包含子目录）：

```powershell
py -3 .\rk3566_h265_transcoder.py .\input -r
```

命令行省略 `-o` 时也会输出到各输入视频所在文件夹；指定 `-o .\converted` 可集中输出到其他目录。

批量任务默认会自动并行：单个文件使用全部逻辑 CPU；多个文件按 CPU 数分配多个 FFmpeg 任务，尽量让处理器保持满载。可用 `--workers 1` 限制为串行，或指定其他并行数。

输出文件名会增加 `_rk3566` 后缀并保留原扩展名，例如 `歌曲.mkv → 歌曲_rk3566.mkv`、`歌曲.mp4 → 歌曲_rk3566.mp4`。同名、不同格式可以并存；不同子目录中同名且同格式的文件增加 `_2` 等编号。已有文件默认不会覆盖，确认后可加 `--overwrite`。日常使用建议直接双击 GUI EXE，整个转码过程不会出现可被误关的 CMD 窗口。

格式转换支持保持 MP4、MKV、MOV、M4V、TS、M2TS、AVI 和 FLV 封装。WebM、MPG/MPEG、WMV 等无法按当前 H.265 输出要求保留封装的输入会单独报告失败，其他文件继续处理，不会偷偷改成 MP4。不同播放器对 HEVC/AVI、HEVC/FLV 的支持有差异。

### AI 时序去水印

首页选择“视频去水印”，直接在主窗口操作。选择视频后使用半透明画笔或矩形标记水印，点击“确认选区”，随后“预览修复”并“开始处理”。右侧只有选区、预览、输出三个步骤；已取消自动水印识别、出现时间扫描及相关后台代码。

“跳过片头（秒）”位于高级设置，默认 0 秒，从第 0 帧开始处理。只有确认片头没有水印时才填写跳过时长，预览和导出共用该设置。旧版漏处理片头的输出需要重新生成。“同画幅视频沿用固定选区”可在切换同宽高比视频时缩放并复用已确认蒙版。

窗口会自动适应常见的 1366×768 屏幕，缩到 820×660 时右侧操作栏仍保持可用。很多视频第 0 帧是黑场，载入预览会优先显示约第 1 秒的画面；时间轴仍可回到第 0 帧。调整窗口大小时画布会重新居中缩放，选区坐标保持对应原始视频尺寸。

右侧可用滚轮查看下方的输出设置，固定蒙版可以按上述选项复用。

预览区下方提供“上一帧”“播放/暂停”“下一帧”和可拖动时间轴，帧号与当前时间会同步更新。拖动时间轴时会自动暂停，松开后精确载入对应帧，已确认的固定蒙版不会因此丢失。此处为静音画面预览，不会改动或重压缩源文件的音轨。

画笔按下和拖动时实时显示半透明紫色蒙版（约 35% 不透明度），可以透过标记看清水印是否覆盖完整。重复涂抹不会叠加颜色深度；显示范围与实际修复蒙版对应，半透明只影响界面显示。确认选区后需要先“清除”才能重新绘制。

发布版默认使用内置的 `sttn_det_fp32.onnx`：它是真正接收连续多帧和逐帧蒙版的 STTN 时空 Transformer，不是逐帧改名或模糊填充。程序每次在水印附近的 `432×240` 局部 ROI 上推理，只把蒙版内结果合回原始分辨率；同一批内发现镜头切换会自动拆开，手动跳过片头时，邻接的干净帧可作为参考。界面仍保留“LaMa（CPU）”作为备用，适合没有可用相邻画面的镜头。两种模型均在本地推理，软件授权仍需联网。STTN 支持 CPU / GPU，LaMa 为 CPU 备用模型。

STTN 支持在“AI 引擎”中选择自动、CPU 或 GPU。自动优先使用可用 GPU，初始化失败回退 CPU；明确选择 GPU 时，无法启用会提示错误。Windows 发布版内置 ONNX Runtime DirectML，可使用支持 DirectX 12 的 Intel、AMD、NVIDIA 显卡；部分算子仍可能由 CPU 执行，实际速度取决于显卡和模型。面板顶部显示实际启用的引擎。LaMa 模型不兼容当前 DirectML 图运算，选择 LaMa 时仅提供自动/CPU。

1.6.38 起，视频去水印的 GPU 模式同时要求 AI GPU 与硬件 H.265 编码，自动模式优先 NVENC/QSV/AMF，CPU 模式使用 libx265。GTX 1070 等旧 NVIDIA 显卡在主 FFmpeg 无法启动 NVENC 时使用内置 FFmpeg 6.1.1 兼容编码器，其他媒体操作继续使用主 FFmpeg；更新 EXE 即包含此运行库。常规 5 帧 STTN 批次固定时序维度以减少 DirectML 的 CPU 形状计算，特殊长度保持原有时序。编码队列允许 AI 修复和编码重叠，界面显示实际 AI/编码器；硬件 QP 与 CPU CRF 不是完全相同的画质或文件大小。GPU 占用率受模型、驱动和处理阶段影响，不保证 100%。

1.6.39 起，内置 STTN 的自动/GPU模式首先尝试已有 `lyrics-runtime` 中的原生 CUDA 实现；实际执行暖机确认显卡内核可运行后才标记“GPU · CUDA”。失败时使用 DirectML，CPU模式不启动CUDA。原生路径与ONNX使用完全相同的112个FP32权重和时序网络；无新模型下载、不使用FP16、不跳帧。自定义ONNX保持使用原模型，不调用内置CUDA权重。状态栏显示实际“帧/秒”；视频结果旁的 `.performance.json` 记录帧数、推理/预处理/合成耗时、传输等待、引擎和CUDA启动失败原因。这里的帧率按已写入编码器的帧数与处理耗时计算，并非视频自身播放帧率。`--watermark-speed-test <报告JSON>` 可对比同输入DirectML/CUDA模型速度，不处理或覆盖视频。

STTN 在 CPU 上明显慢于普通转码，程序让 ONNX Runtime 自动使用可用核心；实际速度取决于 CPU、蒙版大小和参考帧数量。这台 Core Ultra 7 165U 的 1080p 实测约为 1.0–1.3 帧/秒，高性能台式 CPU 会更快。任何修复模型都不能保证每个复杂运动镜头完全无痕，应先用“预览修复”检查。当前蒙版是固定位置，不跟踪移动水印。

去水印默认勾选“保存到原文件夹”，选择或切换视频时输出位置自动跟随；点击“选择目录”可指定其他目录。结果文件名增加 `_watermark_removed`，保留原视频。水印处理默认只输出视频和音频；原始字幕不会自动写入，以保持 MP4 播放兼容性。输出文件已存在时，窗口会要求确认覆盖。

### 图片去水印

首页选择“图片去水印”，打开 PNG、JPG/JPEG、WebP、BMP 或单页 TIFF 图片，涂抹或框选水印 → 确认选区 → 预览修复 → 开始处理。复用视频去水印的半透明画笔和固定选区；图片模式隐藏视频播放条、跳过片头及编码参数。

默认使用 STTN 单帧修复，可选择自动、CPU 或 GPU；需要 LaMa 时在高级设置中选择（仅 CPU）。默认保存到原文件夹，文件名加 `_watermark_removed`，保留源扩展名和图片尺寸，保留支持格式的透明通道。JPG 使用质量 95，WebP 无损保存；EXIF 方向会先归正，避免预览和输出旋转不一致。不会覆盖原图，已有结果覆盖前会提示。动图与多页图片会明确拒绝，避免只保存第一帧。

保存区只显示保存位置和一个开始/停止按钮。空闲时显示“开始处理”，处理或预览时显示“停止处理”；点击后变为禁用的“正在停止…”，待当前操作结束后恢复“开始处理”。正常停止不弹出失败提示，完成或失败后也能再次开始。画质、跳过片头、羽化和模型文件统一放在高级设置中。

### 质量和音频选项

- 默认 `--crf 20`，数值越小越清晰、文件越大；一般可在 18–24 间调整。
- 默认 `--encoder auto`（GUI“自动”）：依次实测 NVENC、QSV、AMF 硬件 HEVC 编码器，成功则加速，运行失败会自动回退 CPU。更看重压缩率时可选 `cpu`；GUI“GPU”/命令行 `--encoder gpu` 会要求硬件编码器可用；也可明确指定 `nvenc`、`qsv` 或 `amf`，但明确指定后失败不会自动回退。
- 默认将 10-bit 源视频转换为 8-bit `yuv420p` 以保证 RK3566 兼容性；使用 `--preserve-10bit` 可保留 10-bit，但播放兼容性由设备固件决定。
- `--preset slow` 可在相同 CRF 下进一步减小体积，但会明显变慢。
- 默认 `--audio-mode copy` 在 MKV 等封装中直接复制原音轨，包括 FLAC、PCM、DTS 等；MP4/MOV/M4V 则复制 AAC、ALAC、MP3、AC3、E-AC3，不兼容的音轨逐轨转 AAC。音轨数量仍保留；若希望全部统一 AAC，可使用 `--audio-mode aac --audio-bitrate 192k`。
- 字幕默认不写入输出；需要字幕时勾选“复制字幕”或加 `--copy-subtitles`，源字幕编码须与输出封装兼容。MKV 可以直接复制原字幕。

执行前查看命令而不实际转码：

```powershell
py -3 .\rk3566_h265_transcoder.py .\input -r --dry-run
```

## 设计上的兼容性保证

- 默认输出 HEVC Main、8-bit `yuv420p`；MP4/MOV/M4V 写入 `hvc1` 标记，AVI 写入 `HEVC` 标记，其他封装使用各自的 HEVC 映射。
- 输入的所有音频流都通过 `-map 0:a?` 映射；转码完成后程序必须使用 `ffprobe` 检查音轨数量、编码/采样率/声道，以及真实封装、HEVC Profile、像素格式和输出尺寸；仅 MP4/MOV/M4V 强制检查 `hvc1` 标记。校验失败不会替换最终文件。
- 输出先写入隐藏的 `.part` 临时文件，成功并通过校验后才原子替换目标文件；中断不会留下半成品。

## 构建不依赖 Python 的 exe

本机默认构建环境为 `D:\dev\environment\python-h265\Scripts\python.exe`，使用 Python 3.14.6 和 ONNX Runtime DirectML 1.24.4；与原 OCR 环境分开安装 GPU 依赖。可指定输出与临时编译目录，构建不会清空整个 `dist`：

```powershell
.\build_windows.ps1 -OutputDir 'D:\dev\environment\artifacts\h265' -WorkDir 'D:\dev\environment\work\h265'
```

省略 `-OutputDir` 时输出到本项目 `dist`，省略 `-WorkDir` 时使用本项目 `build`。可用 `-PythonExe` 显式指定其他 Python；该路径不存在时才回退到 PATH 中的 `python`。需要为新环境安装构建包时显式加 `-InstallBuildDependencies`。日常构建已有 FFmpeg 和模型时无需下载参数。

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\build_windows.ps1 -DownloadFfmpeg -DownloadInpaintModel
```

脚本会把 FFmpeg、STTN ONNX 和可选的 LaMa ONNX 一起嵌入 `dist\hvideo-h265-1.4.0.exe`，目标电脑无需 Python、无需另外安装 FFmpeg、模型或 ONNX Runtime。`models\sttn_det_fp32.onnx` 是 STTN 版本的必需文件，构建时会校验固定 SHA-256；`-DownloadInpaintModel` 只负责补充可选的 LaMa。构建缺少 FFmpeg、FFprobe 或 STTN 时会直接失败，不会生成残缺 EXE。完成后 `dist\BUILD-MANIFEST.txt` 会记录 EXE、FFmpeg、STTN、LaMa 的版本或哈希和签名状态。

需要重新生成 STTN ONNX 时，先取得 `YaoFANGUK/video-subtitle-remover` 提交 `e109b9ddc1d0e8f153199dfa05c1d767546906d8` 中的 `backend/models/sttn-det/sttn.pth`。原始权重 SHA-256 必须为 `25B0C2C30042D82EFD1893BD42EC726764262D94115393A1718F8D65D2A7817B`，然后执行：

```powershell
py -3 -m pip install torch==2.14.0 onnx==1.22.0 safetensors==0.8.0
py -3 .\export_sttn_onnx.py .\sttn.pth .\models\sttn_det_fp32.onnx
```

导出器会检查权重、ONNX 图、PyTorch/ONNX 数值误差及动态 3/5/7 帧输入。生成文件的 SHA-256 必须为 `90A3E8D7858E62F4DB7228CECFBA7446EBCE1FA74A516DE2FE40A8D8B1BA2166`。PyTorch 只用于这一步，不会打进发布 EXE。

如有代码签名证书，可在构建时签名，减少 SmartScreen 警告：

```powershell
.\build_windows.ps1 -CertificatePath .\release.pfx -CertificatePassword '证书密码'
```

没有受信任的代码签名证书时，exe 会显示“未签名”，这是 Windows 的发布信任提示，不能通过程序代码消除。

交付当前版本时请复制 `dist` 中的 `hvideo-h265-1.6.82.exe`、`lyrics-runtime`、`models` 和 `licenses`，保持相对目录结构。BS-RoFormer 和歌词功能需要外置运行库、模型，不能只复制 EXE。跨电脑建议先在本机压缩发布目录，再传输并解压，减少小文件复制开销。发布运行库排除 Python 缓存和残留安装包；`python312.zip` 是运行必需的标准库，必须保留。

### 回归测试与处理接口

构建要求 DirectML provider 与 `cryptography>=46,<49`，自动生成 `hvideo-h265-<APP_VERSION>.exe`，内置 DirectML.dll 和第三方许可。

回归：`python -B -m unittest test_registration test_image_processing -v`。图片处理函数 `image_watermark_preview` 与 `remove_watermark_image` 统一使用 `model_kind`、`compute_engine`、`painted_mask`、`feather`，预览与输出不使用不同的引擎配置；视频同样传递 `compute_engine`。GUI 在任务开始前保存配置并锁定源文件、模型、引擎及输出设置。
# 印尼语歌词 MKV（1.6.10）

歌词功能位于“歌词 MKV”模式，也可使用命令行：

```text
hvideo-h265-1.6.10.exe lyrics auto input_karaoke.mp4 -o output.mkv --overwrite
hvideo-h265-1.6.3.exe lyrics recognize input_karaoke.mp4 -o song.lyrics.json
hvideo-h265-1.6.3.exe lyrics align input_karaoke.mp4 -o song-aligned.lyrics.json --project song.lyrics.json
hvideo-h265-1.6.3.exe lyrics export input_karaoke.mp4 -o output.mkv --project song-aligned.lyrics.json --overwrite
hvideo-h265-1.6.3.exe lyrics export input_karaoke.mp4 -o output.mkv --ass 60000366.ass --overwrite
```

界面可选择歌曲数据表（`song_no`、`song_name`、`singer_name` 列），导入后自动填入歌名/歌手，并按歌曲编号生成输出文件名。批量整理 MV 可使用：`hvideo-h265-1.6.3.exe rename-mv --sheet D:\MV\Indonesian_Top100_song_import_YN10001_YN10100.xlsx --mv-dir D:\MV` 先预览，确认后加 `--apply`。

输入必须是两条音轨的 MP4：音轨 1 原唱、音轨 2 伴奏。输出 MKV 保留视频码流和两条音轨，并按 `60000366.ass` 的 `v4.00+`/`歌词` 样式封装一条 `ass` 字幕轨。识别工程会同时保存独立 `.lyrics.json` 和 `.ass`，修改文字后必须重新对齐再导出。

Qwen3-ASR 支持 Indonesian，但官方 ForcedAligner 不支持 Indonesian。本模块使用 Qwen3-ASR 识别；印尼语使用 wav2vec2 CTC 模型完成音频对齐，另外 11 种官方支持语种使用 `Qwen3-ForcedAligner-0.6B` 完成词/字级对齐。发布包会自动带上 EXE 同目录的 `lyrics-runtime`、`models\lyrics`，不需要另装 Python 或 pip。CUDA 机器选择 GPU，其他机器选择 CPU。由于 PyTorch 和模型体积较大，歌词环境以发布目录随附文件夹交付，不塞入单个 EXE。


