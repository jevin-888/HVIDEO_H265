param(
    [string]$PythonExe,
    [string]$OcrSitePackages,
    [string]$OutputDir,
    [string]$WorkDir,
    [switch]$Incremental,
    [switch]$InstallBuildDependencies,
    [switch]$DownloadFfmpeg,
    [switch]$DownloadInpaintModel,
    [string]$CertificatePath,
    [string]$CertificatePassword,
    [string]$SignToolPath
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if (($DownloadFfmpeg -or $DownloadInpaintModel) -and $env:HVIDEO_ALLOW_OVERSEAS_DOWNLOAD -ne '1') {
    throw '海外下载已禁用。请先通过国内网络准备本地模型/FFmpeg，或仅在明确授权时设置 HVIDEO_ALLOW_OVERSEAS_DOWNLOAD=1。'
}

if (-not $PythonExe) {
    $sharedPython = 'D:\dev\environment\python-h265\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $sharedPython -PathType Leaf)) {
        throw "H265 Python is missing: $sharedPython. Restore the dedicated environment or specify -PythonExe."
    }
    $PythonExe = $sharedPython
}
$PythonExe = (Get-Command $PythonExe -ErrorAction Stop).Source
& $PythonExe -c "import PyInstaller, numpy, PIL, onnxruntime, cryptography; assert 'DmlExecutionProvider' in onnxruntime.get_available_providers(), 'DirectML runtime required'" 2>$null
if ($LASTEXITCODE -ne 0) {
    if (-not $InstallBuildDependencies) {
        throw "Missing build packages in $PythonExe. Select the H265 Python with -PythonExe, or explicitly use -InstallBuildDependencies."
    }
    & $PythonExe -m pip install -r 'D:\dev\environment\python-h265-requirements.lock.txt'
    if ($LASTEXITCODE -ne 0) { throw "Unable to install required Python build packages." }
}

if (-not $OcrSitePackages) {
    $OcrSitePackages = 'D:\HVIDEO\KaraokeASSBatch\.venv-ocr\Lib\site-packages'
}
$pythonSitePackages = Join-Path (Split-Path -Parent (Split-Path -Parent $PythonExe)) 'Lib\site-packages'
if (-not (Test-Path -LiteralPath $pythonSitePackages -PathType Container)) {
    throw "H265 Python site-packages directory is missing: $pythonSitePackages"
}
if (-not (Test-Path (Join-Path $OcrSitePackages 'rapidocr'))) {
    throw "RapidOCR package is required for automatic overlay detection: $OcrSitePackages"
}

$toolsDir = Join-Path $projectRoot "tools"
New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
$modelsDir = Join-Path $projectRoot "models"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null
$licensesDir = Join-Path $projectRoot "licenses"

if ($DownloadInpaintModel) {
    $modelPath = Join-Path $modelsDir "lama_fp32.onnx"
    $modelUrl = "https://huggingface.co/Blaisecancan/lama_fp32.onnx/resolve/main/lama_fp32.onnx?download=true"
    if (-not (Test-Path $modelPath)) {
        Write-Host "Downloading optional local inpainting model (~208 MB)..."
        try {
            Invoke-WebRequest -Uri $modelUrl -OutFile $modelPath -UseBasicParsing
        } catch {
            if (Test-Path $modelPath) { Remove-Item -LiteralPath $modelPath -Force }
            throw
        }
    } else {
        Write-Host "Using existing local inpainting model: $modelPath"
    }
}

$expectedLamaHash = "1FAEF5301D78DB7DDA502FE59966957EC4B79DD64E16F03ED96913C7A4EB68D6"
$actualLamaHash = "not bundled"
if (Test-Path (Join-Path $modelsDir "lama_fp32.onnx")) {
    $actualLamaHash = (Get-FileHash (Join-Path $modelsDir "lama_fp32.onnx") -Algorithm SHA256).Hash
    if ($actualLamaHash -ne $expectedLamaHash) {
        throw "Local inpainting model checksum mismatch. Delete models\lama_fp32.onnx and download it again."
    }
}

if (-not (Test-Path (Join-Path $modelsDir "lama_fp32.onnx"))) {
    Write-Host "No optional LaMa model found; the build will include STTN only."
}

$sttnModelPath = Join-Path $modelsDir "sttn_det_fp32.onnx"
$expectedSttnHash = "90A3E8D7858E62F4DB7228CECFBA7446EBCE1FA74A516DE2FE40A8D8B1BA2166"
if (-not (Test-Path $sttnModelPath)) {
    throw "STTN integration requires models\sttn_det_fp32.onnx. Run export_sttn_onnx.py with the verified sttn-det checkpoint."
}
$actualSttnHash = (Get-FileHash $sttnModelPath -Algorithm SHA256).Hash
if ($actualSttnHash -ne $expectedSttnHash) {
    throw "STTN model checksum mismatch. Expected $expectedSttnHash but got $actualSttnHash."
}
$accompanimentModelPath = Join-Path $modelsDir "UVR-MDX-NET-Inst_HQ_5.onnx"
$expectedAccompanimentHash = "811CB24095D865763752310848B7EC86AEEDE0626CB05749AB35350E46897000"
if (-not (Test-Path -LiteralPath $accompanimentModelPath)) {
    throw "伴奏生成需要 models\UVR-MDX-NET-Inst_HQ_5.onnx。请先下载官方模型后再构建。"
}
$actualAccompanimentHash = (Get-FileHash -LiteralPath $accompanimentModelPath -Algorithm SHA256).Hash
if ($actualAccompanimentHash -ne $expectedAccompanimentHash) {
    throw "伴奏模型 checksum mismatch. Expected $expectedAccompanimentHash but got $actualAccompanimentHash."
}

$restoreModelsJson = & $PythonExe -B -c "import json; from dataclasses import asdict; from restoration_models import MODELS; print(json.dumps([asdict(s) for s in MODELS.values()]))"
if ($LASTEXITCODE -ne 0) { throw 'Cannot load restoration model registry.' }
$restoreModels = $restoreModelsJson | ConvertFrom-Json
foreach ($restoreSpec in $restoreModels) {
    $restorePath = Join-Path $projectRoot $restoreSpec.file
    if (-not (Test-Path -LiteralPath $restorePath)) { throw "Missing restoration model: $restorePath" }
    if ((Get-FileHash -LiteralPath $restorePath -Algorithm SHA256).Hash -ne $restoreSpec.sha256) { throw "Restoration model checksum mismatch: $restorePath" }
}

if ($DownloadFfmpeg) {
    $archive = Join-Path $env:TEMP ("ffmpeg-release-essentials_" + [guid]::NewGuid().ToString("N") + ".zip")
    $url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    Write-Host "Downloading FFmpeg runtime with retry/resume..."
    try {
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            & $curl.Source -L --fail --retry 10 --retry-all-errors --retry-delay 2 --connect-timeout 20 --continue-at - --output $archive $url
            if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE" }
        } else {
            Invoke-WebRequest -Uri $url -OutFile $archive -UseBasicParsing
        }
    } catch {
        if (Test-Path $archive) { Remove-Item -LiteralPath $archive -Force }
        throw
    }
    $extractDir = Join-Path $env:TEMP ("ffmpeg_extract_" + [guid]::NewGuid().ToString("N"))
    Expand-Archive -Path $archive -DestinationPath $extractDir -Force
    $ffmpegFile = Get-ChildItem -Path $extractDir -Filter ffmpeg.exe -Recurse | Select-Object -First 1
    $ffprobeFile = Get-ChildItem -Path $extractDir -Filter ffprobe.exe -Recurse | Select-Object -First 1
    if (-not $ffmpegFile -or -not $ffprobeFile) { throw "Downloaded archive does not contain ffmpeg.exe/ffprobe.exe" }
    Copy-Item $ffmpegFile.FullName (Join-Path $toolsDir "ffmpeg.exe") -Force
    Copy-Item $ffprobeFile.FullName (Join-Path $toolsDir "ffprobe.exe") -Force
    # Essentials builds use DLLs beside the executables; include them so the
    # resulting one-file executable also works on a clean Windows install.
    Get-ChildItem -Path $ffmpegFile.DirectoryName -Filter "*.dll" -File | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $toolsDir $_.Name) -Force
    }
    Remove-Item $extractDir -Recurse -Force
    Remove-Item $archive -Force
}

if (-not $OutputDir) { $OutputDir = Join-Path $projectRoot "dist" }
if (-not $WorkDir) { $WorkDir = Join-Path $projectRoot "build" }
$distDir = [System.IO.Path]::GetFullPath($OutputDir)
$buildDir = [System.IO.Path]::GetFullPath($WorkDir)
$appVersion = (& $PythonExe -B -c "import rk3566_h265_transcoder as app; print(app.APP_VERSION)").Trim()
if ($LASTEXITCODE -ne 0 -or $appVersion -notmatch '^\d+\.\d+\.\d+$') {
    throw "APP_VERSION must contain three numeric components."
}
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
$appExecutableName = "hvideo-h265-$appVersion"
$versionTuple = ($appVersion.Split('.') + '0') -join ', '
$versionFile = Join-Path $buildDir 'version-info.txt'
@"
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($versionTuple), prodvers=($versionTuple),
    mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[StringFileInfo([StringTable('040904B0', [
    StringStruct('FileDescription', 'H.265 Video and Image Watermark Tool'),
    StringStruct('ProductName', 'H.265 Video Tool'),
    StringStruct('FileVersion', '$appVersion'),
    StringStruct('ProductVersion', '$appVersion')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])])
"@ | Set-Content -LiteralPath $versionFile -Encoding UTF8
$ffmpegPath = Join-Path $toolsDir "ffmpeg.exe"
$ffprobePath = Join-Path $toolsDir "ffprobe.exe"
$nvencCompatPath = Join-Path $toolsDir "ffmpeg-nvenc-compat.exe"
$expectedNvencCompatHash = "04E1307997530F9CF2FE35CBA2CA7E8875CA91DA02F89D6C7243DF819C94AD00"
if (-not (Test-Path -LiteralPath $nvencCompatPath) -or
    (Get-FileHash -LiteralPath $nvencCompatPath -Algorithm SHA256).Hash -ne $expectedNvencCompatHash) {
    throw "Missing or invalid Pascal-compatible FFmpeg 6.1.1: tools\ffmpeg-nvenc-compat.exe. See licenses\FFmpeg-NVENC-SOURCE.txt."
}
if (-not (Test-Path $ffmpegPath) -or -not (Test-Path $ffprobePath)) {
    throw "Standalone build requires tools\ffmpeg.exe and tools\ffprobe.exe. Run with -DownloadFfmpeg or supply both files."
}

$pyiArgs = @(
    "--clean", "--noconfirm", "--onefile", "--windowed",
    "--distpath", $distDir,
    "--workpath", $buildDir,
    "--specpath", $buildDir,
    "--version-file", $versionFile,
    "--exclude-module", "torch",
    "--exclude-module", "onnx",
    "--exclude-module", "safetensors",
    "--name", $appExecutableName,
    "--paths", $pythonSitePackages,
    "--paths", $OcrSitePackages,
    "--collect-all", "rapidocr",
    "--collect-all", "cv2",
    "--collect-all", "shapely",
    "--add-binary", "$ffmpegPath;tools",
    "--add-binary", "$ffprobePath;tools"
)
$pyiArgs += @("--add-binary", "$nvencCompatPath;tools")
$rapidOcrModels = Join-Path $OcrSitePackages 'rapidocr\models'
foreach ($modelName in @(
    'PP-OCRv6_det_small.onnx',
    'ch_ppocr_mobile_v2.0_cls_mobile.onnx',
    'PP-OCRv6_rec_small.onnx'
)) {
    $modelPath = Join-Path $rapidOcrModels $modelName
    if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
        throw "Missing RapidOCR model: $modelPath"
    }
}
$pyiArgs += @('--add-data', "$rapidOcrModels;models/rapidocr")
$rapidOcrConfig = Join-Path $OcrSitePackages 'rapidocr\config.yaml'
$rapidOcrDefaults = Join-Path $OcrSitePackages 'rapidocr\default_models.yaml'
foreach ($rapidOcrResource in @($rapidOcrConfig, $rapidOcrDefaults)) {
    if (-not (Test-Path -LiteralPath $rapidOcrResource -PathType Leaf)) {
        throw "Missing RapidOCR package resource: $rapidOcrResource"
    }
}
$pyiArgs += @('--add-data', "$rapidOcrConfig;rapidocr")
$pyiArgs += @('--add-data', "$rapidOcrDefaults;rapidocr")
$pyiArgs += @("--add-data", "$sttnModelPath;models")
$sttnCudaWeights = Join-Path $modelsDir 'sttn_cuda_weights.npz'
$expectedCudaWeights = '7E0FDF2B9CFDB74752A20F728EB9EA17115C0B3B1115022D7FEC02C98015038D'
if (-not (Test-Path -LiteralPath $sttnCudaWeights) -or
    (Get-FileHash -LiteralPath $sttnCudaWeights -Algorithm SHA256).Hash -ne $expectedCudaWeights) {
    throw 'Missing or invalid STTN CUDA weights; regenerate from the verified ONNX initializers.'
}
$pyiArgs += @('--add-data', "$sttnCudaWeights;models")
$pyiArgs += @('--add-data', "$(Join-Path $projectRoot 'sttn_cuda_worker.py');.")
$pyiArgs += @('--add-data', "$(Join-Path $projectRoot 'sttn_network.py');.")
$pyiArgs += @("--add-data", "$accompanimentModelPath;models")
$bsRoformerWorkerPath = Join-Path $projectRoot "bs_roformer_worker.py"
if (-not (Test-Path -LiteralPath $bsRoformerWorkerPath -PathType Leaf)) {
    throw "BS-RoFormer 工作程序缺失：$bsRoformerWorkerPath"
}
$pyiArgs += @("--add-data", "$bsRoformerWorkerPath;.")
$lyricsTemplatePath = Join-Path $projectRoot "lyrics_template.ass"
$lyricsWorkerPath = Join-Path $projectRoot "lyrics_worker.py"
$lyricsLanguagesPath = Join-Path $projectRoot "lyrics_languages.py"
$chinesePinyinPath = Join-Path $projectRoot "chinese_pinyin.json.gz"
$catalogPath = Join-Path $projectRoot "data\song_catalog.json.gz"
$artistDisplayMapPath = Join-Path $projectRoot "data\artist_chinese_names.json"
if (-not (Test-Path -LiteralPath $lyricsTemplatePath) -or -not (Test-Path -LiteralPath $lyricsWorkerPath) -or -not (Test-Path -LiteralPath $lyricsLanguagesPath) -or -not (Test-Path -LiteralPath $chinesePinyinPath) -or -not (Test-Path -LiteralPath $catalogPath) -or -not (Test-Path -LiteralPath $artistDisplayMapPath)) {
    throw "歌词模块资源缺失：lyrics_template.ass / lyrics_worker.py / lyrics_languages.py"
}
$pyiArgs += @("--add-data", "$lyricsTemplatePath;.")
$pyiArgs += @("--add-data", "$lyricsWorkerPath;.")
$pyiArgs += @("--add-data", "$(Join-Path $projectRoot 'firered_lyrics.py');.")
$pyiArgs += @("--add-data", "$lyricsLanguagesPath;.")
$pyiArgs += @("--add-data", "$chinesePinyinPath;.")
$pyiArgs += @("--add-data", "$catalogPath;data")
$pyiArgs += @("--add-data", "$artistDisplayMapPath;data")
foreach ($restoreSpec in $restoreModels) { $pyiArgs += @('--add-data', "$(Join-Path $projectRoot $restoreSpec.file);models") }
$licenseFiles = Get-ChildItem -Path $licensesDir -Filter "*.txt" -File
foreach ($licenseFile in $licenseFiles) {
    $pyiArgs += @("--add-data", "$($licenseFile.FullName);licenses")
}
if (Test-Path (Join-Path $modelsDir "lama_fp32.onnx")) {
    $pyiArgs += @("--add-data", "$(Join-Path $modelsDir 'lama_fp32.onnx');models")
}
Get-ChildItem -Path $toolsDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
    $pyiArgs += @("--add-binary", "$($_.FullName);tools")
}
& $PythonExe -m PyInstaller @pyiArgs rk3566_h265_transcoder.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE." }

$distLicensesDir = Join-Path $distDir "licenses"
New-Item -ItemType Directory -Force -Path $distLicensesDir | Out-Null
Copy-Item -Path (Join-Path $licensesDir "*.txt") -Destination $distLicensesDir -Force

# Lyrics recognition uses a separate Python sidecar because PyTorch/Qwen are
# too large and are loaded in a worker process.  A release is incomplete
# without both the sidecar environment and its local model weights.
$lyricsRuntimeDir = Join-Path $projectRoot "lyrics-runtime"
$lyricsModelsDir = Join-Path $modelsDir "lyrics"
if (-not (Test-Path -LiteralPath (Join-Path $lyricsRuntimeDir "python.exe"))) {
    throw "歌词发布运行库缺失：$lyricsRuntimeDir\python.exe。请先安装 lyrics-runtime 依赖。"
}
$qwen17 = Join-Path $lyricsModelsDir "Qwen3-ASR-1.7B"
$qwen06 = Join-Path $lyricsModelsDir "Qwen3-ASR-0.6B"
$qwen17Index = Join-Path $qwen17 "model.safetensors.index.json"
$qwen17Shards = @()
if (Test-Path -LiteralPath $qwen17Index) {
    try { $qwen17Shards = ((Get-Content -LiteralPath $qwen17Index -Raw | ConvertFrom-Json).weight_map.PSObject.Properties.Value | Sort-Object -Unique) } catch { $qwen17Shards = @() }
}
$qwen17Ready = (Test-Path (Join-Path $qwen17 "config.json")) -and ($qwen17Shards.Count -gt 0) -and (@($qwen17Shards | Where-Object { -not (Test-Path (Join-Path $qwen17 $_)) }).Count -eq 0)
$qwen06Ready = (Test-Path (Join-Path $qwen06 "config.json")) -and (Test-Path (Join-Path $qwen06 "model.safetensors"))
if ((-not $qwen17Ready -and -not $qwen06Ready) -or -not (Test-Path -LiteralPath (Join-Path $lyricsModelsDir "wav2vec2-large-xlsr-indonesian\pytorch_model.bin"))) {
    throw "歌词模型缺失：$lyricsModelsDir。请先准备 Qwen3-ASR-1.7B/0.6B 和印尼语 CTC 权重。"
}
$forcedAlignerDir = Join-Path $lyricsModelsDir "Qwen3-ForcedAligner-0.6B"
$forcedAlignerReady = (Test-Path (Join-Path $forcedAlignerDir "config.json")) -and
    (Test-Path (Join-Path $forcedAlignerDir "model.safetensors")) -and
    (Test-Path (Join-Path $forcedAlignerDir "preprocessor_config.json"))
if (-not $forcedAlignerReady) {
    throw "Qwen3-ForcedAligner-0.6B 未准备；中文、粤语需要此对齐模型。"
}
$mmsDir = Join-Path $lyricsModelsDir "mms-1b-all"
$mmsFiles = @('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'model.safetensors')
$mmsAdapters = (& $PythonExe -B -c "from lyrics_languages import MMS_LANGUAGE_ADAPTERS; print(' '.join(MMS_LANGUAGE_ADAPTERS.values()))").Trim().Split(' ')
$mmsFiles += @($mmsAdapters | ForEach-Object { "adapter.$_.safetensors" })
foreach ($file in $mmsFiles) {
    $path = Join-Path $mmsDir $file
    if (-not (Test-Path -LiteralPath $path) -or (Get-Item -LiteralPath $path).Length -le 0) { throw "MMS 模型/适配器缺失：$path" }
}
$distLyricsRuntimeDir = Join-Path $distDir "lyrics-runtime"
$distLyricsModelsDir = Join-Path $distDir "models\lyrics"
if (-not $Incremental -and $distLyricsRuntimeDir -ne $lyricsRuntimeDir) {
    New-Item -ItemType Directory -Force -Path $distLyricsRuntimeDir | Out-Null
    & robocopy.exe $lyricsRuntimeDir $distLyricsRuntimeDir /MIR /XD __pycache__ .pytest_cache .mypy_cache .ruff_cache /XF *.pyc *.pyo *.whl get-pip.py python.zip /COPY:DAT /DCOPY:DAT /R:2 /W:1 /MT:32 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "复制歌词运行库失败，robocopy exit code $LASTEXITCODE" }
}
if (-not $Incremental -and $distLyricsModelsDir -ne $lyricsModelsDir) {
    New-Item -ItemType Directory -Force -Path $distLyricsModelsDir | Out-Null
    & robocopy.exe $lyricsModelsDir $distLyricsModelsDir /MIR /XD .cache __pycache__ /COPY:DAT /DCOPY:DAT /R:2 /W:1 /MT:32 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "复制歌词模型失败，robocopy exit code $LASTEXITCODE" }
}

# BS-RoFormer is an optional external sidecar model. Keep it beside the
# release resources instead of embedding 600+ MB into the one-file EXE.
$bsRoformerModelPath = Join-Path $modelsDir "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
$bsRoformerConfigPath = Join-Path $modelsDir "model_bs_roformer_ep_317_sdr_12.9755.yaml"
$bsRoformerChecksPath = Join-Path $modelsDir "download_checks.json"
$distBsRoformerModelDir = Join-Path $distDir "models"
if (Test-Path -LiteralPath $bsRoformerModelPath -PathType Leaf) {
    New-Item -ItemType Directory -Force -Path $distBsRoformerModelDir | Out-Null
    if (-not $Incremental) {
        Copy-Item -LiteralPath $bsRoformerModelPath -Destination $distBsRoformerModelDir -Force
        if (Test-Path -LiteralPath $bsRoformerConfigPath -PathType Leaf) {
            Copy-Item -LiteralPath $bsRoformerConfigPath -Destination $distBsRoformerModelDir -Force
        }
        if (Test-Path -LiteralPath $bsRoformerChecksPath -PathType Leaf) {
            Copy-Item -LiteralPath $bsRoformerChecksPath -Destination $distBsRoformerModelDir -Force
        }
    }
}

if ($CertificatePath) {
    if (-not $SignToolPath) {
        $signTool = Get-Command signtool.exe -ErrorAction SilentlyContinue
        if ($signTool) { $SignToolPath = $signTool.Source }
    }
    if (-not $SignToolPath) { throw "CertificatePath was supplied but signtool.exe was not found. Specify -SignToolPath." }
    $signArgs = @("sign", "/fd", "SHA256", "/f", $CertificatePath)
    if ($CertificatePassword) { $signArgs += @("/p", $CertificatePassword) }
    $signArgs += (Join-Path $distDir "$appExecutableName.exe")
    & $SignToolPath @signArgs
    if ($LASTEXITCODE -ne 0) { throw "Authenticode signing failed with exit code $LASTEXITCODE." }
}

$exePath = Join-Path $distDir "$appExecutableName.exe"
$hash = (Get-FileHash $exePath -Algorithm SHA256).Hash
$ffmpegVersion = (& $ffmpegPath -version | Select-Object -First 1)
@(
    "Executable: $exePath"
    "Version: $appVersion"
    "Python: $PythonExe"
    "AI runtime: ONNX Runtime DirectML 1.24.4 (CPU / GPU)"
    "SHA256: $hash"
    "FFmpeg: $ffmpegVersion"
    "NVENC compatibility FFmpeg: 6.1.1 (used only when primary NVENC cannot start)"
    "NVENC compatibility FFmpeg SHA256: $expectedNvencCompatHash"
    "STTN ONNX SHA256: $actualSttnHash"
    "STTN native CUDA FP32 weights SHA256: $expectedCudaWeights"
    "STTN checkpoint SHA256: 25B0C2C30042D82EFD1893BD42EC726764262D94115393A1718F8D65D2A7817B"
    "STTN source commit: e109b9ddc1d0e8f153199dfa05c1d767546906d8"
    "LaMa ONNX SHA256: $actualLamaHash"
    "Accompaniment model SHA256: $actualAccompanimentHash"
    "Accompaniment model source: https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_5.onnx"
    "Lyrics runtime: lyrics-runtime (embedded Python 3.12 + torch/Qwen3-ASR/transformers/soundfile)"
    "Lyrics models: models\\lyrics (Qwen3-ASR-1.7B preferred, 0.6B fallback; Chinese MMS cmn-script_simplified; Cantonese Qwen ForcedAligner; Indonesian CTC; remaining 27 languages MMS CTC)"
    "Chinese pinyin table: chinese_pinyin.json.gz (automatic same-reading acoustic fallback for MMS Chinese missing characters)"
    "Incremental executable only: $([bool]$Incremental). Preserve existing runtime; install multilingual model supplement once."
    "Bundled song catalog SHA256: $((Get-FileHash -LiteralPath $catalogPath -Algorithm SHA256).Hash)"
    "Artist display map SHA256: $((Get-FileHash -LiteralPath $artistDisplayMapPath -Algorithm SHA256).Hash)"
    "Chinese CTC adapter SHA256: $((Get-FileHash -LiteralPath (Join-Path $lyricsModelsDir 'mms-1b-all\adapter.cmn-script_simplified.safetensors') -Algorithm SHA256).Hash)"
    ($restoreModels | ForEach-Object { "$($_.name) ONNX SHA256: $($_.sha256)" })
    "Signed: $([bool]$CertificatePath)"
) | Set-Content (Join-Path $distDir "BUILD-MANIFEST.txt") -Encoding UTF8

Write-Host "Built: $exePath"
