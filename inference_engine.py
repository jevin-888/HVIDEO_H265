"""Explicit CPU/GPU selection for local ONNX repair models."""
import onnxruntime as ort

ENGINE_CHOICES = {"自动": "auto", "CPU": "cpu", "GPU": "gpu"}


def create_session(model_path, engine="auto", cpu_threads=None, free_dimensions=None):
    if engine not in ENGINE_CHOICES.values():
        raise ValueError(f"不支持的 AI 引擎：{engine}")
    available = ort.get_available_providers()
    gpu = next((p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available), None)
    if engine == "gpu" and gpu is None:
        raise RuntimeError("GPU 引擎不可用，请更新显卡驱动或选择 CPU。")
    selected = gpu if engine != "cpu" and gpu else "CPUExecutionProvider"

    def open_session(provider):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = provider != "DmlExecutionProvider"
        options.inter_op_num_threads = 1
        for name, size in (free_dimensions or {}).items():
            options.add_free_dimension_override_by_name(name, int(size))
        if cpu_threads:
            options.intra_op_num_threads = max(1, int(cpu_threads))
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        session.disable_fallback()
        if provider not in session.get_providers():
            raise RuntimeError("显卡引擎初始化失败")
        return session

    try:
        session = open_session(selected)
    except Exception as exc:
        if engine == "auto" and selected != "CPUExecutionProvider":
            selected = "CPUExecutionProvider"
            session = open_session(selected)
        else:
            raise RuntimeError(f"{'GPU' if engine == 'gpu' else 'CPU'} 引擎启动失败，请检查驱动或更换引擎：{exc}") from exc
    label = {"DmlExecutionProvider": "GPU · DirectML", "CUDAExecutionProvider": "GPU · CUDA", "CPUExecutionProvider": "CPU"}[selected]
    return session, label
