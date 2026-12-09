"""Single model registry shared by runtime, exporter and Windows packaging."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    file: str
    sha256: str
    checkpoint_sha256: str
    tile: int
    halo: int
    description: str


MODELS = {
    "detail": ModelSpec("RealESRGAN_x4plus", "细节增强 · x4plus", "models/realesrgan_x4plus.onnx", "BC9C13A87123D7124A4C7C2F41640CF899EC7D12FADF0173EB7C6FE3830024A7",
                        "4FA0D38905F75AC06EB49A7951B426670021BE3018265FD191D2125DF9D682F1", 96, 32,
                        "适合真人 MV、低清老电影；纹理更突出，但可能生成假细节，速度较慢。"),
    "natural": ModelSpec("RealESRNet_x4plus", "自然保真 · ESRNet", "models/realesrnet_x4plus.onnx", "55140CFE6F4A09ABC5FDB8677501921950F7AABA1B5D7F0FA722BE8ABF94A366",
                         "A820B9BDE89A874D7599D545567308CE6C128FC8754A53208EDA016D40AA81DF", 96, 32,
                         "适合压缩噪点和自然画面；较少生成纹理，可能偏柔和，速度较慢。"),
    "general": ModelSpec("realesr-general-x4v3", "快速通用 · x4v3", "models/realesr_general_x4v3.onnx",
                         "13B861B887A5B1BA8214ABA47CFF49830527E57D343AD718BCBB985937297A7D",
                         "8DC7EDB9AC80CCDC30C3A5DCA6616509367F05FBC184AD95B731F05BECE96292", 192, 34,
                         "原轻量模型，速度优先，适合轻度低清；细节重建能力有限。"),
}
MODEL_CHOICES = {spec.label: key for key, spec in MODELS.items()}
DEFAULT_MODEL = "detail"
