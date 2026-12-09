"""Run the optional BS-RoFormer model from the sidecar PyTorch runtime."""
import argparse
import logging
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--engine', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--report', required=True)
    args = parser.parse_args()

    import torch
    print(f'PyTorch={torch.__version__}; CUDA={torch.version.cuda}; available={torch.cuda.is_available()}; requested={args.engine}', flush=True)
    if torch.cuda.is_available():
        print(f'GPU={torch.cuda.get_device_name(0)}; capability={torch.cuda.get_device_capability(0)}', flush=True)
    if args.engine == 'gpu' and not torch.cuda.is_available():
        raise RuntimeError('BS-RoFormer GPU 不可用；请更新 NVIDIA 驱动或选择自动/CPU。')
    from audio_separator.separator import Separator

    model_path = Path(args.model).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(model_path.parent),
        output_dir=str(output_path.parent),
        output_format='WAV',
        output_single_stem='Instrumental',
        sample_rate=44100,
        mdxc_params={
            'segment_size': 256,
            'override_model_segment_size': False,
            'batch_size': 1,
            'overlap': 4,
            'pitch_shift': 0,
        },
    )
    separator.load_model(model_filename=model_path.name)
    generated = separator.separate(str(Path(args.input).resolve()))
    instrumental = None
    for value in generated:
        candidate = Path(value)
        if 'instrumental' not in candidate.stem.lower():
            continue
        # audio-separator may return only a filename even though output_dir
        # is absolute. Resolve that filename beside the requested output.
        candidates = (candidate,) if candidate.is_absolute() else (
            output_path.parent / candidate,
            Path.cwd() / candidate,
        )
        instrumental = next((item for item in candidates if item.is_file()), None)
        if instrumental is not None:
            break
    if instrumental is None or not instrumental.is_file():
        raise RuntimeError(f'BS-RoFormer 未找到伴奏输出：{generated}')
    if instrumental.resolve() != output_path:
        shutil.copyfile(instrumental, output_path)
        instrumental.unlink(missing_ok=True)
    device = str(separator.torch_device)
    Path(args.report).write_text('GPU · CUDA' if device.startswith('cuda') else 'CPU', encoding='utf-8')


if __name__ == '__main__':
    main()
