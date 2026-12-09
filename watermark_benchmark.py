"""Measure the unchanged STTN model on each GPU backend, without video output."""
import json
from pathlib import Path
import time

import numpy as np


def run(app, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'version': app.APP_VERSION, 'results': []}
    rng = np.random.default_rng(7)
    inputs = [rng.uniform(-1, 1, (1, 5, 3, 240, 432)).astype(np.float32) for _ in range(6)]
    masks = np.zeros((1, 5, 1, 240, 432), np.float32)
    masks[:, :, :, 90:130, 150:250] = 1
    reference = []
    for kind in ('DirectML', 'CUDA'):
        session = None
        entry = {'backend': kind}
        try:
            if kind == 'CUDA':
                from sttn_cuda import CudaSttnSession
                session = CudaSttnSession(app)
                entry['device'] = session.device
            else:
                from inference_engine import create_session
                session, label = create_session(app.find_resource('models/sttn_det_fp32.onnx'), 'gpu', free_dimensions={'time': 5})
                entry['device'] = label
            session.run(None, {'frames': inputs[0], 'masks': masks})
            times, errors = [], []
            for index, frames in enumerate(inputs):
                start = time.perf_counter()
                result = session.run(None, {'frames': frames, 'masks': masks})[0]
                times.append(time.perf_counter()-start)
                if not np.isfinite(result).all():
                    raise ValueError('Non-finite STTN output')
                if kind == 'DirectML':
                    reference.append(result)
                elif reference:
                    errors.append(float(np.max(np.abs(reference[index]-result))))
            entry.update(seconds_per_batch=times, mean_seconds=sum(times)/len(times), fps=5/(sum(times)/len(times)), max_output_difference=max(errors) if errors else None)
        except Exception as exc:
            entry['error'] = str(exc)
        finally:
            if session is not None and hasattr(session, 'close'):
                session.close()
        report['results'].append(entry)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    good = [entry for entry in report['results'] if 'fps' in entry]
    return 0 if len(good) == 2 else 1
