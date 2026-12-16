"""Single-GPU Colab workflow with registered v1.8 inputs and legacy pools."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch

from ..artifacts import digest, environment, read_json, write_json
from ..input_bundle import verify_bundle
from ..model import Shape
from . import acceptance, measure, train
from .kernels import triton_ready
from .protocol import code_identity, configuration, require_current_input


def load_pilot_for_smoke(path, identity, shape, *, fit_dir):
    """Verify the actual passing diagnostic chain before opening its K tensor."""
    path = Path(path)
    if path.name != 'K-pilot.pt':
        raise ValueError('expected the passing check K-pilot.pt')
    fit_manifest = acceptance.verify_manifest(fit_dir)
    check_manifest = acceptance.verify_manifest(path.parent)
    for directory, pool in ((fit_dir, 'P-fit'), (path.parent, 'P-check-legacy')):
        record = read_json(directory / 'identity.json')
        report = read_json(directory / 'report.json')
        if (record.get('sampling_manifest', {}).get('data_pool') != pool
                or record.get('diagnostic_only') is not True
                or record.get('input_validation_bypassed') is not False
                or report.get('k_approval', {}).get('passed') is not True):
            raise ValueError('expected a passing registered-input pilot fit/check')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if (artifact.get('check_id') != check_manifest['identity']
            or artifact.get('fit_manifest_sha256') != digest(fit_manifest)):
        raise ValueError('pilot K does not bind the verified fit/check manifests')
    return measure._load_statistics(path, identity, shape, registered_pilot=True)


def require_colab_gpu():
    if not (torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(including_emulation=False)
            and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3):
        raise RuntimeError('Colab requires one visible CUDA GPU with native BF16 and at least 20 GiB')


def run(input_root, output):
    input_root, output = input_root.resolve(), output.resolve()
    if input_root == output or input_root in output.parents or output in input_root.parents:
        raise ValueError('input and output trees must be separate')
    require_colab_gpu()
    output.mkdir(parents=True, exist_ok=False)
    os.environ['NANOGPT_SWANLAB'] = '0'
    runtime = train.Runtime()
    env = environment(runtime.device)
    env['triton'] = importlib.metadata.version('triton')
    env['triton_ready'] = triton_ready(runtime.device)
    write_json(output / 'environment.json', env)
    if not env['triton_ready']:
        raise RuntimeError('Triton failed its CUDA probe')
    identity = read_json(input_root / 'frozen-artifacts' / 'identity.json')
    require_current_input(identity)
    input_id = verify_bundle(input_root)
    evidence = dict(approval_protocol=acceptance.APPROVAL_PROTOCOL, input_id=input_id,
                    code=code_identity(), diagnostic_only=True, input_validation_bypassed=False,
                    confirm_v2_opened=False, stages={})
    for filename in ('SHA256SUMS', 'registration.json', 'preparation.json'):
        (output / filename).write_bytes((input_root / filename).read_bytes())
    write_json(output / 'input-identity.json', identity)

    def stage(name, operation):
        torch.cuda.synchronize(runtime.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(runtime.device)
        started = time.monotonic()
        result = dict(status='incomplete')
        try:
            passed = operation()
            torch.cuda.synchronize(runtime.device)
            result['status'] = 'passed' if passed else 'failed'
            return passed
        finally:
            result.update(wall_seconds=time.monotonic() - started,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(runtime.device))
            evidence['stages'][name] = result
            write_json(output / 'prepare-k-summary.json', evidence)

    fit_dir, check_dir = output / 'fit', output / 'pilot-check'
    if not stage('fit', lambda: measure.measure(input_root, fit_dir,
                                                pilot_registered_input=True)['passed']):
        return 3
    if not stage('pilot-check', lambda: measure.measure(input_root, check_dir, 'check',
                          fit_dir=fit_dir, pilot_registered_input=True)['passed']):
        return 3

    def smoke():
        path = check_dir / 'K-pilot.pt'
        try:
            measure.load_statistics(path, identity, Shape(**identity['shape']))
        except ValueError:
            evidence['formal_loader_rejected_pilot'] = True
        else:
            raise RuntimeError('formal loader accepted pilot statistics')
        config = configuration('K', 'adamw', 0, 0.)
        config.update(statistics=str(path), diagnostic_only=True, input_validation_bypassed=False,
                      pilot_protocol=acceptance.APPROVAL_PROTOCOL)
        smoke_dir = output / 'k-smoke'

        def checked_loader(candidate_path, candidate_identity, shape, allow_test=False):
            if allow_test or Path(candidate_path).resolve() != path:
                raise ValueError('statistics path is outside this smoke run')
            return load_pilot_for_smoke(path, candidate_identity, shape, fit_dir=fit_dir)

        with patch.object(measure, 'load_statistics', checked_loader):
            status = train.run(config, input_root / 'openwebtext_subset',
                               input_root / 'frozen-artifacts', smoke_dir,
                               runtime=runtime, micro=16, smoke_steps=4)
        return (status['status'] == 'completed' and status['step'] == 4
                and (smoke_dir / 'final.pt').is_file())

    return 0 if stage('k-smoke', smoke) else 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.input_root, args.output))
