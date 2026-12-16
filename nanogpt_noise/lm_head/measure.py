"""Offline curvature workflow. Fit and held-out checks are separate commands."""
from dataclasses import asdict
from pathlib import Path
import math
import os
import re
import shlex
import sys
import tempfile
import time
import functools
import numpy as np
import torch
from ..artifacts import (read_json, write_json, save_checkpoint, file_hash,
                         tensor_hash, digest, lock)
from ..data import verify, batch
from ..input_bundle import verify_bundle
from ..model import Shape
from .model import HeadGPT
from .protocol import VERSION, Budget, code_identity, require_current_input, DEFAULT_MICRO, require_micro
from .curvature import (probabilities, gradient, trace, hessian_block,
                        statistics_block, sample_blocks, block_metrics,
                        inclusion_moments)
from .train import Runtime
from .diagnostics import compatible, singular_values, taylor_chunk, fixed_gradient_probe
from . import acceptance as accept
from . import sampling



def load_statistics(path, identity, shape, allow_test=False):
    return _load_statistics(path, identity, shape, allow_test=allow_test)


def _load_statistics(path, identity, shape, *, allow_test=False, registered_pilot=False):
    expected_pool = ('P-check-legacy' if registered_pilot else
                     'synthetic-check' if allow_test else 'P-confirm-v2')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if (artifact.get('schema') != 'lm-head-K-v2'
            or artifact.get('approval_protocol') != accept.APPROVAL_PROTOCOL
            or artifact.get('diagnostic_only') is not registered_pilot
            or artifact.get('input_validation_bypassed') is not False
            or artifact.get('design') != VERSION
            or artifact.get('input_id') != identity['id']
            or artifact.get('initialization_hash') != identity['initialization_tensor_hash']
            or artifact.get('shape') != asdict(shape)
            or artifact.get('code') != code_identity()['sha256']
            or artifact.get('passed') is not True
            or artifact.get('test') != allow_test):
        raise ValueError('K statistics must pass fit and held-out checks for this input/code/mode')
    stats = artifact['statistics']
    if stats['B'].shape != (shape.n_embd, shape.n_embd) or stats['pbar'].shape != (shape.vocab_size,):
        raise ValueError('statistics shape mismatch')
    if not all(torch.isfinite(stats[k]).all() for k in ('B', 'pbar', 'alpha')):
        raise ValueError('nonfinite statistics')
    if not accept.statistics_validity(stats)['passed']:
        raise ValueError('K statistics violate numeric/probability/trace constraints')
    if artifact.get('statistics_sha256') != accept.statistics_hash(stats):
        raise ValueError('K statistics hash mismatch')
    manifest = artifact.get('fit_manifest', {})
    manifest_id = manifest.get('id')
    if (not manifest_id or manifest_id != digest({k:v for k,v in manifest.items() if k!='id'})
            or artifact.get('fit_manifest_sha256') != digest(manifest)
            or manifest.get('approval_protocol') != accept.APPROVAL_PROTOCOL
            or artifact.get('fit_sha256') != manifest.get('files',{}).get('fit.pt')
            or not artifact.get('fit_sha256')
            or not artifact.get('k_approval',{}).get('passed')
            or artifact.get('k_approval',{}).get('protocol') != accept.APPROVAL_PROTOCOL
            or artifact.get('k_approval',{}).get('failed_checks') != []
            or not all(artifact.get('k_approval',{}).get(k) is True for k in
                       ('numeric_passed','geometry_passed','trace_passed','compatibility_passed',
                        'fixed_gradient_checks_passed','curvature_stability_passed'))
            or artifact.get('sampling_manifest',{}).get('data_pool') != expected_pool):
        raise ValueError('K frozen fit/confirmation provenance mismatch')
    return stats


def probe_windows(length, sequence, count, tiny=False):
    """Nested prefixes; reserve the complete fit pool before drawing check."""
    reserve = max(count, 16 if tiny else 128)
    used, pools = [], {}
    for name, seed in [('fit', 2026111401), ('check', 2026111402)]:
        gen = torch.Generator().manual_seed(seed)
        positions = []
        for _ in range(reserve*10000):
            at = int(torch.randint(length-sequence, (), generator=gen))
            if all(abs(at-other) > sequence for other in used):
                used.append(at)
                positions.append(at)
                if len(positions) == reserve:
                    break
        if len(positions) != reserve:
            raise ValueError('corpus too small for disjoint diagnostic window pools')
        pools[name] = positions[:count]
    return pools


def _statistics(b, pbar, t, n):
    b, pbar, t = b/n, pbar/n, t/n
    denominator = (1-pbar.square().sum())*b.trace()
    if denominator <= 0:
        raise ValueError('degenerate curvature')
    return dict(B=b.cpu(), pbar=pbar.cpu(), alpha=(t/denominator).cpu(), trace=t.cpu())


def preserve_cpu_rng(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        # Model construction is CPU-random before loading frozen weights.
        # Measurement has no global CUDA random draws (dropout is zero).
        with torch.random.fork_rng(devices=[]):
            return fn(*args, **kwargs)
    return wrapped


@preserve_cpu_rng
def measure(input_root, output, mode='fit', *, tokens=accept.TOKENS, count=None,
            fit_dir=None, checkpoint=None, chunk_tokens=64, micro=DEFAULT_MICRO, test=False,
            pilot_legacy_input=False, pilot_registered_input=False, confirm_v2=False):
    require_micro(micro,test)
    started = time.monotonic()
    count = (2 if checkpoint else accept.FIT_BLOCKS if mode=='fit' else accept.CHECK_BLOCKS) if count is None else count
    if pilot_legacy_input and pilot_registered_input:
        raise ValueError('select a single pilot input mode')
    pilot = pilot_legacy_input or pilot_registered_input
    if pilot and (test or confirm_v2):
        raise ValueError('pilot requires real inputs and cannot open P-confirm-v2')
    root, output = Path(input_root).resolve(), Path(output).resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError('diagnostic output and inputs must be separate trees')
    data, artifacts = root/'openwebtext_subset', root/'frozen-artifacts'
    ident = verify(data, artifacts)
    if ident['tiny'] != test:
        raise ValueError('tiny fixtures and formal diagnostic modes cannot mix')
    if not test:
        if not pilot_legacy_input:
            verify_bundle(root)
            require_current_input(ident)
        expected_count = 2 if checkpoint else accept.FIT_BLOCKS if mode=='fit' else accept.CHECK_BLOCKS
        if tokens != accept.TOKENS or count != expected_count:
            raise ValueError('v2 requires 131072 tokens, 10 fit/5 check blocks (2 for drift)')
    if mode=='check' and not test and not pilot and not confirm_v2:
        raise ValueError('formal confirmation requires explicit --confirm-v2 on H100')
    if mode not in ('fit', 'check'):
        raise ValueError('mode must be fit or check')
    if mode == 'check' and (not fit_dir or count != (2 if checkpoint else 5)):
        raise ValueError('held-out check requires a frozen fit and the prescribed block count')
    budget, shape = Budget(**ident['budget']), Shape(**ident['shape'])
    budget.accumulations(1,micro)
    if tokens % (2*budget.sequence) or tokens <= 0 or chunk_tokens < 1 or micro < 1:
        raise ValueError('probe tokens must be a positive multiple of sequence length')
    rt = Runtime(cpu=test)
    if rt.world != 1:
        raise ValueError('offline measurement is single-device')
    if mode=='check' and not test and not pilot and 'H100' not in torch.cuda.get_device_name(rt.device):
        raise ValueError('P-confirm-v2 is reserved for H100; select a pilot input mode')
    model = HeadGPT(shape)
    model.load_state_dict(torch.load(artifacts/'initial.pt', weights_only=True, map_location='cpu'))
    if tensor_hash(model.named_parameters()) != ident['initialization_tensor_hash']:
        raise ValueError('initialization hash mismatch')
    model.activate_head()
    frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    frozen_hash = tensor_hash(frozen)
    source_hash = None
    if checkpoint:
        source_hash = file_hash(checkpoint)
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state.get('input_id') != ident['id'] or state.get('backbone_hash') != frozen_hash:
            raise ValueError('checkpoint is not a Head-only checkpoint for these inputs')
        with torch.no_grad():
            model.lm_head.weight.copy_(state['head'])
    model.to(rt.device).eval()
    # Confirm sampling is deliberately below the frozen-fit validation, not here.
    parent_manifest = None
    if mode == 'check':
        parent_manifest = accept.verify_manifest(fit_dir)
        parent_precheck = torch.load(Path(fit_dir)/'fit.pt',weights_only=True,map_location='cpu')
        fit_identity = read_json(Path(fit_dir)/'identity.json')
        if (parent_precheck.get('approval_protocol') != accept.APPROVAL_PROTOCOL
                or parent_precheck.get('diagnostic_only') != pilot
                or parent_precheck.get('input_validation_bypassed') != pilot_legacy_input
                or parent_precheck.get('statistics_sha256') != accept.statistics_hash(parent_precheck['statistics'])
                or parent_precheck.get('frozen_fit_id') != fit_identity['id'] and checkpoint is None
                or parent_precheck.get('fit_passed') is not True and checkpoint is None
                or parent_precheck.get('input_id') != ident['id']
                or parent_precheck.get('code') != code_identity()['sha256']):
            raise ValueError('held-out check requires compatible intact frozen v2 fit')
        if not test and not pilot and checkpoint is None:
            accept.claim_confirmation(fit_dir,output,parent_manifest)
    positions = sampling.window_pool(ident['lengths']['train'],budget.sequence,tokens//budget.sequence,
                                    mode,pilot=pilot,test=test,confirm=confirm_v2)
    chosen = sampling.block_pool(shape.vocab_size,shape.n_embd,count,mode,
                                 pilot=pilot,test=test,confirm=confirm_v2)
    sampling_manifest = sampling.manifest(mode,positions,chosen,pilot=pilot,test=test)
    environment = dict(torch=str(torch.__version__),cuda=torch.version.cuda,
                       device='cpu' if test else torch.cuda.get_device_name(rt.device),
                       tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                       tf32_cudnn=torch.backends.cudnn.allow_tf32)

    execution = dict(design=VERSION, input_id=ident['id'], code=code_identity()['sha256'],
                     approval_protocol=accept.APPROVAL_PROTOCOL,diagnostic_only=pilot,
                     input_validation_bypassed=pilot_legacy_input,sampling_manifest=sampling_manifest,environment=environment,
                     source_checkpoint_sha256=source_hash, mode=mode, tokens=tokens,
                     blocks=chosen, windows=positions, test=test, chunk_tokens=chunk_tokens,
                     micro=micro, torch=str(torch.__version__), cuda=torch.version.cuda,
                     fit_sha256=file_hash(Path(fit_dir)/'fit.pt') if mode=='check' else None)
    run_id = digest(execution)
    parent = None
    if mode == 'check':
        parent = torch.load(Path(fit_dir)/'fit.pt',weights_only=True,map_location='cpu')
        if (parent['input_id'] != ident['id'] or parent['code'] != code_identity()['sha256']
                or parent['source_checkpoint_sha256'] != source_hash
                or parent['tokens'] != tokens or (not parent['fit_passed'] and source_hash is None)
                or parent['test'] != test):
            raise ValueError('held-out check requires a compatible passing frozen fit')
    with lock(output):
        if (output/'identity.json').exists():
            if read_json(output/'identity.json')['id'] != run_id:
                raise ValueError('diagnostic output is bound to different inputs/settings')
            if (output/'report.json').exists():
                accept.verify_manifest(output)
                return read_json(output/'report.json')
        elif any(p.name not in ('.lock', '.lease') for p in output.iterdir()):
            raise ValueError('refusing a nonempty unregistered diagnostic directory')
        write_json(output/'identity.json', dict(id=run_id, **execution))
        array = np.memmap(data/'train.bin', dtype='<u2', mode='r')
        hs, ys = [], []
        try:
            with torch.no_grad():
                for begin in range(0, len(positions), micro):
                    x, y = batch(array, positions[begin:begin+micro], budget.sequence, rt.device)
                    with rt.autocast():
                        h = model.features(x)
                    hs.append(h.float().flatten(0, 1).cpu())
                    ys.append(y.flatten().cpu())
        finally:
            array._mmap.close()
        h, y = torch.cat(hs), torch.cat(ys)
        save_checkpoint(output/'features.pt', dict(h=h, y=y, windows=positions, input_id=ident['id']))
        w = model.lm_head.weight.detach().double()
        blocks = [torch.zeros(len(b['rows'])*len(b['cols']), len(b['rows'])*len(b['cols']),
                              dtype=torch.float64, device=rt.device) for b in chosen]
        bsum = torch.zeros(shape.n_embd, shape.n_embd, dtype=torch.float64, device=rt.device)
        psum = torch.zeros(shape.vocab_size, dtype=torch.float64, device=rt.device)
        gsum = torch.zeros_like(w)
        tsum = torch.zeros((), dtype=torch.float64, device=rt.device)
        tgsum = torch.zeros_like(w)
        losses = dict(real=0.,initial=0.,taylor=0.)
        w0 = model.reference_head.double()
        prefix_size = tokens//2
        prefix = None
        done = 0
        while done < tokens:
            end = min(tokens, done+chunk_tokens)
            if done < prefix_size < end:
                end = prefix_size
            x = h[done:end].to(rt.device, dtype=torch.float64)
            target = y[done:end].to(rt.device)
            p = probabilities(x, w)
            n = len(x)
            bsum += x.T @ x
            psum += p.sum(0)
            tsum += trace(x, p)*n
            gsum += gradient(x, p, target)*n
            diagnostics = taylor_chunk(x,target,w,w0)
            tgsum += diagnostics['taylor_gradient']*n
            for key in losses:
                losses[key] += float(diagnostics[key])*n/tokens
            for definition, value in zip(chosen, blocks):
                value += hessian_block(x, p, definition['rows'], definition['cols'])*n
            done = end
            if done == prefix_size:
                prefix = dict(g=(gsum/done).cpu(), bsum=bsum.cpu().clone(),
                              psum=psum.cpu().clone(), tsum=tsum.cpu().clone(),
                              blocks=[(value/done).cpu().clone() for value in blocks])
            print(f'curvature {mode}: {done}/{tokens} tokens', flush=True)
        stats = _statistics(bsum, psum, tsum, tokens)
        g = (gsum/tokens).cpu()
        half_a = _statistics(prefix['bsum'],prefix['psum'],prefix['tsum'],tokens//2)
        half_b = _statistics(bsum.cpu()-prefix['bsum'],psum.cpu()-prefix['psum'],tsum.cpu()-prefix['tsum'],tokens//2)
        curvature_stability = accept.curvature_split(half_a,half_b,stats)
        if mode == 'check':
            comparison = parent['statistics']
        else:
            comparison = stats
        reports, layout_errors = [], {0: [], 1: []}
        stable = {0: [], 1: []}
        for index, (definition, total) in enumerate(zip(chosen, blocks)):
            block = (total/tokens).cpu()
            gs = g[definition['rows']][:, definition['cols']]
            metrics, eigen = block_metrics(block, gs)
            r, c = len(definition['rows']),len(definition['cols'])
            row_ids = torch.arange(r).repeat_interleave(c)
            cross = row_ids[:,None] != row_ids[None,:]
            energy = float(block.square().sum())
            metrics['cross_row_energy_fraction'] = float(block[cross].square().sum())/energy if energy else None
            metrics['diagonal_quantiles'] = torch.quantile(block.diag(),torch.tensor(
                [0.,.05,.5,.95,1.],dtype=torch.float64)).tolist()
            estimate = statistics_block(comparison, definition['rows'], definition['cols'])
            scale = float(torch.linalg.vector_norm(block))
            discrepancy = float(torch.linalg.vector_norm(block-estimate))
            error = discrepancy/scale if scale else (0. if discrepancy==0 else float('inf'))
            layout_errors[definition['layout']].append(error)
            changes = {}
            half_metrics=[]
            for half_block in (prefix['blocks'][index],2*block-prefix['blocks'][index]):
                eig = torch.linalg.eigvalsh((half_block+half_block.T)/2)
                half_metrics.append(dict(trace=float(half_block.trace()),maximum=float(eig[-1]),
                                         second_moment=float(half_block.square().sum())))
            for key in ('trace','maximum','second_moment'):
                changes[key]=accept.relative_difference(abs(half_metrics[0][key]-half_metrics[1][key]),metrics[key])
            stable[definition['layout']].append(all(changes[k] is not None and changes[k]<=lim
                                                   for k,lim in [('trace',.1),('maximum',.1),('second_moment',.2)]))
            directions=accept.direction_metrics(block,estimate,gs,definition['layout'],definition['index'])
            item = dict(**definition, metrics=metrics, relative_error=error, changes=changes,
                        half_metrics=half_metrics,directional_curvature_diagnostics=directions,
                        full_parameter_moments=inclusion_moments(block, definition['rows'],
                            definition['cols'], shape.vocab_size, shape.n_embd))
            reports.append(item)
            save_checkpoint(output/f'block-{index:02d}.pt',
                            dict(definition=definition, hessian=block, gradient=gs, eigenvalues=eigen,half_a=prefix['blocks'][index]))
        norm = float(torch.linalg.vector_norm(g))
        gradient_stability = accept.gradient_split(prefix['g'],g)
        block_stability = {layout:dict(passed_count=sum(values),count=len(values),
                          required=math.ceil(.8*len(values))) for layout,values in stable.items()}
        block_fit_passed = all(v['passed_count']>=v['required'] for v in block_stability.values())
        if mode=='check':
            block_fit_passed = parent['sampling_stability']['curvature']['fit_block_stability_passed']
        curvature_stability.update(block_half_stability=block_stability,
                                   fit_block_stability_passed=block_fit_passed)
        stability = curvature_stability['global_passed'] and block_fit_passed
        curvature_stability['passed']=stability
        sampling_stability=dict(curvature=curvature_stability,gradient=gradient_stability,
                                half_tokens=tokens//2,half_windows=tokens//(2*budget.sequence))
        geometry = all(float(torch.quantile(torch.tensor(v,dtype=torch.float64),.5)) <= .2
                       and max(v) <= .5 for v in layout_errors.values())
        compatibility = compatible(comparison, g)
        statistics_checks=accept.statistics_validity(comparison)
        numeric = statistics_checks['passed'] and all(r['metrics']['psd'] and r['metrics']['symmetry_error'] <= 1e-10 for r in reports)
        trace_error = abs(float(comparison['trace']-stats['trace']))/float(stats['trace'])
        indices = torch.load(artifacts/'windows.pt',weights_only=True,map_location='cpu')
        fixed = fixed_gradient_probe(model,data,indices,budget,rt,micro,comparison,mode,test,
                                     chunk_tokens=chunk_tokens)
        write_json(output/'fixed-gradients.json',fixed)
        k_approval=accept.approval(numeric=numeric,geometry=geometry,trace=trace_error<=.1,
                                    compatibility=compatibility['passed'],fixed=fixed['passed'],curvature=stability)
        passed=k_approval['passed']
        if source_hash is not None:
            passed = numeric  # Later points measure drift, not eligibility of the initial proxy.
        error_g = float(torch.linalg.vector_norm(g-tgsum.cpu()/tokens))
        error_l = abs(losses['real']-losses['taylor'])
        displacement = float(torch.linalg.vector_norm(w-w0))
        moment_summary = {}
        for layout in (0,1):
            selected = [b['full_parameter_moments'] for b in reports if b['layout']==layout]
            moment_summary[layout] = {}
            for key in ('trace','second_moment'):
                values = torch.tensor([b[key] for b in selected],dtype=torch.float64)
                moment_summary[layout][key] = dict(mean=float(values.mean()),
                    std=float(values.std()) if len(values)>1 else None,
                    minimum=float(values.min()),maximum=float(values.max()))
            moment = moment_summary[layout]['second_moment']['mean']
            moment_summary[layout]['effective_rank_plugin'] = float(stats['trace'])**2/moment if moment else None
        spectral_precision={layout:accept.precision(
            [b['full_parameter_moments']['second_moment'] for b in reports if b['layout']==layout],stats['trace'])
            for layout in (0,1)}
        fit_scale = dict(action='fixed_budget',blocks_per_layout=count,tokens=tokens,adaptive=False)
        if source_hash is not None:
            k_approval['passed']=False
            k_approval['failed_checks'].append('trajectory_drift_not_approval')
        frozen_fit_id = run_id if mode == 'fit' and passed and source_hash is None else None
        report = dict(id=run_id, mode=mode, input_id=ident['id'], tokens=tokens, test=test,
                      trace=float(stats['trace']), trace_relative_error=trace_error,
                      gradient_norm=norm, sampling_stability=sampling_stability,
                      legacy_half_vs_full=gradient_stability['legacy_half_vs_full'],stability_passed=stability,
                      k_approval=k_approval,spectral_moment_precision=spectral_precision,
                      directional_curvature_diagnostics=accept.directional_summary(reports),
                      statistics_checks=statistics_checks,approval_protocol=accept.APPROVAL_PROTOCOL,
                      diagnostic_only=pilot,input_validation_bypassed=pilot_legacy_input,
                      geometry_passed=geometry, compatibility=compatibility, numeric_passed=numeric,
                      fixed_gradient_checks_passed=fixed['passed'],
                      gradient_singular_values=singular_values(g), moments_by_layout=moment_summary,
                      fit_scale=fit_scale, frozen_fit_id=frozen_fit_id,
                      taylor=dict(**losses,displacement=displacement,absolute_loss_error=error_l,
                          relative_loss_change_error=error_l/abs(losses['real']-losses['initial'])
                            if abs(losses['real']-losses['initial'])>1e-12 else None,
                          absolute_gradient_error=error_g,
                          relative_gradient_error=error_g/norm if norm>1e-12 else None),
                      elapsed_seconds=time.monotonic()-started,
                      purpose='trajectory_drift' if source_hash else 'initial_proxy_acceptance',
                      passed=passed, blocks=reports,
                      inference='Block spectra are local; weighted moments target this fixed empirical Hessian.')
        record = dict(design=VERSION, code=code_identity()['sha256'], input_id=ident['id'],
                      initialization_hash=ident['initialization_tensor_hash'], shape=asdict(shape),
                      source_checkpoint_sha256=source_hash, tokens=tokens, test=test,
                      statistics=stats,statistics_sha256=accept.statistics_hash(stats),
                      sampling_manifest=sampling_manifest,sampling_stability=sampling_stability,
                      approval_protocol=accept.APPROVAL_PROTOCOL,diagnostic_only=pilot,
                      input_validation_bypassed=pilot_legacy_input,environment=environment,k_approval=k_approval,
                      fit_passed=passed, fit_scale=fit_scale,
                      frozen_fit_id=frozen_fit_id)
        if mode == 'fit':
            save_checkpoint(output/'fit.pt', record)
        elif passed and source_hash is None:
            save_checkpoint(output/('K-pilot.pt' if pilot else 'K-approved.pt'), dict(
                schema='lm-head-K-v2', **{k: parent[k] for k in ('design','code','input_id',
                'initialization_hash','shape','test','statistics','statistics_sha256')}, passed=True,
                approval_protocol=accept.APPROVAL_PROTOCOL,diagnostic_only=pilot,
                input_validation_bypassed=pilot_legacy_input,sampling_manifest=sampling_manifest,
                environment=environment,k_approval=k_approval,fit_manifest=parent_manifest,
                fit_manifest_sha256=digest(parent_manifest),
                fit_sha256=file_hash(Path(fit_dir)/'fit.pt'), check_id=run_id))
        write_json(output/'report.json', report)
        required=['identity.json','report.json','features.pt','fixed-gradients.json']
        required += [f'block-{i:02d}.pt' for i in range(len(chosen))]
        if mode=='fit':required.append('fit.pt')
        elif passed and source_hash is None:required.append('K-pilot.pt' if pilot else 'K-approved.pt')
        accept.write_manifest(output,required,run_id)
        return read_json(output/'report.json')


_ACTIVE_K_RE = re.compile(r'^\s*(?:export\s+)?K_STATISTICS=(.*)$')
_COMMENT_K_RE = re.compile(r'^\s*#\s*(?:export\s+)?K_STATISTICS=.*$')


def _parse_env_value(raw):
    raw = raw.strip()
    if not raw or raw.startswith('#'):
        return ''
    try:
        tokens = shlex.split(raw, comments=True, posix=True)
        return tokens[0] if tokens else ''
    except ValueError:
        return raw.strip('"\'')


def sync_k_statistics_env(env_file, statistics_path, *, checkpoint=None, report=None, force=False):
    """Persist approved initial K-approved.pt into a sourced .env file without touching drift checks."""
    if not env_file or checkpoint is not None:
        return 'skipped'
    if report is not None and (report.get('diagnostic_only') or not report.get('passed') or report.get('purpose') != 'initial_proxy_acceptance'):
        return 'skipped'
    env_path, stats_path = Path(env_file), Path(statistics_path)
    if not env_path.is_file() or not stats_path.is_file():
        return 'skipped'
    resolved = str(stats_path.resolve())
    export_line = f'export K_STATISTICS={shlex.quote(resolved)}'
    text = env_path.read_text(encoding='utf8')
    lines = text.splitlines(keepends=True)

    active_idx = None
    existing_val = ''
    comment_idx = None
    for idx, line in enumerate(lines):
        m = _ACTIVE_K_RE.match(line.rstrip('\r\n'))
        if m:
            active_idx = idx
            existing_val = _parse_env_value(m.group(1))
            break
        if comment_idx is None and _COMMENT_K_RE.match(line.rstrip('\r\n')):
            comment_idx = idx

    if active_idx is not None and existing_val:
        if os.path.normcase(str(Path(existing_val).resolve())) == os.path.normcase(resolved):
            return 'unchanged'
        if not force:
            print(f'[env-sync] K_STATISTICS already active in {env_path}; keeping {existing_val} (set LH_FORCE_K_ENV=1 to overwrite).',
                  file=sys.stderr)
            return 'preserved'

    target_idx = active_idx if active_idx is not None else comment_idx
    if target_idx is not None:
        eol = '\r\n' if lines[target_idx].endswith('\r\n') else ('\n' if lines[target_idx].endswith('\n') else '')
        lines[target_idx] = export_line + (eol or '\n')
    else:
        if lines and not lines[-1].endswith(('\n', '\r')):
            lines[-1] = lines[-1] + '\n'
        lines.append(export_line + '\n')

    mode = env_path.stat().st_mode
    fd, tmp_name = tempfile.mkstemp(prefix='.env-sync-', dir=str(env_path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf8', newline='') as handle:
            handle.write(''.join(lines))
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, env_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    print(f'[env-sync] Updated K_STATISTICS={resolved} in {env_path}', file=sys.stderr)
    return 'updated'
