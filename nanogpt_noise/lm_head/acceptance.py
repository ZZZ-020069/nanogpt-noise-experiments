"""LM Head K eligibility and separate diagnostic precision."""
import math
import json
import statistics
from pathlib import Path
import torch
from ..artifacts import digest, file_hash, read_json, tensor_hash, write_json

APPROVAL_PROTOCOL = 'LH-K-ACCEPT-v2.1'
TOKENS = 131072
FIT_BLOCKS = 10
CHECK_BLOCKS = 5


class CacheIncomplete(ValueError):
    """Infrastructure failure: recompute in a fresh output, never adopt partial files."""


def relative_difference(absolute, denominator):
    a, d = float(absolute), abs(float(denominator))
    if not math.isfinite(a) or not math.isfinite(d):
        return None
    return a/d if d > 0 else (0. if a == 0 else None)


def precision(values, trace_value):
    values = [float(v) for v in values]
    n = len(values)
    finite = bool(n) and all(math.isfinite(v) for v in values)
    mean = statistics.mean(values) if finite else None
    std = statistics.stdev(values) if finite and n >= 2 else None
    valid = std is not None and mean > 0
    cv, se, rse = (std/abs(mean), std/math.sqrt(n), std/math.sqrt(n)/abs(mean)) if valid else (None, None, None)
    if valid and not all(math.isfinite(v) for v in (cv, se, rse)):
        cv, se, rse, valid = None, None, None, False
    return dict(n=n, mean=mean, sample_std=std, cv=cv, se=se, rse=rse,
                minimum=min(values) if finite else None, maximum=max(values) if finite else None,
                effective_rank_plugin=float(trace_value)**2/mean if mean and mean > 0 else None,
                status=('measured' if rse <= .30 else 'imprecise_rse_gt_30pct') if valid else 'undefined',
                caveat='Conditional parameter-sampling SE for a fixed empirical Hessian; not a population-data error bound.')


def gradient_split(a, full):
    a, full = a.double(), full.double()
    b = 2*full-a
    an, bn, fn = (float(torch.linalg.vector_norm(t)) for t in (a, b, full))
    absolute = float(torch.linalg.vector_norm(a-b))
    return dict(gradient_cosine_half_half=float((a*b).sum())/(an*bn) if an*bn else None,
                half_a_norm=an, half_b_norm=bn, full_norm=fn,
                half_norm_rel_diff=relative_difference(abs(an-bn), fn),
                half_mean_rel_diff=relative_difference(absolute, 2*fn),
                absolute_difference=absolute,
                legacy_half_vs_full=dict(cosine=float((a*full).sum())/(an*fn) if an*fn else None,
                    norm_relative_change=relative_difference(abs(an-fn), fn)))


def statistics_validity(stats):
    result = dict(passed=False)
    try:
        b, p, alpha, trace = (stats[k].detach().double().cpu() for k in ('B','pbar','alpha','trace'))
        if b.ndim != 2 or b.shape[0] != b.shape[1] or p.ndim != 1 or alpha.numel()!=1 or trace.numel()!=1:
            return dict(passed=False, reason='statistics_shape')
        if not all(bool(torch.isfinite(t).all()) for t in (b,p,alpha,trace)):
            return dict(passed=False, reason='nonfinite_statistics')
        norm = float(torch.linalg.vector_norm(b))
        symmetry = relative_difference(torch.linalg.vector_norm(b-b.T), norm)
        ev = torch.linalg.eigvalsh((b+b.T)/2)
        maximum, minimum = float(ev[-1]), float(ev[0])
        predicted = float(alpha*(1-p.square().sum())*b.trace())
        trace_error = relative_difference(abs(predicted-float(trace)), trace)
        result.update(B_symmetry_error=symmetry, B_minimum=minimum, B_maximum=maximum,
                      probability_sum_error=abs(float(p.sum())-1), probability_minimum=float(p.min()),
                      alpha=float(alpha), trace=float(trace), trace_consistency_relative_error=trace_error)
        result['passed'] = bool(symmetry is not None and symmetry<=1e-10 and maximum>=0
            and minimum>=-1e-8*maximum and float(p.min())>=0 and abs(float(p.sum())-1)<=1e-10
            and float(alpha)>0 and float(trace)>0 and trace_error is not None and trace_error<=1e-10)
    except (KeyError, TypeError, RuntimeError, AttributeError, IndexError):
        result['reason']='invalid_statistics'
    return result


def curvature_split(a, b, full):
    metrics = dict(B_half_rel_diff=relative_difference(torch.linalg.vector_norm(a['B']-b['B']),
                        torch.linalg.vector_norm(full['B'])),
                   pbar_half_l1_diff=float((a['pbar']-b['pbar']).abs().sum()),
                   alpha_half_rel_diff=relative_difference(abs(float(a['alpha']-b['alpha'])),full['alpha']),
                   trace_half_rel_diff=relative_difference(abs(float(a['trace']-b['trace'])),full['trace']))
    raw = {name: value if value is not None and math.isfinite(value) else None
           for name, value in metrics.items()}
    half = {name: value / 2 if value is not None else None for name, value in raw.items()}
    threshold = .05
    return dict(**raw, raw_half_diff=raw, half_mean_rel_diff=half,
                half_mean_rel_diff_threshold=threshold,
                global_passed=all(value is not None and value <= threshold for value in half.values()))


def approval(*, numeric, geometry, trace, compatibility, fixed, curvature):
    checks=dict(numeric_passed=bool(numeric), geometry_passed=bool(geometry), trace_passed=bool(trace),
                compatibility_passed=bool(compatibility), fixed_gradient_checks_passed=bool(fixed),
                curvature_stability_passed=bool(curvature))
    return dict(passed=all(checks.values()),protocol=APPROVAL_PROTOCOL,**checks,
                failed_checks=[k for k,v in checks.items() if not v])


def direction_metrics(h, k, g, layout, index):
    h, k, g = h.double(), k.double(), g.double().flatten()
    gen=torch.Generator(device='cpu').manual_seed(2026120921+1000*layout+index)
    random=torch.randn(g.shape,generator=gen,dtype=torch.float64)
    result={}
    for name,v in [('gradient',g),('random',random)]:
        norm=float(torch.linalg.vector_norm(v))
        if not norm:
            result[name]=None
            continue
        v=v/norm
        hv,kv=h@v,k@v
        absolute=float(torch.linalg.vector_norm(hv-kv));denom=float(torch.linalg.vector_norm(hv))
        qh,qk=float(v@hv),float(v@kv)
        result[name]=dict(operator_absolute_error=absolute,operator_relative_error=absolute/denom if denom>1e-15 else None,
                          quadratic_true=qh,quadratic_proxy=qk,quadratic_absolute_error=abs(qh-qk),
                          quadratic_relative_error=abs(qh-qk)/abs(qh) if abs(qh)>1e-15 else None)
    return dict(seed=2026120921+1000*layout+index,directions=result)


def directional_summary(blocks):
    result={}
    for layout in (0,1):
        result[layout]={}
        for direction in ('gradient','random'):
            result[layout][direction]={}
            for metric in ('operator_relative_error','quadratic_relative_error'):
                values=[b['directional_curvature_diagnostics']['directions'][direction][metric]
                        for b in blocks if b['layout']==layout and
                        b['directional_curvature_diagnostics']['directions'][direction] is not None]
                values=[v for v in values if v is not None]
                result[layout][direction][metric]=dict(n=len(values),median=statistics.median(values) if values else None,
                                                       maximum=max(values) if values else None)
    return result


def statistics_hash(stats):
    return tensor_hash([(k,stats[k].detach().cpu()) for k in ('B','pbar','alpha','trace')])


def claim_confirmation(fit_dir,output,fit_manifest):
    """One logical confirmation per frozen fit; same-output infrastructure retry only."""
    path=Path(fit_dir)/'confirmation-v2-claim.json'
    value=dict(protocol=APPROVAL_PROTOCOL,fit_manifest_sha256=digest(fit_manifest),
               output=str(Path(output).resolve()))
    try:
        with path.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,sort_keys=True,indent=2);stream.flush()
    except FileExistsError:
        if read_json(path)!=value:
            raise ValueError('this frozen fit already claimed its single confirmation; do not change output or rerun to select a result')
    return value


def write_manifest(directory, files, identity):
    directory=Path(directory)
    value=dict(schema='lh-curvature-artifacts-v2',approval_protocol=APPROVAL_PROTOCOL,identity=identity,
               files={name:file_hash(directory/name) for name in sorted(files)})
    write_json(directory/'artifact-manifest.json',dict(id=digest(value),**value))


def verify_manifest(directory):
    directory=Path(directory)
    try:
        manifest=read_json(directory/'artifact-manifest.json')
        if manifest['id']!=digest({k:v for k,v in manifest.items() if k!='id'}):
            raise ValueError('manifest digest mismatch')
        identity=read_json(directory/'identity.json');report=read_json(directory/'report.json')
        if (manifest.get('approval_protocol')!=APPROVAL_PROTOCOL
                or identity.get('approval_protocol')!=APPROVAL_PROTOCOL
                or identity['id']!=digest({k:v for k,v in identity.items() if k!='id'})
                or manifest['identity']!=identity['id'] or report['id']!=identity['id']):
            raise ValueError('manifest identity mismatch')
        required={'identity.json','report.json','features.pt','fixed-gradients.json'}
        required.update(f'block-{i:02d}.pt' for i in range(len(identity['blocks'])))
        if identity['mode']=='fit':required.add('fit.pt')
        elif report['passed'] and identity['source_checkpoint_sha256'] is None:
            required.add('K-pilot.pt' if identity['diagnostic_only'] else 'K-approved.pt')
        if not required.issubset(manifest['files']):raise ValueError('missing manifest entries')
        for name,sha in manifest['files'].items():
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file() or file_hash(path)!=sha:
                raise ValueError('missing or changed artifact: '+name)
        return manifest
    except (OSError,KeyError,TypeError,ValueError) as exc:
        raise CacheIncomplete('curvature cache incomplete/corrupt; use a fresh output to recompute the entire measurement: '+str(exc)) from exc
