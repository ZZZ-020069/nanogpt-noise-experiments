"""Explicit RTX development harness. Never creates or reads P-confirm-v2.

Legacy input bypasses exist only inside scoped mocks in this diagnostic process;
the production train/model/kernels modules remain byte-for-byte unchanged.
"""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch
from ..artifacts import read_json,write_json,file_hash,tensor_hash,digest,environment
from ..data import verify,batch
from ..model import Shape
from ..noise import inject
from . import acceptance as accept
from . import measure as measurement
from . import train,kernels
from .model import HeadGPT
from .protocol import configuration,code_identity,Budget,CENTERS


def pilot_statistics(path,identity,shape,allow_test=False):
    """Only the opt-in harness may use numeric fit statistics without approval."""
    path=Path(path);accept.verify_manifest(path.parent)
    a=torch.load(path,map_location='cpu',weights_only=True)
    if (allow_test or a.get('test') or not a.get('diagnostic_only')
            or not a.get('input_validation_bypassed')
            or a.get('input_id')!=identity['id'] or a.get('code')!=code_identity()['sha256']
            or a.get('approval_protocol')!=accept.APPROVAL_PROTOCOL
            or a.get('statistics_sha256')!=accept.statistics_hash(a['statistics'])
            or a['statistics']['B'].shape!=(shape.n_embd,shape.n_embd)
            or a['statistics']['pbar'].shape!=(shape.vocab_size,)
            or not accept.statistics_validity(a['statistics'])['passed']):
        raise ValueError('invalid legacy pilot statistics')
    return a['statistics']


def exact_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(exact_tree(x,y) for x,y in zip(a,b))
    return a==b


def relative(a,b):
    return float(torch.linalg.vector_norm((a-b).double()))/max(float(torch.linalg.vector_norm(b.double())),1e-30)


def result_code(r2,rng,r3=None):
    passed=r2.get('fit_passed') is True and r2.get('check_passed') is True and rng.get('passed') is True
    if r3 is not None:passed=passed and r3.get('passed') is True
    return 0 if passed else 3


def rng_signature(root,ident,device):
    """Exercise actual batch and noise functions with local seeds, no global draw."""
    indices=torch.load(root/'frozen-artifacts/windows.pt',map_location='cpu',weights_only=True)
    array=np.memmap(root/'openwebtext_subset/train.bin',dtype='<u2',mode='r')
    try:x,y=batch(array,indices['train'][0][:16],1024,device)
    finally:array._mmap.close()
    p=torch.nn.Parameter(torch.ones((50304,768),device=device));p.grad=torch.full_like(p,.125)
    cfg=configuration('T','sgd',10,0)
    inject([('lm_head.weight',p)],cfg['sigma1'],cfg['sigma2'],3)
    return dict(batch=tensor_hash([('x',x),('y',y)]),noise=tensor_hash([('noisy',p.grad)]),
                cpu=torch.random.get_rng_state().clone(),cuda=torch.cuda.get_rng_state(device).clone())


def kernel_check(root,out,ident,stats,rt):
    """Same frozen feature batches, full 32 x 16 accumulation for every path."""
    model=HeadGPT(Shape(**ident['shape']))
    model.load_state_dict(torch.load(root/'frozen-artifacts/initial.pt',map_location='cpu',weights_only=True))
    model.activate_head('K',stats).to(rt.device).eval()
    if not kernels.triton_ready(rt.device):raise RuntimeError('triton_ready=False')
    indices=torch.load(root/'frozen-artifacts/windows.pt',map_location='cpu',weights_only=True)
    array=np.memmap(root/'openwebtext_subset/train.bin',dtype='<u2',mode='r');features=[]
    try:
        with torch.no_grad(),rt.autocast():
            for positions in indices['train'][0].split(16):
                x,y=batch(array,positions,1024,rt.device)
                features.append((model.features(x).cpu(),y.cpu()))
    finally:array._mmap.close()
    if len(features)!=32:raise ValueError('R3 requires 32 full micro batches')
    feature_hash=tensor_hash([(f'h{i}',h) for i,(h,y) in enumerate(features)])
    gen=torch.Generator(device='cpu').manual_seed(2026120922)
    direction=torch.randn(model.lm_head.weight.shape,generator=gen,dtype=torch.float32)
    direction/=torch.linalg.vector_norm(direction.double()).float()
    direction=direction.to(rt.device)
    def execute(objective,path):
        model.zero_grad(set_to_none=True);model.objective=objective
        total=torch.zeros((),device=rt.device,dtype=torch.float64)
        grad=torch.zeros_like(model.lm_head.weight) if path!='autograd' else None
        for h,y in features:
            h,y=h.to(rt.device),y.to(rt.device)
            with rt.autocast():
                if path=='autograd':loss=model.loss_from_features(h,y,objective)
                else:
                    model.use_triton_kernels=(path=='fused')
                    loss,dz=model.forward_fast_chunk(h,y,32,objective)
                    model.backward_fast_chunk(h,dz,grad)
            total+=loss.detach().double()/32
            if path=='autograd':(loss/32).backward()
        if path=='autograd':grad=model.lm_head.weight.grad
        elif objective=='K':total,grad=model.finalize_K_step(grad,total)
        rt.check([('kernel_gradient',grad),('kernel_loss',total)])
        return float(total),grad.detach().cpu().clone()
    reports=[];g0=None
    for distance in (0,50,500):
        with torch.no_grad():model.lm_head.weight.copy_(model.reference_head+distance*direction)
        actual=float(torch.linalg.vector_norm((model.lm_head.weight-model.reference_head).double()))
        if distance==0:g0=execute('G','autograd')[1]
        for objective in ('T','K'):
            start=time.monotonic()
            lf,gf=execute(objective,'fused');lp,gp=execute(objective,'fallback');la,ga=execute(objective,'autograd')
            row=dict(objective=objective,requested_displacement=distance,actual_displacement=actual,
                     fused_loss=lf,fallback_loss=lp,autograd_loss=la,
                     fused_fallback_gradient=relative(gf,gp),fused_autograd_gradient=relative(gf,ga),
                     fused_fallback_loss=abs(lf-lp)/max(abs(lp),1e-30),
                     g0_gradient=relative(gf,g0) if distance==0 else None,seconds=time.monotonic()-start)
            row['passed']=(row['fused_fallback_gradient']<=5e-3 and row['fused_fallback_loss']<=1e-3
                           and row['fused_autograd_gradient']<=2e-2
                           and (row['g0_gradient'] is None or row['g0_gradient']<=2e-2))
            reports.append(row)
            write_json(out/'kernel.json',dict(diagnostic_only=True,feature_hash=feature_hash,
                micro=16,accumulations=32,rows=reports,passed=all(r['passed'] for r in reports)))
            print('R3 kernel '+json.dumps(row),flush=True)
            del gf,gp,ga
    del model,features,direction,g0
    gc.collect();torch.cuda.empty_cache()
    return all(r['passed'] for r in reports)


def training_check(root,out,ident,stat_path,rt):
    result=[];resumes=[]
    def one(objective,opt,node,x,name,pause=None):
        cfg=configuration(objective,opt,node,x)
        cfg.update(diagnostic_only=True,input_validation_bypassed=True,pilot_protocol=accept.APPROVAL_PROTOCOL)
        if objective=='K':cfg['statistics']=str(stat_path)
        path=out/name
        with patch.object(train,'verify_bundle',return_value=None),patch.object(train,'require_current_input',return_value=None),patch.object(measurement,'load_statistics',pilot_statistics):
            status=train.run(cfg,root/'openwebtext_subset',root/'frozen-artifacts',path,
                             micro=16,runtime=rt,smoke_steps=4,pause_after=pause)
        write_json(path/'pilot.json',dict(diagnostic_only=True,input_validation_bypassed=True,
                   approved_for_training=False,reason='Legacy development smoke, scoped verifier bypass; production loader unchanged.'))
        gc.collect();torch.cuda.empty_cache()
        return status,path
    # One predeclared high-LR group satisfies all four recipes; no LR selection here.
    for objective in ('T','K'):
        for opt in CENTERS:
            status,path=one(objective,opt,0,1,f'{objective}-{opt}-high-lr')
            state=torch.load(path/'final.pt',map_location='cpu',weights_only=True) if (path/'final.pt').exists() else None
            row=dict(objective=objective,optimizer=opt,node=0,exponent=1,status=status,
                     final_exists=state is not None,head_finite=state is not None and bool(torch.isfinite(state['head']).all()),
                     eval_sequences=ident['budget']['eval_sequences'],eval_tail=ident['budget']['eval_sequences']%16)
            row['passed']=status['status']=='completed' and row['head_finite'] and status['step']==4
            result.append(row);del state
            write_json(out/'short-training.json',dict(diagnostic_only=True,runs=result))
        for opt in ('muon','adamw','sgd'):
            whole,wp=one(objective,opt,10,0,f'{objective}-{opt}-noise-whole')
            paused,rp=one(objective,opt,10,0,f'{objective}-{opt}-noise-resume',pause=2)
            resumed,_=one(objective,opt,10,0,f'{objective}-{opt}-noise-resume')
            a=torch.load(wp/'final.pt',map_location='cpu',weights_only=True)
            b=torch.load(rp/'final.pt',map_location='cpu',weights_only=True)
            checks={key:exact_tree(a[key],b[key]) for key in ('head','optimizer','step','tokens','evaluations')}
            checks['paused_at_two']=paused['step']==2 and paused['status']=='infrastructure_failure'
            checks['completed']=whole['status']==resumed['status']=='completed'
            row=dict(objective=objective,optimizer=opt,node=10,checks=checks,passed=all(checks.values()))
            resumes.append(row);del a,b
            write_json(out/'noisy-resume.json',dict(diagnostic_only=True,runs=resumes))
            print('R3 resume '+json.dumps(row),flush=True)
    return all(r['passed'] for r in result+resumes)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--pilot-legacy-input',action='store_true',required=True)
    parser.add_argument('--stage',choices=['all','r2','r3'],default='all')
    args=parser.parse_args(argv)
    root,out=Path(args.input_root).resolve(),Path(args.output).resolve()
    if root==out or root in out.parents or out in root.parents:raise ValueError('separate pilot output required')
    os.environ['NANOGPT_SWANLAB']='0';torch.set_num_threads(8)
    rt=train.Runtime()
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(rt.device):raise ValueError('this pilot harness requires RTX PRO 6000')
    if torch.cuda.device_count()!=1:raise ValueError('expose exactly one independently verified idle GPU')
    if not kernels.triton_ready(rt.device):raise RuntimeError('triton_ready=False')
    ident=verify(root/'openwebtext_subset',root/'frozen-artifacts')
    shape=Shape(**ident['shape'])
    if ident['tiny'] or (shape.n_layer,shape.n_head,shape.n_embd,shape.vocab_size,shape.block_size)!=(12,12,768,50304,1024):
        raise ValueError('real 124M inputs required')
    execution=dict(code=code_identity(),input_id=ident['id'],diagnostic_only=True,input_validation_bypassed=True,
                   protocol=accept.APPROVAL_PROTOCOL,environment=environment(rt.device),
                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),stage=args.stage)
    if (out/'preflight-identity.json').exists():
        old=read_json(out/'preflight-identity.json')
        if old['code']!=execution['code'] or old['input_id']!=ident['id']:raise ValueError('pilot output identity changed')
    else:write_json(out/'preflight-identity.json',execution)
    start=time.monotonic();before=rng_signature(root,ident,rt.device)
    fit_dir,check_dir=out/'fit',out/'check'
    if args.stage in ('all','r2'):
        fit=measurement.measure(root,fit_dir,pilot_legacy_input=True)
        checked=measurement.measure(root,check_dir,'check',fit_dir=fit_dir,pilot_legacy_input=True) if fit['passed'] else None
        after=rng_signature(root,ident,rt.device)
        rng={k:exact_tree(before[k],after[k]) for k in before}
        write_json(out/'rng-isolation.json',dict(checks=rng,passed=all(rng.values()),
                   scope='Actual full R2 measurement between identical frozen batch and complete-Head noise calls.'))
        write_json(out/'R2.json',dict(fit_passed=fit['passed'],check_passed=checked['passed'] if checked else None,
                   check_opened=checked is not None,confirm_v2_opened=False,diagnostic_only=True,
                   elapsed_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(rt.device)))
    if args.stage in ('all','r3'):
        r3_start=time.monotonic()
        stats=pilot_statistics(fit_dir/'fit.pt',ident,Shape(**ident['shape']))
        rejected=False
        try:measurement.load_statistics(fit_dir/'fit.pt',ident,Shape(**ident['shape']))
        except ValueError:rejected=True
        # Numeric harness can use a rejected fit for bug diagnosis, never formal K approval.
        kernel_passed=kernel_check(root,out,ident,stats,rt)
        training_passed=training_check(root,out,ident,fit_dir/'fit.pt',rt) if kernel_passed else None
        write_json(out/'R3.json',dict(kernel_passed=kernel_passed,training_passed=training_passed,
                   formal_loader_rejected_pilot=rejected,diagnostic_only=True,confirm_v2_opened=False,
                   passed=kernel_passed and training_passed is True and rejected,
                   elapsed_seconds=time.monotonic()-r3_start))
        if not kernel_passed or not training_passed or not rejected:return 3
    return result_code(read_json(out/'R2.json'),read_json(out/'rng-isolation.json'),
                       read_json(out/'R3.json') if args.stage in ('all','r3') else None)


if __name__=='__main__':
    try:code=main()
    except (accept.CacheIncomplete,OSError,RuntimeError) as exc:
        import traceback
        traceback.print_exc();print('PREFLIGHT infrastructure failure: '+repr(exc),flush=True);code=75
    except (ValueError,KeyError,TypeError) as exc:
        import traceback
        traceback.print_exc();print('PREFLIGHT config/input rejected: '+repr(exc),flush=True);code=2
    raise SystemExit(code)
