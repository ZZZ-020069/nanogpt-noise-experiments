"""Versioned pool selection. Fit and RTX pilot never generate confirm-v2 indices."""
import torch
from .acceptance import APPROVAL_PROTOCOL


def window_pool(length,sequence,count,mode,*,pilot=False,test=False,confirm=False):
    if mode not in ('fit','check'):raise ValueError('invalid pool mode')
    if mode=='check' and not pilot and not test and not confirm:
        raise ValueError('P-confirm-v2 requires explicit --confirm-v2 on H100 after freeze')
    if pilot and confirm:raise ValueError('pilot cannot open P-confirm-v2')
    reserve=max(count,16 if test else 128)
    seeds=[2026111401,2026111402]
    if mode=='check' and not pilot:seeds.append(903 if test else 2026120902)
    if test:seeds[:2]=[901,902]
    used=[];pools=[]
    # Fit only reserves its own pool; no held-out random generator is touched.
    if mode=='fit':seeds=seeds[:1]
    for seed in seeds:
        gen=torch.Generator(device='cpu').manual_seed(seed)
        positions=[]
        for _ in range(reserve*10000):
            at=int(torch.randint(length-sequence,(),generator=gen))
            if all(abs(at-other)>sequence for other in used):
                used.append(at);positions.append(at)
                if len(positions)==reserve:break
        if len(positions)!=reserve:raise ValueError('corpus too small for disjoint diagnostic pools')
        pools.append(positions)
    return pools[-1][:count]


def block_pool(vocab,width,count,mode,*,pilot=False,test=False,confirm=False):
    if pilot and confirm:raise ValueError('pilot cannot open P-confirm-v2')
    if mode=='check' and not pilot and not test and not confirm:
        raise ValueError('P-confirm-v2 block generation requires explicit authorization')
    seed=(911 if mode=='fit' else 912) if test else (2026111411 if mode=='fit' else 2026111412 if pilot else 2026120912)
    layouts=[(min(4,vocab),min(4,width)),(min(8,vocab),min(2,width))] if test else [(128,32),(512,8)]
    result=[]
    for layout,(r,c) in enumerate(layouts):
        gen=torch.Generator(device='cpu').manual_seed(seed+100*layout)
        for index in range(count):
            rows=torch.randperm(vocab,generator=gen)[:r].sort().values.tolist()
            cols=torch.randperm(width,generator=gen)[:c].sort().values.tolist()
            result.append(dict(pool=mode,layout=layout,index=index,rows=rows,cols=cols))
    return result


def manifest(mode,positions,blocks,*,pilot,test):
    return dict(protocol=APPROVAL_PROTOCOL,test=test,
                data_pool='synthetic-'+mode if test else 'P-fit' if mode=='fit' else 'P-check-legacy' if pilot else 'P-confirm-v2',
                diagnostic_only=pilot,windows=positions,blocks=blocks,
                fit_window_seed=901 if test else 2026111401,
                selected_window_seed=(901 if mode=='fit' else 902 if pilot else 903) if test else
                    (2026111401 if mode=='fit' else 2026111402 if pilot else 2026120902),
                selected_block_seed=(911 if mode=='fit' else 912) if test else
                    (2026111411 if mode=='fit' else 2026111412 if pilot else 2026120912),
                excluded_pilot_check_seed=902 if test else 2026111402)
