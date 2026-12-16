"""Read-only validation and comparison of old G and new T/K result trees."""
import csv
import math
import io
from pathlib import Path
from dataclasses import asdict
from ..artifacts import read_json,write_json,digest,file_hash,atomic
from ..search import propose,summarize
from .protocol import VERSION,Budget,CENTERS,configuration,require_current_input
from .analyze import report,ranking,compare

PROTECTED = tuple('nanogpt_noise/'+n+'.py' for n in
    ('data','model','noise','optim','protocol','search','storage','artifacts','input_bundle')) + tuple(
    'nanogpt_noise/lm_head/'+n+'.py' for n in ('model','train','kernels','runner','protocol','telemetry'))
ALLOWED = {'nanogpt_noise/lm_head/'+n+'.py' for n in
           ('__main__','measure','curvature','diagnostics','acceptance','sampling','comparison','preflight','analyze','colab_prepare_k')}
ALLOWED.add('docs/nanogpt_experiment_design.md')  # Included in identity, never consumed as training configuration.


def source_identity(root):
    root=Path(root)
    files=list((root/'nanogpt_noise').glob('*.py'))+list((root/'nanogpt_noise/lm_head').glob('*.py'))
    files+=list((root/'docs').glob('nanogpt_experiment_design.md'))
    hashes={p.relative_to(root).as_posix():file_hash(p) for p in sorted(files)}
    if not set(PROTECTED).issubset(hashes):raise ValueError('source checkout missing protected training files')
    return dict(sha256=digest(hashes),files=hashes)


def checked_root(root,objectives,source,*,test):
    root=Path(root);ident=read_json(root/'lm_head_run.json')
    if (ident.get('design')!=VERSION or ident.get('scope')!='lm_head_only' or ident.get('test')!=test
            or ident.get('code')!=source['sha256'] or ident.get('diagnostic_only',False)):
        raise ValueError('run identity/provenance mismatch')
    if not test and ident.get('micro')!=16:raise ValueError('formal micro must be 16')
    if source['sha256']!=digest(source['files']):raise ValueError('source manifest digest mismatch')
    sources={'lm_head_run.json':file_hash(root/'lm_head_run.json')}
    envs=[];budgets=[]
    expected=set((o,opt) for o in objectives for opt in CENTERS)
    found=set()
    for objective in objectives:
        for path in sorted((root/objective/'jobs').glob('job_*/search.json')):
            search=read_json(path);job=search['job']
            if job['node']!=0:continue
            key=(objective,job['optimizer'])
            if key not in expected or key in found:raise ValueError('duplicate/unexpected clean job')
            if search.get('objective')!=objective or len(search.get('candidates',[]))!=8:
                raise ValueError('complete B=8 clean candidates required')
            found.add(key);records=[]
            for i,item in enumerate(search['candidates']):
                proposal=propose(records)
                if item.get('candidate')!=i or any(item.get(k)!=v for k,v in proposal.items()):
                    raise ValueError('search proposal replay mismatch')
                c=path.parent/f'candidate_{i:02d}'
                metadata=read_json(c/'metadata.json');status=read_json(c/'status.json')
                execution=metadata['execution'];cfg=execution['config'];artifact=metadata['artifact_identity']
                if digest({k:v for k,v in artifact.items() if k!='id'})!=artifact['id']:
                    raise ValueError('candidate input manifest edited')
                if not test:require_current_input(artifact)
                config=configuration(objective,job['optimizer'],0,proposal['x'])
                if (any(cfg.get(k)!=v for k,v in config.items()) or cfg.get('proposal')!=proposal
                        or cfg.get('diagnostic_only',False) or cfg.get('input_validation_bypassed',False)):
                    raise ValueError('candidate training configuration mismatch')
                if (metadata.get('diagnostic_only',False) or execution['code']!=ident['code']
                        or execution['artifact_id']!=ident['input_id'] or artifact['id']!=ident['input_id']
                        or execution['mode']!=('test' if test else 'formal') or execution['micro']!=ident['micro']
                        or execution['target_steps']!=artifact['budget']['steps']
                        or metadata['run_id']!=digest(execution) or status['run_id']!=metadata['run_id']
                        or item['status']!=status['status'] or item.get('loss')!=status.get('loss')
                        or item['lr']!=cfg['peak_lr']):
                    raise ValueError('candidate identity/status mismatch')
                if status['status'] not in ('completed','numerical_failure'):
                    raise ValueError('nonterminal candidate')
                if status['status']=='completed' and status['step']!=artifact['budget']['steps']:
                    raise ValueError('candidate did not complete the registered budget')
                if status['status']=='completed':
                    evaluations=status.get('evaluations',[])
                    if (not evaluations or evaluations[-1].get('step')!=status['step']
                            or evaluations[-1].get('val')!=status['loss']
                            or not isinstance(status['loss'],(int,float)) or not math.isfinite(status['loss'])):
                        raise ValueError('terminal real validation CE does not match the saved evaluation')
                if status['tokens']!=status['step']*artifact['budget']['batch']*artifact['budget']['sequence']:
                    raise ValueError('candidate token/step mismatch')
                env=metadata.get('environment',{})
                if not env or any(k not in env for k in ('torch','cuda','python')):
                    raise ValueError('candidate software environment missing')
                if not test and not any(env.get(k) for k in ('gpu','device_name','gpu_name')):
                    raise ValueError('candidate hardware environment missing')
                envs.append(env);budgets.append(artifact['budget'])
                for f in (c/'metadata.json',c/'status.json'):
                    sources[f.relative_to(root).as_posix()]=file_hash(f)
                records.append(item)
            recomputed=summarize(records)
            if any(search.get(k)!=v for k,v in recomputed.items()):
                raise ValueError('search summary/winner/boundary mismatch')
            sources[path.relative_to(root).as_posix()]=file_hash(path)
    if found!=expected:raise ValueError('all four optimizers and eight candidates per selected objective required')
    if any(b!=budgets[0] for b in budgets):raise ValueError('inconsistent candidate budgets')
    return dict(identity=ident,sources=sources,environments=envs,budget=budgets[0],
                rows=[r for r in report(root,write=False)['rows'] if r['objective'] in objectives and r['node']==0])


def compare_runs(g_root,tk_root,output,*,g_code_root=None,tk_code_root=None,
                 g_environment=None,tk_environment=None,test=False):
    g_root,tk_root,output=(Path(x).resolve() for x in (g_root,tk_root,output))
    for root in (g_root,tk_root):
        if output==root or root in output.parents or output in root.parents:
            raise ValueError('comparison output must be outside and not contain either source tree')
    current=Path(__file__).resolve().parents[2]
    baseline=current/'docs/experiments/lm-head-only/20261209-accept-v2/reference-code-58c7511.json'
    old=source_identity(g_code_root) if g_code_root else read_json(baseline)
    new=source_identity(tk_code_root or current)
    for name in PROTECTED:
        if old['files'].get(name)!=new['files'].get(name) or name not in old['files']:
            raise ValueError('option A rejected: protected training file changed: '+name)
    differences={k:dict(old=old['files'].get(k),new=new['files'].get(k))
                 for k in old['files'].keys()|new['files'].keys() if old['files'].get(k)!=new['files'].get(k)}
    if set(differences)-ALLOWED:raise ValueError('unapproved code differences: '+str(sorted(set(differences)-ALLOWED)))
    g=checked_root(g_root,('G',),old,test=test);tk=checked_root(tk_root,('T','K'),new,test=test)
    if any(g['identity'][k]!=tk['identity'][k] for k in ('input_id','design','scope','micro','test')) or g['budget']!=tk['budget']:
        raise ValueError('six-condition comparison rejected: input/protocol/budget mismatch')
    if not test and g['budget']!=asdict(Budget()):raise ValueError('formal budget differs from v1.8')
    manifest=dict(schema='lh-cross-run-comparison-v2',g_root=str(g_root),tk_root=str(tk_root),test=test,
                  code_identities=dict(G=old['sha256'],TK=new['sha256']),protected_files={k:new['files'][k] for k in PROTECTED},
                  allowed_code_differences=differences,input_id=g['identity']['input_id'],budget=g['budget'],
                  micro=g['identity']['micro'],B=8,grad_clip=0,metric='terminal_real_validation_ce',
                  environments=dict(G=g['environments'],TK=tk['environments']),
                  sources=dict(G=g['sources'],TK=tk['sources']),
                  disclosure='Old G was observed before the curvature acceptance revision. G sources were read only; no identities were rewritten.')
    for label,path in [('G',g_environment),('TK',tk_environment)]:
        if path:manifest.setdefault('additional_environment',{})[label]=dict(value=read_json(path),sha256=file_hash(path))
    rows=g['rows']+tk['rows']
    ranks={o:ranking({r['optimizer']:r['ce'] for r in rows if r['objective']==o}) for o in ('G','T','K')}
    result=dict(rows=rows,rankings=ranks,G_to_T=compare(ranks['G'],ranks['T']),T_to_K=compare(ranks['T'],ranks['K']),
                manifest_sha256=digest(manifest),metric='terminal_real_validation_ce',test=test)
    # Recheck consumed bytes before committing outputs; no source directory is written.
    for root,values in [(g_root,g['sources']),(tk_root,tk['sources'])]:
        if any(file_hash(root/name)!=sha for name,sha in values.items()):raise ValueError('source changed during comparison')
    write_json(output/'comparison_manifest.json',manifest);write_json(output/'comparison.json',result)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic(output/'comparison.csv',lambda f:f.write(stream.getvalue().encode('utf-8-sig')))
    return result
