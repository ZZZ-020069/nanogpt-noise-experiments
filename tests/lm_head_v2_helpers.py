"""Synthetic-only artifacts for training tests, never formal approval."""
from nanogpt_noise.artifacts import digest,save_checkpoint,read_json
from nanogpt_noise.lm_head import acceptance as a
from nanogpt_noise.lm_head.protocol import VERSION,code_identity
import torch

def synthetic_k(path,identity,stats):
    assert identity['tiny'] is True
    stats={**stats,'trace':stats['alpha']*(1-stats['pbar'].square().sum())*stats['B'].trace()}
    manifest=dict(schema='lh-curvature-artifacts-v2',approval_protocol=a.APPROVAL_PROTOCOL,identity='synthetic-test',files={'fit.pt':'synthetic-only-fit-hash'})
    manifest=dict(id=digest(manifest),**manifest)
    artifact=dict(schema='lm-head-K-v2',design=VERSION,input_id=identity['id'],
        initialization_hash=identity['initialization_tensor_hash'],shape=identity['shape'],code=code_identity()['sha256'],
        passed=True,test=True,statistics=stats,statistics_sha256=a.statistics_hash(stats),
        approval_protocol=a.APPROVAL_PROTOCOL,diagnostic_only=False,input_validation_bypassed=False,
        fit_manifest=manifest,fit_manifest_sha256=digest(manifest),fit_sha256='synthetic-only-fit-hash',sampling_manifest=dict(data_pool='synthetic-check'),
        k_approval=a.approval(numeric=True,geometry=True,trace=True,compatibility=True,fixed=True,curvature=True))
    save_checkpoint(path,artifact)
    return artifact

def freeze_synthetic_fit(path):
    ident=read_json(path/'identity.json');assert ident['test'] is True
    record=torch.load(path/'fit.pt',weights_only=True)
    record['fit_passed']=True;record['frozen_fit_id']=ident['id']
    record['sampling_stability']['curvature']['fit_block_stability_passed']=True
    record['k_approval']=a.approval(numeric=True,geometry=True,trace=True,compatibility=True,fixed=True,curvature=True)
    save_checkpoint(path/'fit.pt',record)
    manifest=read_json(path/'artifact-manifest.json')
    a.write_manifest(path,list(manifest['files']),ident['id'])
