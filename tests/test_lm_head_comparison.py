"""Synthetic metadata fixtures exercise the complete cross-directory validator."""
import shutil
import tempfile
from pathlib import Path
import unittest
from nanogpt_noise.artifacts import read_json,write_json,digest,file_hash
from nanogpt_noise.lm_head.comparison import compare_runs,source_identity,PROTECTED
from nanogpt_noise.lm_head.protocol import VERSION,CENTERS,configuration
from nanogpt_noise.search import propose,summarize
from tests.test_integration import fixture


def synthetic_tree(root,objectives,source,artifact):
    write_json(root/'lm_head_run.json',dict(design=VERSION,scope='lm_head_only',input_id=artifact['id'],
               code=source['sha256'],test=True,micro=2))
    for objective in objectives:
        for j,opt in enumerate(CENTERS):
            job=dict(index=j,optimizer=opt,node=0);base=root/objective/'jobs'/f'job_{j:04d}';records=[]
            for i in range(8):
                proposal=propose(records);cfg=configuration(objective,opt,0,proposal['x']);cfg['proposal']=proposal
                execution=dict(config=cfg,mode='test',artifact_id=artifact['id'],code=source['sha256'],
                               world=1,micro=2,target_steps=artifact['budget']['steps'])
                rid=digest(execution);loss=4.+proposal['x']**2+j*.01
                status=dict(run_id=rid,status='completed',step=artifact['budget']['steps'],loss=loss,
                            tokens=artifact['budget']['steps']*artifact['budget']['batch']*artifact['budget']['sequence'],
                            evaluations=[dict(step=artifact['budget']['steps'],val=loss)])
                c=base/f'candidate_{i:02d}'
                write_json(c/'metadata.json',dict(run_id=rid,execution=execution,artifact_identity=artifact,
                                                 environment=dict(python='synthetic',torch='synthetic',cuda=None)))
                write_json(c/'status.json',status)
                records.append(dict(**proposal,candidate=i,status='completed',loss=loss,lr=cfg['peak_lr'],train_objective=loss))
            write_json(base/'search.json',dict(job=job,objective=objective,**summarize(records)))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        inputs=self.root/'inputs';inputs.mkdir();_,artifacts=fixture(inputs)
        self.artifact=read_json(artifacts/'identity.json')
        repo=Path(__file__).resolve().parents[1];self.old=self.root/'old-code';self.new=self.root/'new-code'
        for dest in (self.old,self.new):
            for name in source_identity(repo)['files']:
                target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/name,target)
        p=self.old/'nanogpt_noise/lm_head/measure.py';p.write_bytes(p.read_bytes()+b'\n# synthetic old revision\n')
        self.g,self.tk=self.root/'g',self.root/'tk'
        synthetic_tree(self.g,('G',),source_identity(self.old),self.artifact)
        synthetic_tree(self.tk,('T','K'),source_identity(self.new),self.artifact)

    def tearDown(self):self.tmp.cleanup()
    def run_compare(self):
        return compare_runs(self.g,self.tk,self.root/'output',g_code_root=self.old,tk_code_root=self.new,test=True)
    def hashes(self):return {str(p):file_hash(p) for root in (self.g,self.tk) for p in root.rglob('*') if p.is_file()}

    def test_cross_version_complete_b8_readonly(self):
        before=self.hashes();r=self.run_compare()
        self.assertEqual(len(r['rows']),12);self.assertEqual(before,self.hashes())
        m=read_json(self.root/'output/comparison_manifest.json')
        self.assertNotEqual(m['code_identities']['G'],m['code_identities']['TK'])
        self.assertEqual(len(m['protected_files']),15)
        self.assertEqual(set(m['allowed_code_differences']),{'nanogpt_noise/lm_head/measure.py'})

    def test_protected_file_change_rejected(self):
        p=self.new/PROTECTED[0];p.write_bytes(p.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'protected training'):self.run_compare()

    def test_search_and_terminal_ce_tampering_rejected(self):
        p=next(self.tk.glob('T/jobs/job_*/search.json'));original=read_json(p)
        bad=read_json(p);bad['candidates'][0]['x']=999;write_json(p,bad)
        with self.assertRaisesRegex(ValueError,'proposal'):self.run_compare()
        write_json(p,original)
        p=p.parent/'candidate_00/status.json';bad=read_json(p);bad['evaluations'][-1]['val']+=1;write_json(p,bad)
        with self.assertRaisesRegex(ValueError,'validation CE'):self.run_compare()

    def test_input_mode_environment_missing_candidate_and_output_rejected(self):
        p=self.tk/'lm_head_run.json';orig=read_json(p)
        for key,value in [('input_id','bad'),('test',False),('micro',4),('diagnostic_only',True)]:
            write_json(p,dict(orig,**{key:value}))
            with self.assertRaises(ValueError):self.run_compare()
        write_json(p,orig)
        c=next(self.tk.glob('T/jobs/job_*/candidate_00/metadata.json'));bad=read_json(c);bad['environment']={};write_json(c,bad)
        with self.assertRaisesRegex(ValueError,'environment'):self.run_compare()
        with self.assertRaisesRegex(ValueError,'outside'):compare_runs(self.g,self.tk,self.g/'merged',test=True)


if __name__=='__main__':unittest.main()
