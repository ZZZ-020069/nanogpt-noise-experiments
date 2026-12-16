import os,subprocess,tempfile,unittest
from pathlib import Path
from tests.test_lm_head_shell import BASH


@unittest.skipUnless(BASH,'Bash required')
class V2Shell(unittest.TestCase):
    def invoke(self,action,**extra):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'python-stub';p.write_text('#!/usr/bin/env bash\nprintf "CALL %s\\n" "$*"\n',encoding='utf-8');p.chmod(0o755)
            env={**os.environ,'PYTHON':p.as_posix(),'INPUT_ROOT':'/input','LH_RUN_ROOT':'/new-tk','GPUS':'1','NANOGPT_SWANLAB':'0','K_STATISTICS':'/approved.pt',**extra}
            return subprocess.run([BASH,'scripts/run_lm_head_v2.sh',action],cwd=Path(__file__).resolve().parents[1],env=env,capture_output=True,text=True)
    def test_tk_only_and_resume(self):
        for action in ('t-smoke','k-smoke','t-clean','k-clean','t-resume','k-resume','smoke-tk','clean-tk'):
            with self.subTest(action=action):
                r=self.invoke(action);self.assertEqual(r.returncode,0,r.stderr)
                self.assertNotIn('--objective G',r.stdout);self.assertNotIn('--phase grid',r.stdout)
        for action in ('g-clean','grid','clean-all','formal-all'):
            self.assertEqual(self.invoke(action).returncode,2)
    def test_k_absent_still_runs_t(self):
        r=self.invoke('clean-tk',K_STATISTICS='')
        self.assertEqual(r.returncode,3);self.assertIn('--objective T',r.stdout);self.assertNotIn('--objective K',r.stdout)
    def test_missing_configuration_and_monitoring_are_distinct(self):
        self.assertEqual(self.invoke('t-clean',INPUT_ROOT='').returncode,2)
        self.assertEqual(self.invoke('t-clean',LH_RUN_ROOT='').returncode,2)
        self.assertEqual(self.invoke('t-clean',NANOGPT_SWANLAB='1',SWANLAB_API_KEY='').returncode,75)
