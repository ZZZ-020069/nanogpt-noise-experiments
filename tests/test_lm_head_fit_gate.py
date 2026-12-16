"""Independent numerical and workflow checks for LH-K-ACCEPT-v2.1."""
import contextlib,io,math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from nanogpt_noise.artifacts import read_json,save_checkpoint
from nanogpt_noise.lm_head import acceptance as a,sampling
from nanogpt_noise.lm_head.measure import measure,load_statistics
from nanogpt_noise.model import Shape
from tests.test_integration import fixture
from tests.lm_head_v2_helpers import synthetic_k,freeze_synthetic_fit

class Statistics(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_known_cv_se_rse_and_undefined(self):
        p=a.precision([1,3],4)
        self.assertAlmostEqual(p['sample_std'],math.sqrt(2));self.assertAlmostEqual(p['cv'],1/math.sqrt(2))
        self.assertAlmostEqual(p['se'],1.);self.assertAlmostEqual(p['rse'],.5)
        self.assertEqual(p['status'],'imprecise_rse_gt_30pct')
        for values in [[],[1],[0,0],[-1,-2],[1,float('nan')],[1,float('inf')]]:
            self.assertEqual(a.precision(values,4)['status'],'undefined');self.assertIsNone(a.precision(values,4)['rse'])

    def test_high_cv_not_k_failure_and_more_blocks_improve_se(self):
        p=a.precision([1,1,10]*10,4);q=a.precision([1,1,10],4)
        self.assertGreater(p['cv'],1);self.assertLess(p['rse'],q['rse'])
        self.assertTrue(a.approval(numeric=True,geometry=True,trace=True,compatibility=True,fixed=True,curvature=True)['passed'])
        self.assertFalse(a.approval(numeric=True,geometry=False,trace=True,compatibility=True,fixed=True,curvature=True)['passed'])
        self.assertEqual(a.precision([1]*10,4)['status'],'measured')

    def test_disjoint_halves_and_zero_direction(self):
        d=a.gradient_split(torch.tensor([1.,0.]),torch.tensor([.5,.5]))
        self.assertEqual(d['gradient_cosine_half_half'],0)
        self.assertAlmostEqual(d['legacy_half_vs_full']['cosine'],1/math.sqrt(2))
        self.assertAlmostEqual(d['half_mean_rel_diff'],1.)
        z=a.gradient_split(torch.zeros(2),torch.zeros(2))
        self.assertIsNone(z['gradient_cosine_half_half']);self.assertEqual(z['absolute_difference'],0)

    def test_directional_response_explicit_matrix_and_null(self):
        h=torch.diag(torch.tensor([2.,4.],dtype=torch.float64));k=2*h
        out=a.direction_metrics(h,k,torch.tensor([1.,0.]),0,0)['directions']['gradient']
        self.assertEqual(out['operator_relative_error'],1.);self.assertEqual(out['quadratic_relative_error'],1.)
        self.assertIsNone(a.direction_metrics(h,k,torch.zeros(2),0,0)['directions']['gradient'])
        out=a.direction_metrics(h*0,h*0,torch.ones(2),0,0)['directions']['gradient']
        self.assertIsNone(out['operator_relative_error']);self.assertEqual(out['operator_absolute_error'],0)

    def test_statistics_legality(self):
        s=dict(B=torch.eye(2,dtype=torch.float64),pbar=torch.tensor([.25,.75],dtype=torch.float64),
               alpha=torch.tensor(2.,dtype=torch.float64),trace=torch.tensor(1.5,dtype=torch.float64))
        self.assertTrue(a.statistics_validity(s)['passed'])
        for bad in [dict(alpha=torch.tensor(0.)),dict(trace=torch.tensor(1.)),dict(pbar=torch.tensor([-.1,1.1])),
                    dict(B=torch.tensor([[1.,1.],[0.,1.]])),dict(B=torch.diag(torch.tensor([-1.,2.])) )]:
            self.assertFalse(a.statistics_validity({**s,**bad})['passed'])

    def test_synthetic_pool_exclusion_and_rng(self):
        state=torch.random.get_rng_state()
        fit=sampling.window_pool(10000,8,16,'fit',test=True)
        old=sampling.window_pool(10000,8,16,'check',test=True,pilot=True)
        confirm=sampling.window_pool(10000,8,16,'check',test=True)
        self.assertTrue(all(abs(x-y)>8 for x in confirm for y in fit+old))
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        with self.assertRaises(ValueError):sampling.window_pool(10000,8,16,'check',pilot=True,confirm=True)
        with self.assertRaises(ValueError):sampling.block_pool(64,16,5,'check',pilot=True,confirm=True)
        with self.assertRaises(ValueError):sampling.window_pool(10000,8,16,'check')

    def test_half_curvature_thresholds(self):
        scalar = lambda value: torch.tensor(value, dtype=torch.float64)
        full = dict(B=scalar(1), pbar=scalar([.5, .5]), alpha=scalar(1), trace=scalar(1))
        left = dict(B=scalar(1.04), pbar=scalar([.52, .48]), alpha=scalar(1.04), trace=scalar(1.04))
        right = dict(B=scalar(.96), pbar=scalar([.48, .52]), alpha=scalar(.96), trace=scalar(.96))
        result = a.curvature_split(left, right, full)
        self.assertTrue(result['global_passed'])
        for key in ('B_half_rel_diff', 'pbar_half_l1_diff', 'alpha_half_rel_diff', 'trace_half_rel_diff'):
            self.assertAlmostEqual(result['raw_half_diff'][key], .08)
            self.assertAlmostEqual(result['half_mean_rel_diff'][key], .04)
            self.assertEqual(result[key], result['raw_half_diff'][key])
        for key in full:
            too_large = scalar([.55, .45]) if key == 'pbar' else scalar(1.07)
            with self.subTest(key=key):
                self.assertFalse(a.curvature_split({**left, key: too_large}, right, full)['global_passed'])
        exact = {**full, 'B': scalar(20)}
        self.assertTrue(a.curvature_split({**exact, 'B': scalar(21)}, {**exact, 'B': scalar(19)}, exact)['global_passed'])
        for bad in (0., float('nan'), float('inf')):
            result = a.curvature_split(left, right, {**full, 'B': scalar(bad)})
            self.assertIsNone(result['half_mean_rel_diff']['B_half_rel_diff'])
            self.assertFalse(result['global_passed'])

    def test_registered_pilot_rejects_confirmation_before_reading_inputs(self):
        with patch('nanogpt_noise.lm_head.measure.verify') as verify:
            with self.assertRaisesRegex(ValueError,'cannot open P-confirm-v2'):
                measure('unused','unused','check',pilot_registered_input=True,confirm_v2=True)
            verify.assert_not_called()

    def test_registered_pilot_requires_bundle_verification_before_sampling(self):
        from dataclasses import asdict
        from nanogpt_noise.lm_head.protocol import Budget
        identity = dict(tiny=False, budget=asdict(Budget()))
        with patch('nanogpt_noise.lm_head.measure.verify',return_value=identity), \
             patch('nanogpt_noise.lm_head.measure.verify_bundle',side_effect=ValueError('unregistered')) as verify, \
             patch('nanogpt_noise.lm_head.sampling.window_pool') as pool:
            with self.assertRaisesRegex(ValueError,'unregistered'):
                measure('unused-in','unused-out',pilot_registered_input=True)
            verify.assert_called_once()
            pool.assert_not_called()

    def test_confirmation_claim_is_single_output_without_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m={'synthetic_manifest':'no real seeds used'}
            self.assertEqual(a.claim_confirmation(root,root/'check',m),a.claim_confirmation(root,root/'check',m))
            with self.assertRaises(ValueError):a.claim_confirmation(root,root/'other-check',m)

    def test_pilot_aggregate_cannot_hide_r2_or_rng_failure(self):
        from nanogpt_noise.lm_head.preflight import result_code
        r2=dict(fit_passed=True,check_passed=True);rng=dict(passed=True);r3=dict(passed=True)
        self.assertEqual(result_code(r2,rng,r3),0)
        self.assertEqual(result_code(dict(r2,fit_passed=False),rng,r3),3)
        self.assertEqual(result_code(dict(r2,check_passed=None),rng,r3),3)
        self.assertEqual(result_code(r2,dict(passed=False),r3),3)
        self.assertEqual(result_code(r2,rng,dict(passed=False)),3)

class ArtifactGate(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.inputs=self.root/'inputs';self.inputs.mkdir()
        data,art=fixture(self.inputs);data.rename(self.inputs/'openwebtext_subset');art.rename(self.inputs/'frozen-artifacts')
        self.ident=read_json(self.inputs/'frozen-artifacts/identity.json')

    def fitted(self):
        output=self.root/'fit'
        with contextlib.redirect_stdout(io.StringIO()):r=measure(self.inputs,output,tokens=128,micro=2,test=True)
        return output,r

    def test_report_cache_rng_and_corruption(self):
        state=torch.random.get_rng_state();out,r=self.fitted()
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertEqual(len(r['blocks']),20);self.assertEqual(r['approval_protocol'],a.APPROVAL_PROTOCOL)
        self.assertEqual(r['fit_scale']['action'],'fixed_budget')
        self.assertEqual(r,measure(self.inputs,out,tokens=128,micro=2,test=True))
        (out/'block-00.pt').unlink()
        with self.assertRaisesRegex(ValueError,'incomplete/corrupt'):measure(self.inputs,out,tokens=128,micro=2,test=True)

    def test_bad_fit_never_opens_check(self):
        out,r=self.fitted();record=torch.load(out/'fit.pt',weights_only=True)
        record['fit_passed']=False;record['frozen_fit_id']=None;save_checkpoint(out/'fit.pt',record)
        with patch('nanogpt_noise.lm_head.sampling.window_pool') as call:
            with self.assertRaises(ValueError):measure(self.inputs,self.root/'check','check',fit_dir=out,tokens=128,micro=2,test=True)
            call.assert_not_called()

    def test_frozen_fit_unchanged_by_check(self):
        from nanogpt_noise.artifacts import file_hash
        out,r=self.fitted();freeze_synthetic_fit(out);before=file_hash(out/'fit.pt')
        with contextlib.redirect_stdout(io.StringIO()):checked=measure(self.inputs,self.root/'check','check',fit_dir=out,tokens=128,micro=2,test=True)
        self.assertEqual(file_hash(out/'fit.pt'),before);self.assertEqual(len(checked['blocks']),10)
        a.verify_manifest(self.root/'check')

    def test_loader_rejects_pilot_and_bad_numeric(self):
        shape=Shape(**self.ident['shape']);p=self.root/'k.pt'
        stats=dict(B=torch.eye(shape.n_embd,dtype=torch.float64),pbar=torch.ones(shape.vocab_size,dtype=torch.float64)/shape.vocab_size,alpha=torch.tensor(1.,dtype=torch.float64))
        original=synthetic_k(p,self.ident,stats);load_statistics(p,self.ident,shape,allow_test=True)
        for changed in [dict(diagnostic_only=True),dict(input_validation_bypassed=True),dict(approval_protocol='LH-K-ACCEPT-v2')]:
            save_checkpoint(p,{**original,**changed})
            with self.assertRaises(ValueError):load_statistics(p,self.ident,shape,allow_test=True)
        original['statistics']['pbar'][0]=-1;original['statistics_sha256']=a.statistics_hash(original['statistics']);save_checkpoint(p,original)
        with self.assertRaises(ValueError):load_statistics(p,self.ident,shape,allow_test=True)

    def test_cli_failure_no_sync(self):
        from nanogpt_noise.lm_head.__main__ import main
        with patch('nanogpt_noise.lm_head.__main__.measure',return_value={'passed':False}),patch('nanogpt_noise.lm_head.__main__.sync_k_statistics_env') as sync,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['curvature','--input-root','unused','--output','unused']),3);sync.assert_not_called()

if __name__=='__main__':unittest.main()
