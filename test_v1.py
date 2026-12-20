import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from market import DAYS, Market, SCORE
import selection as sel
from strategies import StrategyBook
from v1_audit import audit
from v1_controls import random_plan
from v1_search import OUT, END, SPANS, WINDOWS, SEEDS, simulator, targets, search


class CloseoutChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = Market.load()
        cls.book = StrategyBook(cls.market)
        cls.pool = targets(cls.market,cls.book)
        cls.run_model = staticmethod(simulator(cls.market))

    def test_random_prefix_and_time_bound(self):
        windows = [np.ones((i-WINDOWS[i][0],8)) for i,j in SPANS if i>=SCORE]
        first = random_plan(SEEDS[0],7,windows)
        windows[-1] *= 100
        changed = random_plan(SEEDS[0],7,windows)
        np.testing.assert_array_equal(first[:SPANS[-1][0]],changed[:SPANS[-1][0]])
        windows[0] = windows[0][:-1]
        with self.assertRaises(ValueError):
            random_plan(SEEDS[0],7,windows)

    def test_all_scoring_targets(self):
        combined,_,picks = search(self.run_model,self.pool)
        saved = json.loads(Path('strategy-selections.json').read_text())
        self.assertEqual(picks.split(';'),[saved[sel.month_start_key(i)]['winner'] or 'none'
                                          for i,j in SPANS if i>=SCORE])
        exact = np.zeros_like(combined)
        for d in range(SCORE,END):
            for s,w in sel.composite_targets(self.book,saved[sel.month_start_key(d)],d).items():
                exact[d,self.market.ids.index(s)] = w
        np.testing.assert_allclose(combined,exact,atol=1e-8,rtol=0)

    def test_reference_equivalence_per_family(self):
        for name in ('T03','R04','X01','C03'):
            r,_ = sel.run_with_targets(self.market,lambda d:self.book.targets(name,d),SCORE,END)
            np.testing.assert_allclose(r.equity_with_initial(),self.run_model(self.pool[name])[0],
                                       rtol=0,atol=1e-6,err_msg=name)

    def test_reject_tampered_cash_and_duplicates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ('initial.json','closing.jsonl','events.jsonl','decisions.jsonl','orders.jsonl'):
                shutil.copy(OUT/'K0'/name,path/name)
            events = path/'events.jsonl'
            lines = events.read_text().splitlines()
            row = json.loads(lines[0])
            row['amount'] += .02
            lines[0] = json.dumps(row)
            events.write_text('\n'.join(lines))
            with self.assertRaisesRegex(ValueError,'amount'):
                audit(path,self.market)
            events.write_text('\n'.join([*lines,lines[-1]]))
            with self.assertRaisesRegex(ValueError,'id/date'):
                audit(path,self.market)

    def test_seed_and_counterfactual_coverage(self):
        trials = pd.read_csv(OUT/'null.csv')
        self.assertEqual(sorted(trials.seed.unique()),list(SEEDS))
        summary = pd.read_csv(OUT/'controls.csv').set_index('seed')
        for seed in SEEDS:
            self.assertEqual(sorted(trials.loc[trials.seed==seed,'run']),list(range(100)))
            paths = pd.read_csv(OUT/f'controls-{seed}.csv.gz')
            self.assertEqual(paths.run.tolist(),list(range(len(paths))))
            s = summary.loc[seed]
            ok = ((paths.turnover_usd/s.main_turnover-1).abs()<=.1)&(
                (paths.exposure/s.main_exposure-1).abs()<=.1)&np.isfinite(paths.sharpe)
            self.assertEqual(int(ok.sum()),s.valid)
            self.assertAlmostEqual((1+sum(ok&(paths.sharpe>=s.main_sharpe)))/(1+sum(ok)),s.p)
        cf = pd.read_csv(OUT/'counterfactuals.csv').set_index('case')
        self.assertEqual(cf.loc['mask_12m','retained_days'],731)
        self.assertIn('no_GLD_retrain',cf.index)

    def test_all_paired_windows(self):
        x = pd.read_csv(OUT/'bstar-monthly.csv')
        self.assertTrue((x.groupby('label').month.nunique()==36).all())
        self.assertEqual(x.label.nunique(),28)
        t = pd.read_csv(OUT/'audit.csv')
        self.assertTrue((t.event_mdd>=t.daily_mdd).all())
        self.assertTrue((t.max_usd_error<=.01).all())
        self.assertEqual(len(t),8)
        self.assertEqual(len(pd.read_csv(OUT/'state-daily.csv')),len(DAYS)-SCORE)
