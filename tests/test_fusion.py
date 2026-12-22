import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from src.models.fusion import pid_ridge, tune, METHODS


class FusionTest(unittest.TestCase):
    def test_ridge_primal_dual(self):
        rng = np.random.default_rng(11)
        ids = np.repeat(np.arange(4),[2,4,5,7])
        y = rng.integers(2,size=len(ids))
        weights = 1/np.bincount(ids)[ids]
        for d in (5,30):
            x = rng.normal(size=(len(ids),d))
            model = Ridge(alpha=.3).fit(x,2*y-1,sample_weight=weights/weights.mean())
            w,b = pid_ridge(x,y,ids,.3)
            np.testing.assert_allclose(model.predict(x),x@w+b,atol=1e-9)

    def test_outer_labels_hidden(self):
        rng = np.random.default_rng(12)
        role = np.repeat([-1,0,1,2],10)
        rows = pd.DataFrame(dict(pid=np.repeat(np.arange(20),2), target=np.tile([0,1],20)))
        x,dsp = rng.normal(size=(40,7)),rng.normal(size=(40,3))
        dsp[::3,0] = np.nan
        a = tune(rows,role,dsp,x)
        self.assertEqual(set(a),set(METHODS))
        rows.loc[role==-1,"target"] = 0
        self.assertEqual(a,tune(rows,role,dsp,x))
        x[role==-1] += 20.
        b = tune(rows,role,dsp,x)
        for m in a:
            for k in ("params","inner_ba","threshold"):
                self.assertEqual(a[m][k],b[m][k])
