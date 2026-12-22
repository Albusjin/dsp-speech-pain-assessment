import unittest
import numpy as np
import pandas as pd
from src.models.fusion_opt import ridge_grid, task, weights, ALL
from src.models.fusion import pid_ridge


class OptTests(unittest.TestCase):
    def test_masked_schur(self):
        rng = np.random.default_rng(42)
        for dim in (7,50):
            x,d = rng.normal(size=(38,dim)),rng.normal(size=(38,7))
            y = rng.choice([-1.,1.],30)
            pid = np.repeat(np.arange(4),[9,8,10,3])
            groups = {"full":list(range(7)), "sub":[1,3,5]}
            for (name,p,w),s in ridge_grid(x[:30],d[:30],x[30:],d[30:],y,
                    weights(pid,True),groups,(.03,1.,30.),(0.,.025,.25,4.)):
                a=np.c_[x,w*d[:,groups.get(name,[])]]
                coef,bias=pid_ridge(a[:30],(y+1)/2,pid,p)
                np.testing.assert_allclose(s,a[30:]@coef+bias,atol=1e-9)

    def test_no_outer_tuning(self):
        rng=np.random.default_rng(7)
        role=np.repeat([-1,0,1,2],10)
        rows=pd.DataFrame(dict(pid=np.repeat(np.arange(20),2),target=np.tile([0,1],20)))
        dsp=rng.normal(size=(40,len(ALL)))
        dsp[::4,0]=np.nan
        x=rng.normal(size=(40,9))
        for mode in ("ridge_pid","svm_pid","ridge_row","svm_row"):
            base=task(rows,role,x,dsp,0,mode)
            test=rows.copy()
            test.loc[role==-1,"target"]=0
            self.assertEqual(base,task(test,role,x,dsp,0,mode))
            changed=dsp.copy()
            changed[:10]+=100.
            out=task(rows,role,x,changed,0,mode)
            for k in base:
                for field in ("params","threshold","inner_ba"):
                    self.assertEqual(base[k][field],out[k][field])
                if k.endswith("zero"):
                    self.assertEqual(base[k],out[k])
