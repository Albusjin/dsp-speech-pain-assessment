import unittest
import pandas as pd

from scripts.audit_session_order import summarize


class SessionOrder(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(pid=[0]*6+[1]*6, session_id=list("aaabbbcccddd"),
                                      trial_order=[1, 2, 3]*4, rating_block_id=[0, 0, 1]*4,
                                      condition=["cold"]*9+["warm"]*3,
                                      target=[0, 0, 1]*2+[1, 1, 0]+[0, 0, 1]))

    def test_session_and_person_weighting(self):
        cold = summarize(self.data.iloc[::-1], True)
        self.assertEqual((cold["people"], cold["sessions"], cold["sentences"]), (2, 3, 9))
        self.assertEqual((cold["blocks"], cold["up"], cold["down"], cold["bidirectional"]), (6, 2, 1, 0))
        self.assertAlmostEqual(cold["session_macro_auc"], 2/3)
        self.assertAlmostEqual(cold["pid_macro_auc"], .5)
        self.assertEqual(summarize(self.data, False)["session_macro_auc"], .75)
        self.data.loc[0:2, "target"] = 1
        self.assertEqual(summarize(self.data, True)["sessions"], 2)

    def test_reject_invalid_block_and_duplicate_order(self):
        with self.assertRaises(ValueError):
            summarize(self.data.assign(rating_block_id=0), True)
        with self.assertRaises(ValueError):
            summarize(self.data.assign(trial_order=1), True)
