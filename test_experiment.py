import unittest
import numpy as np
import pandas as pd
import experiment as e


class TestExperiment(unittest.TestCase):
    def test_seed_and_split(self):
        a, b = e.simulate(), e.simulate()
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 8000)
        self.assertEqual(a.groupby("split").trajectory_id.nunique().to_dict(),
                         {"train": 140, "val": 30, "test": 30})
        self.assertTrue(a.groupby("trajectory_id").split.nunique().eq(1).all())
        self.assertTrue(a.groupby("trajectory_id").size().eq(40).all())
        self.assertTrue((a[["x", "y", "next_x", "next_y"]].to_numpy() >= 0).all())
        self.assertTrue((a[["x", "y", "next_x", "next_y"]].to_numpy() <= 9).all())
        for _, tr in a.groupby("trajectory_id"):
            np.testing.assert_array_equal(tr.state.to_numpy()[1:], tr.next_state.to_numpy()[:-1])

    def test_oracle(self):
        for r in (0, .85, 1):
            p = e.true_kernel(r)
            np.testing.assert_allclose(p.sum(axis=-1), 1)
            self.assertTrue(np.all(p >= 0))
        p0 = e.true_kernel(0)
        for aa in range(1, 4):
            np.testing.assert_allclose(p0[:, 0, :], p0[:, aa, :])
        _, _, mi, _ = e.oracle(0, np.ones(e.S) / e.S)
        self.assertAlmostEqual(mi, 0)

    def test_count_entropy(self):
        # Known miniature distribution: action identifies next state.
        c = np.zeros((e.S, 4, e.S))
        c[0, 0, 0] = c[0, 1, 1] = 1
        h0, h1, mi = e.conditional_entropies(c)
        np.testing.assert_allclose([h0, h1, mi], [1, 0, 1])

    def test_shuffle_and_model(self):
        df = e.simulate()
        s, a, sp = e.arrays(df[df.split == "train"])
        aa = e.shuffle_conditional(s, a, np.random.default_rng(e.SEED + 2))
        np.testing.assert_array_equal(e.table(s, a, s), e.table(s, aa, s))
        c = e.table(s, a, sp)
        q = e.fit_state(c, 16)
        qa = e.fit_action(c, q, 4)
        np.testing.assert_allclose(q.sum(axis=-1), 1)
        np.testing.assert_allclose(qa.sum(axis=-1), 1)
        self.assertTrue(np.isfinite(e.per_sample(qa, s, a, sp)[1]).all())


if __name__ == "__main__":
    unittest.main()
