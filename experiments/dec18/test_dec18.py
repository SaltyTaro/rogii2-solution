"""Small CPU checks independent of the competition annotations."""

import unittest

import numpy as np
from scipy.spatial import cKDTree
import torch

import contours as c
import contour_net as cn
import contour_apply as ca
import coherent
import coherent_roster
import ribbons
import focus
import ribbon_net as rn
import ribbon_apply as ra
import pen_net
import pen_apply
import prism
import sweeps
import history
import compose
import graphite
import groupnet
import track_data
import turns
import apices
import apex_apply
import apex_net


class Geometry(unittest.TestCase):
    def test_sampler_replay(self):
        groups = [np.array([0, 1]), np.array([2, 3, 5, 6])]
        cfg = {"seed": 938, "repeat": 3, "steps": 10, "batch": 6}
        actual = coherent_roster.tally(groups, cfg, 7)
        sampler = coherent.generate(groups, np.random.default_rng(cfg["seed"]), 6, 3)
        direct = np.concatenate([next(sampler).numpy() for _ in range(10)])
        np.testing.assert_equal(actual, np.bincount(direct, minlength=7))
        self.assertEqual(actual[4], 0)
        self.assertEqual(actual.sum(), 60)

    def test_distinct_curve_ownership(self):
        p = np.array(
            [[1.0, 4.0], [5.0, 4.0], [3.0, 1.0], [3.0, 5.0], [2.0, 4.0], [4.0, 4.0]]
        )
        mask = history.ownership(p, np.array([0, 2, 4, 6]), np.array([0, 1, 0]), 6, 7)
        self.assertEqual(mask[4, 3], 65535)
        np.testing.assert_equal(mask[4, [1, 2, 4, 5]], 1)
        np.testing.assert_equal(mask[[1, 2, 3, 5], 3], 2)
        self.assertEqual(mask[2, 1], 0)

    def test_history_predictions(self):
        data = np.zeros((2, 17, history.WIDTH), np.uint8)
        data[..., 0] = 255
        net = cn.model(8, history).eval()
        prob = cn.predict(data, [net], orientations=4)
        self.assertEqual(prob.shape, (34, 2, 2, c.N))
        self.assertTrue(np.isfinite(prob).all())

    def test_other_arm_already_covers(self):
        truth = np.array([[8.0, 0.0]])
        points = np.array([[0.0, 0.0]])
        side = np.array([1], np.int32)
        before = apices.support(truth, points)
        after = apices.support(truth, np.array([[0.0, 0.0], [10.0, 0.0]]))
        a = apices.labels_at(points, side, truth, before)
        b = apices.labels_at(points, side, truth, after)
        self.assertAlmostEqual(a[0, 1, 4 - apices.LEFT], 0.5)
        self.assertEqual(b[0, 1].sum(), 0.0)
        np.testing.assert_equal(a[0, 0], b[0, 0])
        flipped = apices.labels_at(
            points, -side, -truth, apices.support(-truth, points)
        )
        np.testing.assert_allclose(flipped, a)

    def test_apex_symmetric_support(self):
        rng = np.random.default_rng(804)
        q = rng.normal(0, 5, (86, 2))
        p = rng.normal(0, 7, (101, 2))
        q, p = q[q[:, 1].argsort()], p[p[:, 1].argsort()]
        result = apices.support(q, p)
        for v, (lo, hi) in zip(q, result):
            hits = p[np.linalg.norm(p - v, axis=1) <= 4.0, 0]
            if len(hits):
                np.testing.assert_array_equal([lo, hi], [hits.min(), hits.max()])
            else:
                self.assertGreater(lo, hi)

    def test_apex_network(self):
        data = torch.randint(
            255, (3, apices.H, apices.WIDTH, apices.C), dtype=torch.uint8
        )
        net = apex_net.Network(8)
        pred = net(data)
        self.assertEqual(pred.shape, (3, 4, apices.N))
        loss = apex_net.objective(pred, torch.zeros_like(pred))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        neutral = np.zeros(pred.shape, np.float32)
        neutral[:, 0] = 1.0
        for policy in apex_apply.POLICIES:
            np.testing.assert_equal(apex_apply.proposal(neutral, policy), 0.0)

    def test_apex_retreat(self):
        p = np.array(
            [
                [0.0, 10.0],
                [17.0, 13.0],
                [19.0, 14.0],
                [20.0, 14.0],
                [12.0, 15.0],
                [10.0, 19.0],
            ]
        )
        moved = apex_apply.adjust(
            p,
            np.array([0, len(p)]),
            np.array([3], np.int32),
            np.array([1], np.int32),
            np.array([-4.0]),
        )
        np.testing.assert_equal(moved[:, 1], p[:, 1])
        np.testing.assert_equal(moved[:, 0], [0.0, 16.0, 16.0, 16.0, 12.0, 10.0])

    def test_compose(self):
        original = np.array([10.0, 10.0, 10.0, 10.0])
        change = np.array([0.0, 1.0, -5.0, -1.0])
        offset = np.array([0.25, 0.5, -1.0, 0.0])
        proposal = original + change
        np.testing.assert_array_equal(
            compose.merge(original, proposal, offset, "anchor"), original + offset
        )
        np.testing.assert_array_equal(
            compose.merge(original, proposal, offset, "raw"), proposal
        )
        np.testing.assert_allclose(
            compose.merge(original, proposal, offset, "vote"),
            original + 0.75 * (offset + change),
        )
        self.assertEqual(
            compose.merge(original, proposal, offset, "near")[2], proposal[2]
        )
        with self.assertRaises(ValueError):
            compose.merge(original, proposal, offset, "invalid")

    def test_recognizable_palette(self):
        h = np.zeros(125)
        h[[0, 4, 20, 37, 50, 100, 120]] = 1000
        h[62] = 20000
        self.assertTrue(compose.recognizable(h, 0.91))
        h[37] = 0
        self.assertFalse(compose.recognizable(h, 0.91))

    def test_slots_local_to_windows(self):
        n = track_data.W // track_data.STEP
        x = np.full((3, 2 * n), -1.0e4)
        x[0, :n] = 100.0
        x[0, n:] = 395.0
        x[1, n:] = 50.0
        x[2, :] = 150.0
        wins = list(track_data.per_window(x, 20, 200, 0, track_data.W * 2))
        self.assertEqual([w[0] for w in wins], [0, track_data.W])
        np.testing.assert_equal(wins[0][1], [0, 2])
        np.testing.assert_equal(wins[1][1], [1, 2])
        self.assertEqual(
            track_data.assigned(x, 20, 200, 0, track_data.W * 2)[:3], [2, 2.0, 0.0]
        )

    def test_graphite_encoder(self):
        original = groupnet.Net(8, True).eval()
        model = graphite.Model(8).eval()
        model.initialize(original.state_dict())
        sample = torch.randint(125, (3, 24, 2 * groupnet.WIDTH, 2))
        rgb = groupnet.PALETTE[sample].float() / 127.5 - 1.0
        gray = model.ink[sample]
        self.assertTrue(torch.equal(gray[..., :3], rgb))
        self.assertTrue(torch.equal(gray[..., 3] > 0, sample == 62))
        for d, m in [(rgb, original), (gray, model)]:
            u = m.inp(d.reshape(3, 24, groupnet.WIDTH, -1).permute(0, 3, 1, 2))
            if m is original:
                baseline = u
            else:
                torch.testing.assert_close(u, baseline)
        hint = graphite.count_hint(torch.tensor([6, 7, 8]))
        torch.testing.assert_close(hint, torch.tensor([0.0, -1.0, 1.0]))
        scores, count = model(sample, hint)
        self.assertEqual(scores.shape, (3, groupnet.K, 24, groupnet.WIDTH))
        self.assertEqual(count.shape, (3, groupnet.K + 1))

    def test_turn_simplification(self):
        p = np.array(
            [
                [0.0, 0.0],
                [5.0, 14.0],
                [11.0, 15.0],
                [8.0, 15.5],
                [29.0, 16.0],
                [0.0, 90.0],
            ]
        )
        z = np.concatenate([p, p + [1.0, 5.0]])
        for method in turns.METHODS:
            q = turns.adjust(z, np.array([0, len(p), len(z)]), method)
            np.testing.assert_array_equal(q[:, 1], z[:, 1])
            ends = [0, len(p) - 1, len(p), len(z) - 1]
            np.testing.assert_array_equal(q[ends], z[ends])
            self.assertTrue(np.isfinite(q).all())

    def test_depth_intervals(self):
        rng = np.random.default_rng(185)
        p = rng.uniform(-6, 34, (66, 2))
        g = rng.uniform(-6, 34, (81, 2))
        p[0], g[0] = (9.0, 4.0), (9.0, 0.0)
        p, g = p[p[:, 1].argsort()], g[g[:, 1].argsort()]
        hist = np.zeros((1, sweeps.LABELS), np.int32)
        owners = np.zeros(len(p), np.int32)
        sweeps.count(hist, p, g, owners, 0)
        sweeps.count(hist, g, p, owners, 1)
        for j in range(sweeps.N):
            shifted = p + [0.0, 0.5 * (j - sweeps.R)]
            matches = cKDTree(g).query(shifted)[0] <= 4.000000001
            covered = cKDTree(shifted).query(g)[0] <= 4.000000001
            self.assertEqual(hist[0, j], matches.sum())
            self.assertEqual(hist[0, sweeps.N + j], covered.sum())

    def test_half_pixel_displacement(self):
        ix = np.arange(2, 19, dtype=np.int32)
        prob = np.zeros((len(ix), 2, 1, sweeps.N), np.float32)
        prob[:, :, :, sweeps.R + 3] = 1.0
        v = ca.changes(ix, prob, "more")
        np.testing.assert_array_equal(v[:, 0], 0.0)
        np.testing.assert_allclose(v[:, 1], 1.5, atol=0.02)

    def test_fractional_lateral_coverage(self):
        p = np.array([[10.25, 10.0], [10.25, 12.0]])
        g = p + [5.0, 0.0]
        x = np.full(focus.L, 10.25)
        target = focus.fields(0, x, p, g)
        for pos in range(focus.N):
            q = p + [pos - focus.R - 0.25, 0.0]
            close = cKDTree(g).query(q)[0] <= 4.0
            np.testing.assert_array_equal(target[5:7, pos], close * 255)
            np.testing.assert_array_equal(target[5:7, focus.N + pos], close * 255)
        np.testing.assert_array_equal(target[5:7, -2:], 1)
        self.assertFalse(target[:5, -2:].any())

    def test_model_shapes_and_augmentation(self):
        for module in (sweeps, c, history):
            data = torch.rand(3, 19, module.WIDTH)
            data[:, :, 0] = 1.0
            data[0, -1] = -1.0
            for a in (True, False):
                for b in (True, False):
                    torch.testing.assert_close(
                        cn.transform(cn.transform(data, a, b), a, b), data
                    )
        for src, heads in ((ribbons, 2), (focus, 3)):
            x = torch.rand(2, 21, src.WIDTH)
            x[:, :, 0] = 1.0
            x[0, 0] = -1.0
            for a in (True, False):
                for b in (True, False):
                    torch.testing.assert_close(
                        rn.augment(rn.augment(x, a, b, src), a, b, src), x
                    )
            p = rn.Net(16, src, heads)(x)
            self.assertEqual(p.shape, (2, 21, heads * src.N))
            torch.testing.assert_close(
                rn.reverse_fields(rn.reverse_fields(p, heads), heads), p
            )

    def test_unsupervised_rows(self):
        y = torch.randint(0, 255, (2, 6, 3 * focus.N + 2), dtype=torch.uint8)
        y[0, :, -2:] = 0
        y[1, :, -1] = 0
        p = torch.zeros(2, 6, 3 * focus.N, requires_grad=True)
        rn.coverage_loss(p, y, 0.25).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertFalse(p.grad[0].any())
        self.assertFalse(p.grad[1, :, focus.N : 2 * focus.N].any())
        self.assertTrue(p.grad[1, :, : focus.N].any())
        torch.testing.assert_close(rn.mirror_targets(rn.mirror_targets(y, 3), 3), y)

    def test_pen_labels(self):
        sig = np.zeros((8, 4, 3, 7), np.float32)
        for j, k in enumerate([0, 0, 1, 1, 3, 3, 2, 2]):
            sig[j, :, 2, 0] = 100.0
            sig[j, k, 2, 1:4] = 90.0
            sig[j, k, 2, 6] = 10.0 + 40.0 * (j % 2)
        labels = pen_net.identities(sig)
        np.testing.assert_array_equal(labels // 2, np.arange(8) // 2)
        self.assertEqual(len(np.unique(labels)), 8)
        reverse = np.arange(7, -1, -1)
        np.testing.assert_array_equal(pen_net.identities(sig[reverse])[reverse], labels)

    def test_other_palette(self):
        hist = np.zeros(125)
        ink = [0, 4, 20, 37, 50, 64, 100, 120]
        hist[ink] = 1200
        hist[[31, 62, 93, 124]] = 100000
        lut = prism.codebook(hist)
        np.testing.assert_array_equal(np.sort(lut[ink]), np.arange(8))
        np.testing.assert_array_equal(lut[[31, 62, 93, 124]], 8)
        self.assertAlmostEqual(pen_apply.purity(hist), 0.5)

    def test_ribbon_mask_and_trust(self):
        x = np.zeros((1, 30, ribbons.WIDTH), np.uint8)
        x[..., 1] = 128
        x[:, 5:20, 0] = 255
        p = np.zeros((1, 30, 2 * ribbons.N), np.float32)
        p[..., ribbons.R + 5] = 1.0
        y = ra.shift(x, p, "mid")
        self.assertFalse(y[:, :5].any())
        self.assertFalse(y[:, 20:].any())
        self.assertTrue((y[:, 5:20] > 4.0).all())
        raw = np.full((2, 30), 12.0)
        for recipe in pen_apply.RECIPES.values():
            q = pen_apply.correction(raw, np.zeros_like(raw), recipe)
            np.testing.assert_array_equal(q, 0.0)

    def test_margins(self):
        rng = np.random.default_rng(918)
        for n in (2, 60, 600):
            a = rng.uniform(-15, 50, (n, 2))
            b = rng.uniform(-25, 45, (n + 9, 2))
            a[0], b[0] = (0.0, 0.0), (4.0, 0.0)
            a, b = a[a[:, 1].argsort()], b[b[:, 1].argsort()]
            for g, p, sign in ((a, b, 1), (b, a, -1)):
                masks, _ = c.crossings(g, p, sign)
                tree = cKDTree(p)
                for j in range(c.N):
                    for axis in range(2):
                        q = g.copy()
                        q[:, axis] += (j - c.SEARCH) * sign
                        expected = tree.query(q)[0] <= 4.000000001
                        np.testing.assert_array_equal(
                            (masks[:, axis] >> j) & 1, expected
                        )

    def test_direction_and_depth(self):
        p = np.array([[0.0, i] for i in range(17)])
        g = p + np.array([5.0, 0.0])
        acc = np.zeros((17, c.LABELS), np.int32)
        c.tally(acc, p, g, np.arange(17))
        for k in (0, 2):
            self.assertFalse(acc[:, k * c.N + c.SEARCH].any())
            self.assertTrue(acc[:, k * c.N + c.SEARCH + 1].all())
        prob = acc[1:-1, :-2].reshape(-1, 2, 2, c.N).astype(np.float32)
        ix = np.arange(1, 16, dtype=np.int32)
        change = ca.corrections(ix, prob, *ca.RECIPES["mid"])
        self.assertTrue((change[:, 0] > 0).all())
        np.testing.assert_array_equal(change[:, 1], 0.0)
        change[:, 1] = 2.5 * np.where(ix % 2, 1.0, -1.0)
        out = ca.replace(p, ix, change)
        self.assertTrue((np.diff(out[:, 1]) >= 0).all())
        np.testing.assert_array_equal(out[[0, -1]], p[[0, -1]])

    def test_no_motion_when_indifferent(self):
        ix = np.array([1, 3, 4], np.int32)
        p = np.full((3, 2, 2, c.N), 0.5, dtype=np.float32)
        for recipe in ca.RECIPES.values():
            np.testing.assert_array_equal(ca.corrections(ix, p, *recipe), 0.0)

    def test_mirrors(self):
        x = torch.rand(4, 20, c.WIDTH)
        x[..., 0] = 1
        x[0, -1] = -1
        y = torch.rand(4, 20, 2, 2, c.N)
        for a in (True, False):
            for b in (True, False):
                torch.testing.assert_close(cn.transform(cn.transform(x, a, b), a, b), x)
                torch.testing.assert_close(cn.orient(cn.orient(y, a, b), a, b), y)

    def test_fold_assignment(self):
        a = torch.tensor([[[0.0, 1.0], [0.3, 0.0]], [[2.0, 0.0], [0.0, 2.0]]])
        self.assertEqual(coherent.assign(a).tolist(), [[0, 1], [1, 0]])
        self.assertEqual(coherent.assign(a.mean(0, keepdim=True)).tolist(), [[1, 0]])

    def test_shared_channels(self):
        torch.manual_seed(73)
        y = torch.randn(3, 9, 8)
        y[:, 7:] = torch.nan
        p = torch.randn(3, 9, 8, 48, requires_grad=True)
        count = torch.randn(3, 10)
        before = coherent.criterion(p, count, y, 3, 0.67)[0]
        after = coherent.criterion(p[:, torch.randperm(9)], count, y, 3, 0.67)[0]
        torch.testing.assert_close(before, after)
        before.backward()
        self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
