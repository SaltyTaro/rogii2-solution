"""Small deterministic checks for tracing, selection and submission boundaries."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import cardinality
import ink
import ink_apply
import joint
import localize
import polish
import project
import reconcile
import sector
import verify
import vertical
import wells as w


class ZipTests(unittest.TestCase):
    def test_roundtrip(self):
        x = [[np.array([[10.0, 1.0], [10.0, 100.0]]), np.array([[12.0, 170.0], [12.0, 240.0]])]]
        with tempfile.TemporaryDirectory() as base:
            dest = Path(base) / "sample.zip"
            w.dump_zip([("0001", w.pack(x))], dest)
            [(key, cell)] = list(w.read_zip(dest))
            self.assertEqual(key, "0001")
            other = w.parse(cell)
            self.assertEqual(len(other[0]), 2)
            self.assertAlmostEqual(w.measure(x, other, np.array([[0.0, 0.0, 30.0, 300.0]])), 1.0)
            with self.assertRaises(FileExistsError):
                w.dump_zip([], dest)

    def test_duplicate_id(self):
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "sample.zip"
            w.dump_zip([("a", "[]"), ("a", "[]")], path)
            with self.assertRaises(ValueError):
                list(w.read_zip(path))

    def test_training_overlap(self):
        with self.assertRaises(ValueError):
            localize.application_ids(["a", "b"], {"b", "c"})


class GeometryTests(unittest.TestCase):
    def test_colour_well_filter(self):
        scans = pd.Series(["1", "RGB", "P", "RGBA", "RGB"], index=list("abcde"))
        self.assertEqual(ink_apply.colour_wells(set("abcd"), scans), {"b", "d"})

    def test_two_row_colour_labels(self):
        x = np.full(ink.L, 101.0)
        x[6] = np.nan
        y = ink.distance(x, 1600, np.array([[103.0, 1610.0]]), 1605, 1620)
        np.testing.assert_array_equal(y[0], 255)
        np.testing.assert_array_equal(y[6], 255)
        np.testing.assert_array_equal(y[11], 255)
        self.assertEqual(y[5, ink.st.SEARCH + 2], 0)
        self.assertEqual(y[5, ink.st.SEARCH], 32)
        self.assertEqual(y[4, ink.st.SEARCH + 2], 32)

    def test_colour_shift_limit_and_mask(self):
        x = np.zeros((1, 12, 2), np.uint8)
        x[:, :, 1] = 128
        x[:, 3:8, 0] = 255
        p = np.zeros((1, 12, ink.st.NT * 2), np.float32)
        p[:, :, ink.st.SEARCH + 2] = 1.0
        d = ink_apply.displacement(x, p, ink_apply.OPTIONS["small"])
        self.assertTrue((d[0, 3:8] > 1.7).all())
        self.assertLessEqual(np.abs(d).max(), 2.0)
        np.testing.assert_array_equal(d[x[..., 0] == 0], 0.0)

    def test_vertical_projection(self):
        y = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 6.0, 8.0, 12.0])
        ix = np.array([1, 2, 3, 5, 6], np.int32)
        out = vertical.constrain(y, ix, np.array([2.0, 0.0, 0.0, -8.0, 7.0]))
        np.testing.assert_allclose(out, [0, 2, 2, 2, 3, 3, 12, 12])
        self.assertTrue(np.all(np.diff(out) >= 0.0))

    def test_slot_reordering(self):
        a = np.repeat(np.arange(9)[None, :, None] * 6.0, joint.H, axis=-1)
        perm = [2, 1, 4, 5, 3, 0, 7, 8, 6]
        x = a[:, perm]
        row, col, score = joint.align(a, x, np.ones_like(x))
        np.testing.assert_array_equal(x[row, col], a)
        np.testing.assert_allclose(score, 1.0)

    def test_only_internal_vertices_move(self):
        pts = np.array([[1.0, 0.0], [1.0, 50.0], [1.0, 110.0]])
        lim, sid = np.array([0, 3]), np.zeros(1, np.int32)
        index = polish.index_rows(pts, lim, sid, np.array([[0, 0]]))
        out = sector.with_points(pts, index, np.full((1, 400), 1.5))
        np.testing.assert_allclose(out[:, 0], [1.0, 2.5, 1.0])
        np.testing.assert_allclose(out[:, 1], pts[:, 1])

    def test_hold_unedited_windows(self):
        x = np.array([[1.0, 0.0], [1.0, 10.0], [2.0, 1602.0], [3.0, 1702.0], [2.0, 3202.0], [3.0, 3290.0]])
        y = sector.rebuild([[x]], [{1}], [[]], [])
        self.assertEqual(len(y), 1)
        self.assertEqual(len(y[0]), 2)
        np.testing.assert_allclose(y[0][0], x[:2])
        np.testing.assert_allclose(y[0][1], x[4:])

    def test_proposal_requires_visible_distinct_stroke(self):
        data = dict(
            visible=np.ones((1, joint.H)),
            extra=np.zeros((1, joint.H)),
            spread=np.zeros((1, joint.H)),
            prior=np.ones((1, 7, joint.H)) * 7.0,
        )
        center = np.full((1, joint.H), 70)
        self.assertIsNotNone(cardinality.missing(data, 0, 0, center))
        data["prior"][0, 0] = 0.0
        self.assertIsNone(cardinality.missing(data, 0, 0, center))
        data["prior"][0, 0] = 7.0
        data["visible"][0, 50:90] = 0.0
        self.assertIsNone(cardinality.missing(data, 0, 0, center))

    def test_whole_scan_veto(self):
        s = np.array([[0, 1, 2, 3, 4, 5, 6, -1, -1]])
        count = np.zeros((1, 10))
        count[0, 8] = 1.0
        prior = np.full((1, 9, joint.H), 8.0)
        prior[:, 7:] = np.nan
        aux = dict(
            visible=np.ones((1, joint.H)),
            extra=np.zeros((1, joint.H)),
            count=count,
            spread=np.zeros((1, joint.H)),
            prior=prior,
        )
        model = (
            s,
            np.array([0]),
            None,
            None,
            None,
            None,
            (None, None, None, np.full((1, joint.H), 70), None),
            aux,
        )
        self.assertEqual(len(list(cardinality.edits(model, "add8", 0.95, [0.0, 0.7, 0.0, 0.0, 0.3]))), 0)
        self.assertEqual(len(list(cardinality.edits(model, "add8", 0.95, [0.0, 0.0, 0.0, 0.0, 1.0]))), 1)

    def test_projection_preserves_excluded_vertices(self):
        curve = np.array([[3.0, 10.0], [4.0, 20.0], [5.0, 30.0]])
        idx = np.arange(3)
        slots = np.array([0, 1, 0])
        d = project.differences(
            curve, idx, np.array([-1, 0]), slots, np.full((1, 800), 7.0), np.ones((1, 800)), 1.0
        )
        np.testing.assert_allclose(d, [[0.0, 0.0, 0.0], [3.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    def test_align_independent_views(self):
        ref = np.repeat(np.array([[[2.0], [12.0], [25.0]]]), 36, axis=-1)
        arr = np.stack((ref, ref[:, [1, 2, 0]], ref[:, [2, 0, 1]]))
        x, _, trust = reconcile.correspond(arr, np.ones_like(arr))
        np.testing.assert_allclose(x, ref)
        np.testing.assert_allclose(trust, 1.0)

    def test_unreliable_or_small_offsets(self):
        dx = np.broadcast_to(np.array([0.0, 1.0, 6.0, -6.0, 7.0])[:, None], (5, 42))
        q = np.ones_like(dx)
        q[4] = 0.0
        move = reconcile.correction(dx, q)
        np.testing.assert_allclose(
            move, np.broadcast_to(np.array([0.0, 0.0, 6.0, -6.0, 0.0])[:, None], dx.shape)
        )

    def test_reconciliation_preserves_depth_and_other_slots(self):
        path = np.array([[5.0, 0.0], [5.0, 100.0], [5.0, 300.0], [5.0, 1599.0]])
        second = path + [10.0, 0.0]
        geom = np.array([[0, 0]]), np.full((1, 800), 13.0), np.ones((1, 800))
        params = SimpleNamespace(gain=2.0, sigma=3.0, threshold=1.6)
        out = reconcile.apply([[path], [second]], geom, params)
        np.testing.assert_allclose(out[0][0][:, 0], [5.0, 13.0, 13.0, 5.0])
        np.testing.assert_array_equal(out[0][0][:, 1], path[:, 1])
        np.testing.assert_array_equal(out[1][0], second)
        np.testing.assert_array_equal(path[:, 0], 5.0)
        ref = verify.position_fingerprints([[path], [second]])
        updated = verify.position_fingerprints(out)
        self.assertEqual(ref[0], updated[0])
        self.assertNotEqual(ref[1], updated[1])
        out[0][0][1, 1] += 0.1
        self.assertNotEqual(ref[0], verify.position_fingerprints(out)[0])


if __name__ == "__main__":
    unittest.main()
