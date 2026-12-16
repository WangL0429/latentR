"""CPU checks for the VisualProbe protocol, release metrics and record audit."""
import hashlib
import unittest
from copy import deepcopy
from pathlib import Path

from visualprobe.protocol import (
    ARMS, SIZES, SPLIT_SHA, batches, box, children, crop_steps, fingerprint, match, pairs, read,
)
from visualprobe.report import summarize


class ProtocolTests(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(crop_steps(3, 15), [(2, 3), (4, 15), (4, 14), (4, 11)])
        self.assertEqual(sorted(c for q in range(4) for c in children(q)), list(range(16)))
        for q in range(4):
            for child in children(q):
                quad, focus, horizontal, vertical = crop_steps(q, child)
                self.assertEqual(quad, (2, q))
                self.assertEqual(focus, (4, child))
                self.assertEqual(horizontal, (4, child ^ 1))
                self.assertEqual(vertical, (4, child ^ 4))
        self.assertEqual(box((101, 99), 4, 15), (76, 74, 101, 99))
        for route in [(0, 15), (4, 1), (-1, 0)]:
            with self.assertRaises(ValueError):
                crop_steps(*route)

    def test_pairs(self):
        self.assertEqual(pairs([0, 1, 0, 1]), [(1, 0), (1, 2), (3, 0), (3, 2)])
        for bit in (0, 1):
            self.assertEqual(pairs([bit] * 4), [])
        for invalid in ([0, 1], [0, 1, 0, 2]):
            with self.assertRaises(ValueError):
                pairs(invalid)

    def test_optimizer_budget(self):
        for epoch in (1, 2, 3):
            init = batches(4434, epoch, init=True)
            full = batches(4434, epoch)
            self.assertEqual((len(init), len(full), len(full[-1])), (277, 139, 18))
            ids = [i for batch in full for i in batch]
            self.assertEqual(sorted(ids), list(range(4434)))
            self.assertEqual([i for batch in init for i in batch], ids[:4432])
        self.assertNotEqual(batches(4434, 1), batches(4434, 2))

    def test_split_digest(self):
        rows = [dict(id='z', sha256='123', split='train'), dict(id='a', sha256='b', split='test')]
        expected = hashlib.sha256(b'a\tb\ttest\nz\t123\ttrain\n').hexdigest()
        self.assertEqual(fingerprint(rows), expected)
        self.assertEqual(fingerprint(rows[::-1]), expected)
        rows[0]['split'] = 'val'
        self.assertNotEqual(fingerprint(rows), expected)

    def test_short_answer_convention(self):
        self.assertEqual(match('Two red cars.', '2 cars'), 1)
        self.assertEqual(match('', 'car'), 0)
        self.assertEqual(match('bus', 'car'), 0)

    def test_reference(self):
        ref = read(Path(__file__).resolve().parents[1] / 'results/visualprobe/summary.json')
        self.assertEqual(ref['split_sha256'], SPLIT_SHA)
        self.assertEqual(set(ref['datasets']), set(SIZES))
        for name, n in SIZES.items():
            result = ref['datasets'][name]
            self.assertEqual(result['n'], n)
            diff = result['correct']['alternating'] - result['correct']['whole']
            self.assertEqual(diff, result['rescued'] - result['spoiled'])
            self.assertAlmostEqual(result['delta_pp'], 100 * diff / n)
            self.assertLessEqual(result['ci95'][0], result['delta_pp'])
            self.assertGreaterEqual(result['ci95'][1], result['delta_pp'])


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id='q', group='image', gold='A', answer_letter='A')]
        self.record = dict(id='q', group='image', gold='A', routes={'fixed': [0, 0], 'alternating': [1, 2]},
                           answers={arm: dict(pred='A', ok=1) for arm in ARMS})
        self.record['answers']['whole'] = dict(pred='B', ok=0)

    def test_rescue(self):
        result = summarize(self.rows, [self.record])
        self.assertEqual((result['rescued'], result['spoiled'], result['changed_routes']), (1, 0, 1))
        self.assertEqual(result['ci95'], [100.0, 100.0])

    def test_reject_bad_records(self):
        bad_score = deepcopy(self.record)
        bad_score['answers']['fixed']['ok'] = 0
        for records in ([], [self.record] * 2, [dict(self.record, gold='B')],
                        [dict(self.record, group='other')], [dict(self.record, answers={})], [bad_score]):
            with self.assertRaises(ValueError):
                summarize(self.rows, records)


if __name__ == '__main__':
    unittest.main()
