"""Tests for the verb rules and the eimai rule in cypriotize.py."""
import logging
import unittest

import cypriotize

logging.disable(logging.INFO)


def apply_rules(form, lemma, feats, rule_names=None, upos='VERB'):
    """Run the named rules (all rules if None) on a one-word sentence and return (form, lemma)."""
    row = ['1', form, lemma, upos, '_', feats, '0', 'root', '_', '_']
    sentence = cypriotize.Sentence([], [row])
    rules = [r for r in cypriotize.RULES if rule_names is None or r.__name__ in rule_names]
    cypriotize.convert(sentence, rules)
    token = sentence.toks[0]
    return token.form, token.lemma


PRESENT = 'Aspect=Imp|Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin'


class EimaiTest(unittest.TestCase):
    def test_plural_forms(self):
        for smg, cypriot in [('είμαστε', 'είμαστεν'), ('ήμασταν', 'ήμαστεν')]:
            self.assertEqual(apply_rules(smg, 'είμαι', PRESENT, ['eimai'], 'AUX')[0], cypriot)

    def test_sentence_final_einai(self):
        self.assertEqual(apply_rules('είναι', 'είμαι', PRESENT, ['eimai'], 'AUX')[0], 'ένι')


class StressTest(unittest.TestCase):
    def test_place_stress(self):
        self.assertEqual(cypriotize.place_stress('έπαιξασιν', 3), 'επαίξασιν')
        self.assertEqual(cypriotize.place_stress('πασιν', 2), 'πάσιν')

    def test_stress_position(self):
        self.assertEqual(cypriotize.stress_position('έπαιξασιν'), 4)
        self.assertIsNone(cypriotize.stress_position('παν'))


if __name__ == '__main__':
    unittest.main()
