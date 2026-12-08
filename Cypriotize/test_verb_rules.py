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


PAST = 'Aspect=Perf|Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin|Voice=Act'


class VerbCase(unittest.TestCase):
    def check(self, rule_names, cases):
        """cases: (form, lemma, feats, expected form)"""
        for form, lemma, feats, expected in cases:
            with self.subTest(form=form):
                self.assertEqual(apply_rules(form, lemma, feats, rule_names)[0], expected)


class PalatalKappaTest(VerbCase):
    def test_verb_final_kappa_is_kept(self):
        self.check(['palatal_k'], [
            ('γεννήθηκε', 'γεννώ', PAST, 'γεννήθηκε'),
            ('σκέφτηκες', 'σκέφτομαι', PAST, 'σκέφτηκες'),
            ('μπήκε', 'μπαίνω', PAST, 'μπήκε'),
            ('ανήκει', 'ανήκω', PRESENT, 'ανήκει'),
            ('πλέκει', 'πλέκω', PRESENT, 'πλέκει'),
            ('στέκεται', 'στέκομαι', PRESENT, 'στέκεται'),
            ('αρκεί', 'αρκώ', PRESENT, 'αρκεί'),
            ('Βρήκε', 'βρίσκω', PAST, 'Βρήκε'),
        ])

    def test_other_kappa_is_palatalised(self):
        self.check(['palatal_k'], [('κερνούσαμε', 'κερνώ', PAST, 'τζ̆ερνούσαμε')])
        self.assertEqual(apply_rules('γυναίκες', 'γυναίκα', '_', ['palatal_k'], 'NOUN')[0], 'γυναίτζ̆ες')


class LexicalTest(VerbCase):
    def test_substitutions(self):
        self.check(['verb_lexical'], [
            ('λέει', 'λέω', PRESENT, 'λαλεί'),
            ('βλέπω', 'βλέπω', PRESENT, 'θωρώ'),
            ('Ήρθε', 'έρχομαι', PAST, 'Ήρτε'),
            ('έρχεται', 'έρχομαι', PRESENT, 'έρκεται'),
            ('βάζει', 'βάζω', PRESENT, 'βάλλει'),
            ('έβγαλα', 'βγάζω', PAST, 'έφκαλα'),
            ('πήγα', 'πηγαίνω', PAST, 'πήα'),
            ('πήγαινα', 'πηγαίνω', PAST, 'πήαιννα'),
            ('φεύγει', 'φεύγω', PRESENT, 'φεύκει'),
            ('δίνει', 'δίνω', PRESENT, 'διά'),
            ('έμενε', 'μένω', PAST, 'μείνισκε'),
        ])

    def test_suppletive_perfective_keeps_lemma(self):
        self.assertEqual(apply_rules('είπα', 'λέω', PAST, ['verb_lexical']), ('είπα', 'λέω'))

    def test_kano_is_pending(self):
        self.assertEqual(apply_rules('κάνει', 'κάνω', PRESENT, ['verb_lexical']), ('κάνει', 'κάνω'))


IMPERFECT = PAST.replace('Aspect=Perf', 'Aspect=Imp')
ASPECTLESS_PAST = PAST.replace('Aspect=Perf|', '')


class StemTest(VerbCase):
    def test_eyko(self):
        self.check(['verb_eyko'], [
            ('δουλεύεις', 'δουλεύω', PRESENT, 'δουλεύκεις'),
            ('δούλευα', 'δουλεύω', IMPERFECT, 'δούλευκα'),
            ('δούλεψα', 'δουλεύω', PAST, 'δούλεψα'),
        ])
        self.assertEqual(apply_rules('δούλεψα', 'δουλεύω', PAST, ['verb_eyko'])[1], 'δουλεύκω')

    def test_nu_doubling(self):
        self.check(['verb_nu_doubling'], [
            ('πληρώνω', 'πληρώνω', PRESENT, 'πληρώννω'),
            ('μαθαίνουν', 'μαθαίνω', PRESENT, 'μαθαίννουν'),
            ('έχασα', 'χάνω', PAST, 'έχασα'),
            ('χαμένος', 'χάνω', 'VerbForm=Part|Voice=Pass', 'χαμένος'),
            ('κάνει', 'κάνω', PRESENT, 'κάνει'),
        ])
        self.assertEqual(apply_rules('έχασα', 'χάνω', PAST, ['verb_nu_doubling'])[1], 'χάννω')

    def test_inserted_kappa_is_not_palatalised(self):
        self.assertEqual(apply_rules('δουλεύεις', 'δουλεύω', PRESENT)[0], 'δουλεύκεις')

    def test_augment_without_aspect(self):
        self.check(['syllabic_augment'], [('χάθηκα', 'χάνω', ASPECTLESS_PAST, 'εχάθηκα')])


PASSIVE = PRESENT + '|Voice=Pass'
PASSIVE_IMPERFECT = IMPERFECT.replace('Voice=Act', 'Voice=Pass')


class ContractAndPassiveTest(VerbCase):
    def test_contract(self):
        self.check(['verb_contract'], [
            ('μιλάω', 'μιλώ', PRESENT, 'μιλώ'),
            ('περνάει', 'περνάω', PRESENT, 'περνά'),
            ('μιλάμε', 'μιλώ', PRESENT, 'μιλούμεν'),
            ('μιλάνε', 'μιλώ', PRESENT, 'μιλούσιν'),
            ('πάει', 'πάω', PRESENT, 'πάει'),
            ('σπάει', 'σπάω', PRESENT, 'σπάει'),
        ])

    def test_passive(self):
        self.check(['verb_passive'], [
            ('γράφομαι', 'γράφω', PASSIVE, 'γράφουμαι'),
            ('γραφόμαστε', 'γράφω', PASSIVE, 'γραφούμαστεν'),
            ('γράφονται', 'γράφω', PASSIVE, 'γράφουνται'),
            ('εγραφόμουν', 'γράφω', PASSIVE_IMPERFECT, 'εγράφουμουν'),
            ('Εγραφόταν', 'γράφω', PASSIVE_IMPERFECT, 'Εγράφετουν'),
            ('γράφονταν', 'γράφω', PASSIVE_IMPERFECT, 'γράφουνταν'),
            ('ερκόντουσαν', 'έρκουμαι', PASSIVE_IMPERFECT, 'έρκουνταν'),
        ])
        self.assertEqual(apply_rules('σκέφτομαι', 'σκέφτομαι', PASSIVE, ['verb_passive']),
                         ('σκέφτουμαι', 'σκέφτουμαι'))


PRESENT_3PL = PRESENT.replace('Number=Sing', 'Number=Plur')
PAST_3PL = PAST.replace('Number=Sing', 'Number=Plur')
PAST_1PL = PAST_3PL.replace('Person=3', 'Person=1')


class EndingTest(VerbCase):
    def test_third_plural(self):
        self.check(['verb_3pl'], [
            ('παίζουν', 'παίζω', PRESENT_3PL, 'παίζουσιν'),
            ('πάνε', 'πηαίννω', PRESENT_3PL, 'πάσιν'),
            ('παν', 'πηαίννω', PRESENT_3PL, 'πάσιν'),
            ('έπαιξαν', 'παίζω', PAST_3PL, 'επαίξασιν'),
            ('Έπαιξαν', 'παίζω', PAST_3PL, 'Επαίξασιν'),
            ('εχάθηκαν', 'χάννω', PAST_3PL, 'εχαθήκασιν'),
            ('γράφουνταν', 'γράφω', PAST_3PL, 'γράφουνταν'),
        ])

    def test_final_nu(self):
        self.check(['verb_final_nu'], [
            ('έπαιξε', 'παίζω', PAST, 'έπαιξεν'),
            ('εγράψαμε', 'γράφω', PAST_1PL, 'εγράψαμεν'),
            ('γράφε', 'γράφω', 'Aspect=Imp|Mood=Imp|Number=Sing|Person=2|VerbForm=Fin', 'γράφε'),
        ])

    def test_all_rules_together(self):
        self.check(None, [
            ('έλεγαν', 'λέω', PAST_3PL.replace('Aspect=Perf', 'Aspect=Imp'), 'ελαλούσασιν'),
            ('ερχόταν', 'έρχομαι', PASSIVE_IMPERFECT, 'έρκετουν'),
            ('δουλεύομαι', 'δουλεύομαι', PASSIVE, 'δουλεύκουμαι'),
            ('μιλάνε', 'μιλώ', PRESENT_3PL, 'μιλούσιν'),
            ('πήγαμε', 'πηγαίνω', PAST_1PL, 'επήαμεν'),
        ])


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
