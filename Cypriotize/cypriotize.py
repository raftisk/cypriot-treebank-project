#!/usr/bin/env python3
"""Rule-based conversion of Standard Greek CoNLL-U towards Cypriot Greek.

Usage:  python cypriotize.py in.conllu -o out.conllu [--diff [conllu]] [--only kai,den]
Add rules at the bottom (RULES SECTION): a rule is a function of one Sentence, decorated with @rule.
"""
import argparse, difflib, re, sys
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import unicodedata
import logging

from certifi import where

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

R = re.compile  # shorthand for regex filters:  form=R(r'^κ')
UPOS = set('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())


# ───────────────────────────── data model ─────────────────────────────
def parse_kv(s):  # 'A=b|C=d' -> {'A': 'b', 'C': 'd'}
    return {} if s == '_' else {k: (v if sep else None) for k, sep, v in (p.partition('=') for p in s.split('|'))}

def fmt_kv(d, sort=False):
    items = sorted(d.items(), key=lambda kv: kv[0].lower()) if sort else d.items()
    return '|'.join(k if v is None else f'{k}={v}' for k, v in items) or '_'

def test(val, m):
    """Does one value satisfy one filter?  m can be: callable | compiled regex | set/list/tuple | plain value."""
    if callable(m): return bool(m(val))
    if isinstance(m, re.Pattern): return val is not None and bool(m.search(val))
    if isinstance(m, (set, frozenset, list, tuple)): return val in m
    return val == m


class Tok:
    """A word. Fields: form lemma upos xpos feats(dict) deprel deps misc(dict) head(Tok or None for root).
    Derived (read-only): id prev next children depth mwt."""
    def __init__(self, sent, row):
        self.sent = sent
        _, self.form, self.lemma, self.upos, self.xpos, feats, self.head, self.deprel, self.deps, misc = row
        self.feats, self.misc = parse_kv(feats), parse_kv(misc)   # self.head is still a string id; Sentence resolves it

    id = property(lambda s: s.sent.toks.index(s) + 1)
    prev = property(lambda s: s.sent.toks[s.id - 2] if s.id > 1 else None)
    next = property(lambda s: s.sent.toks[s.id] if s.id < len(s.sent.toks) else None)
    children = property(lambda s: [t for t in s.sent.toks if t.head is s])
    mwt = property(lambda s: next((m for m in s.sent.mwts if s in m.toks), None))

    @property
    def depth(self):  # root = 0
        d, t = 0, self
        while t.head is not None and d < 1000: t, d = t.head, d + 1
        return d

    def matches(self, not_=None, where=None, any_=False, **crit):
        """Filter. Keys: any attribute (form, lemma, upos, xpos, deprel, deps, id, depth, mwt) or
        feats={..}/misc={..} (value None = key absent), head/prev/next={nested filter} (None = no such token),
        children={nested filter} (any child), not_={filter to exclude}, where=lambda tok: bool."""
        for key, m in crit.items():
            if key in ('head', 'prev', 'next'):
                t = getattr(self, key)
                ok = (t is None) if m is None else (t is not None and t.matches(**m))
            elif key == 'children': ok = any(c.matches(**m) for c in self.children)
            elif key in ('feats', 'misc'): ok = (
                all(test(getattr(self, key).get(k), v) for k, v in m.items()) if not any_
                else any(test(getattr(self, key).get(k), v) for k, v in m.items())
            )
            elif key == 'mwt': ok = (self.mwt is not None) == m
            else: ok = test(getattr(self, key), m)
            if not ok: return False
        if not_ is not None and self.matches(**not_): return False
        return where(self) if where else True

    def __repr__(self): return f'{self.id}:{self.form}'


class Mwt:
    """Multiword token line (e.g. 10-11 στην). Holds references to its word Toks, so it survives reordering."""
    def __init__(self, toks, form, misc=None):
        self.toks, self.form, self.misc = toks, form, misc or {}
        self._orig_last = toks[-1].form  # what the last word looked like when the file was read

    @property
    def form(self):
        if callable(self._form):  # computed MWTs (e.g. the phonological ones)
            return self._form(self.toks)
        now, then = self.toks[-1].form, self._orig_last
        if now == then or not self._form.lower().endswith(then.lower()):
            return self._form
        return self._form[:len(self._form) - len(then)] + now  # swap the suffix, keep the front part

    @form.setter
    def form(self, v):
        self._form = v


class Sentence:
    def __init__(self, meta_lines, rows):
        self.meta = {}
        for l in meta_lines:
            k, sep, v = l[1:].strip().partition(' = ')
            self.meta[k] = v if sep else None
        self.toks, self.mwts, byid = [], [], {}
        for r in rows:
            if '.' in r[0]: raise ValueError('empty nodes (e.g. 5.1) are not supported')
            if '-' not in r[0]: byid[r[0]] = Tok(self, r); self.toks.append(byid[r[0]])
        for t in self.toks: t.head = byid.get(t.head)             # '0' -> None (root)
        for r in rows:
            if '-' in r[0]:
                a, b = map(int, r[0].split('-'))
                self.mwts.append(Mwt([byid[str(i)] for i in range(a, b + 1)], r[1], parse_kv(r[9])))
        self.before = str(self)

    def find(self, **crit): return [t for t in self.toks if t.matches(**crit)]

    def move(self, tok, after=None, before=None):
        """Move tok right after / before another token. Heads are object references, so ids fix themselves."""
        self.toks.remove(tok)
        self.toks.insert(self.toks.index(after) + 1 if after else self.toks.index(before), tok)

    def make_mwt(self, toks, form, **misc):
        """Glue adjacent words into one multiword token with surface form `form`."""
        self.mwts.append(Mwt(list(toks), form, misc))

    def text(self):
        """Rebuild '# text' from the tokens (MWT surface forms replace their parts; honours SpaceAfter=No)."""
        starts, inside = {m.toks[0]: m for m in self.mwts}, {t for m in self.mwts for t in m.toks}
        out = ''
        for t in self.toks:
            if t in inside and t not in starts: continue
            u = starts.get(t, t)
            out += u.form + ('' if u.misc.get('SpaceAfter') == 'No' else ' ')
        return out.strip()

    def __str__(self):
        starts = {m.toks[0]: m for m in self.mwts}
        lines = ['# ' + k + ('' if v is None else f' = {v}') for k, v in self.meta.items()]
        for t in self.toks:
            if t in starts:
                m = starts[t]
                lines.append('\t'.join([f'{m.toks[0].id}-{m.toks[-1].id}', m.form, *['_'] * 7, fmt_kv(m.misc)]))
            lines.append('\t'.join([str(t.id), t.form, t.lemma, t.upos, t.xpos, fmt_kv(t.feats, True),
                                    str(t.head.id if t.head else 0), t.deprel, t.deps, fmt_kv(t.misc)]))
        return '\n'.join(lines) + '\n'


def read(path):
    sents, meta, rows = [], [], []
    for line in open(path, encoding='utf8').read().split('\n') + ['']:
        if line.startswith('#'): meta.append(line)
        elif line.strip(): rows.append(line.split('\t'))
        elif meta or rows: sents.append(Sentence(meta, rows)); meta, rows = [], []
    return sents


def write(sents, path):
    with open(path, 'w', encoding='utf8') as f: f.write('\n'.join(str(s) for s in sents) + '\n')


# ───────────────────────────── validation ─────────────────────────────
def validate(s):
    """Returns a list of problems (strings starting with 'WARN' are soft: e.g. non-projectivity)."""
    errs = []
    if len([t for t in s.toks if t.head is None]) != 1: errs.append('sentence must have exactly one root')
    for t in s.toks:
        if t.head is not None and t.head not in s.toks: return errs + [f'{t}: head is not in the sentence']
        if (t.head is None) != (t.deprel == 'root'): errs.append(f'{t}: head 0 and deprel root must go together')
        if t.upos not in UPOS: errs.append(f'{t}: unknown UPOS {t.upos}')
        x, seen = t, set()                                       # walk up; ending on a revisited token = cycle
        while x and x not in seen: seen.add(x); x = x.head
        if x: errs.append(f'{t}: dependency cycle')
    for m in s.mwts:
        ids = [t.id for t in m.toks]
        if ids != list(range(ids[0], ids[0] + len(ids))): errs.append(f'MWT {m.form}: words are not contiguous')
    if any(n > 1 for n in Counter(t for m in s.mwts for t in m.toks).values()): errs.append('overlapping MWTs')
    arcs = [(min(t.id, t.head.id), max(t.id, t.head.id), t) for t in s.toks if t.head]
    errs += [f'WARN non-projective: {t} x {u}' for a, b, t in arcs for c, d, u in arcs if a < c < b < d]
    return errs


# ───────────────────────────── helpers for rules ─────────────────────────────
RULES = []

def rule(f):
    RULES.append(f)
    return f          # rules run in the order they are defined, on every sentence

def keep_case(old:str, new:str):
    fully_upper = old[-1].isupper()
    if fully_upper: return new.upper()
    return new[0].upper() + new[1:] if old[:1].isupper() else new

def is_accented(_str:str):
    """True if the syllable carries a greek accent mark."""
    return "\u0301" in unicodedata.normalize("NFD", _str)

def stress_position(word:str) -> int|None:
    """Accented syllable counted from the end (1 = last), or None."""
    nuclei = re.findall(VOWELS, word)
    return next((i for i, nucleus in enumerate(reversed(nuclei), 1) if is_accented(nucleus)), None)

def place_stress(word:str, syllables_from_end:int) -> str:
    """Move the accent to the given syllable (1 = last). Shorter words get it on their first syllable."""
    nuclei = list(re.finditer(VOWELS, word))
    target = nuclei[max(len(nuclei) - syllables_from_end, 0)].end() - 1   # a diphthong takes it on its 2nd letter
    bare = unicodedata.normalize('NFC', unicodedata.normalize('NFD', word).replace('\u0301', ''))
    accented = unicodedata.normalize('NFC', bare[target] + '\u0301')
    return bare[:target] + accented + bare[target + 1:]

def lex(s:Sentence, old_lemma:str, new:str, **crit):
    """Replace every token whose lemma is `old_lemma` by `new` (sets form AND lemma, keeps capitalisation)."""
    for t in s.find(lemma=old_lemma, **crit):
        t.form, t.lemma = keep_case(t.form, new), new

def inflect(t:Tok, new:str):
    """Changes the surface form while preserving the original lemma."""
    t.form = keep_case(t.form, new)


def no_elision(t:Tok|None) -> str|None:
    """
    Ensures that a token with an elision apostrophe is returned to its full form.
    DOES NOT COVER VERB FORMS, SUCH AS IN el_gud-ud-train-403:
    «'πε το τζ̆αι σ' εμέναν τζ̆αι σκέφτηκα μ' έναν σμπάρον δυο τριγώνια».
    NEEDS FIX.

    Use clitics_after_verb.+\n.+' in editor to find examples
    """
    if t is None:
        return None

    if t.matches(form=R("(?i)έν'")): # exception = "είμαι" forms at the moment
        return t.form

    det_pron_forms_dict = { # organized into (case, person)
        'Acc': ['με', 'σε'],
        'Gen': ['μου', 'σου']
    }

    elision = "'’"
    if t.form[-1] in elision:
        if t.matches(upos={"ADP", "SCONJ", "CCONJ"}):
            t.form = t.lemma
        elif t.matches(upos={"DET", "PRON"}):
            t.form = det_pron_forms_dict[t.feats['Case']][int(t.feats['Person'])-1]

    return t.form

# ───────────────────────────── RULES SECTION ─────────────────────────────
# CAPITALIZATION ?
@rule
def kai(s): lex(s, 'και', 'τζ̆αι')                     # note: τζ̆ = τζ + U+0306 (as in the treebank)

@rule
def den(s): lex(s, 'δεν', 'εν', upos='PART')

@rule
def tha(s): lex(s, 'θα', 'εννά')

@rule
def oxi(s): lex(s, 'όχι', 'όι')

@rule
def apo(s): lex(s, 'από', 'που', mwt=False)

@rule
def ante(s): lex(s, 'άντε', 'άτε')

@rule
def adv_poly(s): lex(s, 'πολύ', 'πολλά', upos='ADV')

@rule
def adv_tora(s): lex(s, 'τώρα', 'τωρά', upos='ADV')

@rule
def adv_edw(s): lex(s, 'εδώ', 'δαμαί', upos='ADV', where= lambda t: 'fixed' not in {
                                                                        getattr(t.next, 'deprel', None),
                                                                        getattr(t.prev, 'deprel', None),
                                                                        t.deprel,
                                                                    }, mwt=False)

@rule
def adv_ekei(s): lex(s, 'εκεί', 'τζ̆ειαμαί', upos='ADV', where= lambda t: 'fixed' not in {
                                                                        getattr(t.next, 'deprel', None),
                                                                        getattr(t.prev, 'deprel', None),
                                                                        t.deprel,
                                                                    }, mwt=False)

#@rule
#def adv_poly(s): lex(s, 'πολύ', 'πολλά', upos='ADV')
DIPHTHONGS = r'[εαου][ίι]|[εαο][υύ]'
VOW = r'[αάεέιίϊΐοόυύΰηήωώ]'
VOWELS = rf'(?i:{DIPHTHONGS}|{VOW})'
FRONT = r'(?:[εέιίηήυύ]|[αεου][ιί])'                   # front vowels: ε ι η υ αι ει οι υι (accented or not)
KAPPA = R(rf'(?<![γκσΓΚΣ])[κΚ](?={FRONT})')            # κ before a front vowel; not in γκ, κκ, σκ  (ASSUMPTION: edit me)

# The κ of -ηκε or πλέκ-ει: only an inflectional ending follows it. Verbs keep this one.
VERB_FINAL_KAPPA = R(r'[κΚ](?=(?:ε|έ|ες|ετε|ει|εί|εις|είς|είτε|εται|εσαι|εστε)$)')

def palatalize(word:str, is_verb:bool) -> str:
    kept = VERB_FINAL_KAPPA.search(word) if is_verb else None
    kept_at = kept.start() if kept else None
    return KAPPA.sub(lambda m: m.group() if m.start() == kept_at else keep_case(m.group(), 'τζ̆'), word)

FRICATIVE = r''
STOP = r''

@rule
def palatal_k(s):
    ## 77 Newton + 51! + 111!!!
    ## Verbs keep a κ that stands right before the ending (εγεννήθηκε, πλέκει).
    for t in s.find(not_=dict(upos='PROPN'), mwt=False):   # names untouched; words inside MWTs untouched (exceptions live here)
        is_verb = t.upos in ('VERB', 'AUX')
        t.form, t.lemma = palatalize(t.form, is_verb), palatalize(t.lemma, is_verb)

CHI = R(rf'(?<![γκσΓΚΣ])[χΧ](?={FRONT})')
@rule
def x_to_aspirated_s(s):
    ## 77 Newton + 51! + 111!!!
    ## Can apply at end of stem! However, only on colloquial or very common words...
    for t in s.find(not_=dict(upos='PROPN'), mwt=False):   # names untouched; words inside MWTs untouched (exceptions live here)
        if t.lemma == 'τύχη': continue # apparently this is an exception according to Newton
        sub = lambda x: CHI.sub(lambda m: keep_case(m.group(), 'σ̆'), x)
        t.form, t.lemma = sub(t.form), sub(t.lemma)

# ── verbs ──
# Order matters: lexical, stem, augment, endings. All of them run after palatal_k, which would otherwise
# turn the κ they insert (δουλεύκει) into τζ̆.
VERBAL = dict(upos={'VERB', 'AUX'}, mwt=False, not_=dict(lemma='είμαι'))

def word_table(smg_forms:str, cypriot_forms:str) -> dict[str, str]:
    return dict(zip(smg_forms.split(), cypriot_forms.split(), strict=True))

# Verbs that change by stem: SMG lemma -> (Cypriot lemma, substitutions applied in order to the form)
STEM_VERBS = {
    'έρχομαι': ('έρκουμαι', [(R('ρχ'), 'ρκ'), (R('ρθ'), 'ρτ')]),
    'βάζω':    ('βάλλω',    [(R('β([αά])ζ'), r'β\1λλ')]),
    'βγάζω':   ('φκάλλω',   [(R('βγ'), 'φκ'), (R('φκ([αά])ζ'), r'φκ\1λλ')]),
    'πηγαίνω': ('πηαίννω',  [(R('(π[ηή])γα([ιί])ν'), r'\1α\2νν'), (R('(π[ηή])γ'), r'\1')]),
    'φεύγω':   ('φεύκω',    [(R('φε([υύ])γ'), r'φε\1κ')]),     # perfective stems (έφυγα) do not match
}

# Suppletive verbs: SMG lemma -> (Cypriot lemma, {SMG form: Cypriot form}). Other forms (είπα, είδα) stay.
# Past forms carry no augment here: syllabic_augment adds it.
TABLE_VERBS = {
    'λέω': ('λαλώ', word_table(
        'λέω λες λέει λέμε λέτε λένε λεν έλεγα έλεγες έλεγε λέγαμε λέγατε έλεγαν',
        'λαλώ λαλείς λαλεί λαλούμε λαλείτε λαλούν λαλούν λαλούσα λαλούσες λαλούσε λαλούσαμε λαλούσατε λαλούσαν')),
    'βλέπω': ('θωρώ', word_table(
        'βλέπω βλέπεις βλέπει βλέπουμε βλέπετε βλέπουν έβλεπα έβλεπες έβλεπε βλέπαμε βλέπατε έβλεπαν',
        'θωρώ θωρείς θωρεί θωρούμε θωρείτε θωρούν θωρούσα θωρούσες θωρούσε θωρούσαμε θωρούσατε θωρούσαν')),
    'μένω': ('μεινίσκω', word_table(
        'μένω μένεις μένει μένουμε μένετε μένουν έμενα έμενες έμενε μέναμε μένατε έμεναν',
        'μεινίσκω μεινίσκεις μεινίσκει μεινίσκουμε μεινίσκετε μεινίσκουν μείνισκα μείνισκες μείνισκε μεινίσκαμε μεινίσκατε μείνισκαν')),
    'δίνω': ('διώ', word_table(
        'δίνω δίνεις δίνει δίνουμε δίνετε δίνουν έδωσα έδωσες έδωσε δώσαμε δώσατε έδωσαν',
        'διώ διάς διά διούμε διάτε διούν έδωκα έδωκες έδωκε δώκαμε δώκατε έδωκαν')),
}

@rule
def verb_lexical(s):
    # κάνω -> κάμνω is pending: the treebank gives it no Aspect, which the stem choice needs
    for t in s.find(**VERBAL):
        form = t.form.lower()
        if t.lemma in STEM_VERBS:
            new_lemma, substitutions = STEM_VERBS[t.lemma]
            for pattern, replacement in substitutions:
                form = pattern.sub(replacement, form)
        elif t.lemma in TABLE_VERBS and form in TABLE_VERBS[t.lemma][1]:
            new_lemma, forms = TABLE_VERBS[t.lemma]
            form = forms[form]
        else:
            continue
        if form != t.form.lower():
            inflect(t, form)
        t.lemma = new_lemma

# Stem rules change the lemma of every form, and the form only outside the perfective stem.
IMPERFECTIVE_STEM = dict(feats={'Aspect': lambda v: v != 'Perf', 'VerbForm': lambda v: v != 'Part'})
EYKO_LEMMA = R('([εα][υύ])(ω|ομαι)$')
EYKO_STEM = R(rf'(?i)^(.*[εα][υύ])(?={VOW})')                  # last ευ/αυ before a vowel
NU_LEMMA = R('([ώύάέίή])ν(ω)$')                                # a single ν; covers αίνω and είνω through ί
NU_STEM = R(rf'(?i)^(.*)(?<!ν)ν(?={VOW})')                     # last single ν before a vowel
NU_DOUBLING_SKIPPED = R('κάνω$|^δίνω$|^μένω$')                 # κάνω is pending, the other two are lexical

@rule
def verb_eyko(s):
    for t in s.find(**VERBAL, lemma=EYKO_LEMMA):
        t.lemma = EYKO_LEMMA.sub(r'\1κ\2', t.lemma)
        if t.matches(**IMPERFECTIVE_STEM):
            t.form = EYKO_STEM.sub(r'\1κ', t.form)

@rule
def verb_nu_doubling(s):
    # No exception list yet, so e.g. σημαίνω is doubled too
    for t in s.find(**VERBAL, where=lambda t: NU_LEMMA.search(t.lemma) and not NU_DOUBLING_SKIPPED.search(t.lemma)):
        t.lemma = NU_LEMMA.sub(r'\1νν\2', t.lemma)
        if t.matches(**IMPERFECTIVE_STEM):
            t.form = NU_STEM.sub(r'\1νν', t.form)

CONSONANTS = "βγδζθκλμνξπρστφχψ"
GREEK_CONSONANTS = R(rf'^[{CONSONANTS}]', re.I)
AUGMENT_PREFIX = R(r'^[εέ]', re.I)

@rule
def syllabic_augment(s):
    """Preserve syllabic augment in past-tense verbs. See sent. 99, 148! """

    for t in s.find(
        upos='VERB',
        feats={
            'Tense': 'Past',
            'Mood': 'Ind'
        },
        mwt=False
    ):

        # Only consonant-initial lemmas
        if not GREEK_CONSONANTS.match(t.lemma):
            continue

        # Only consonant-initial forms
        if not GREEK_CONSONANTS.match(t.form):
            continue

        # Add unstressed syllabic augment
        t.form = keep_case(
            t.form,
            'ε' + t.form.lower()
        )

FINITE_INDICATIVE = {'VerbForm': 'Fin', 'Mood': 'Ind'}
NON_PAST = {**FINITE_INDICATIVE, 'Tense': lambda v: v != 'Past'}
PAST_TENSE = {**FINITE_INDICATIVE, 'Tense': 'Past'}

def swap_suffix(form:str, suffixes:dict[str, str]) -> tuple[str, str|None]:
    """Apply the first suffix that matches. Returns (form, matched suffix or None)."""
    for old, new in suffixes.items():
        if form.endswith(old):
            return form[:-len(old)] + new, old
    return form, None

CONTRACT_ENDINGS = {'άω': 'ώ', 'άει': 'ά', 'άμε': 'ούμεν', 'άνε': 'ούσιν', 'άν': 'ούσιν'}
MIN_SYLLABLES_AAO = 3                                          # keeps σπάω and σκάω out

def is_contract_lemma(lemma:str) -> bool:
    if lemma.endswith('ώ'):
        return True
    return (lemma.endswith('άω') and not lemma.endswith('πάω')
            and len(re.findall(VOWELS, lemma)) >= MIN_SYLLABLES_AAO)

@rule
def verb_contract(s):
    for t in s.find(**VERBAL, where=lambda t: is_contract_lemma(t.lemma)):
        if t.matches(feats=NON_PAST, not_=dict(feats={'Voice': 'Pass'})):
            t.form = swap_suffix(t.form, CONTRACT_ENDINGS)[0]
        if t.lemma.endswith('άω'):
            t.lemma = t.lemma[:-2] + 'ώ'

PASSIVE_PRESENT = {'όμαστε': 'ούμαστεν', 'ομαι': 'ουμαι', 'εστε': 'εστεν', 'ονται': 'ουνται'}
PASSIVE_IMPERFECT = {                                          # longer suffixes first
    'όντουσαν': 'ουνταν', 'όμασταν': 'ούμαστεν', 'όσασταν': 'ούσαστεν', 'όμαστε': 'ούμαστεν',
    'όσαστε': 'ούσαστεν', 'ονταν': 'ουνταν', 'όμουνα': 'ουμουν', 'όμουν': 'ουμουν',
    'όσουνα': 'ουσουν', 'όσουν': 'ουσουν', 'ότανε': 'ετουν', 'όταν': 'ετουν',
}
ANTEPENULT_STRESSED = {'όντουσαν', 'όμουνα', 'όμουν', 'όσουνα', 'όσουν', 'ότανε', 'όταν'}
DEPONENT_LEMMA = R('(ομαι|ουμαι)$')

@rule
def verb_passive(s):
    for t in s.find(**VERBAL):
        if not (t.matches(feats={'Voice': 'Pass'}) or t.matches(lemma=DEPONENT_LEMMA)):
            continue
        if t.matches(feats=NON_PAST):
            t.form = swap_suffix(t.form, PASSIVE_PRESENT)[0]
        elif t.matches(feats={**PAST_TENSE, 'Aspect': lambda v: v != 'Perf'}):
            form, suffix = swap_suffix(t.form, PASSIVE_IMPERFECT)
            t.form = place_stress(form, 3) if suffix in ANTEPENULT_STRESSED else form
        if t.lemma.endswith('ομαι'):
            t.lemma = t.lemma[:-4] + 'ουμαι'

THIRD_PLURAL = {'Person': '3', 'Number': 'Plur'}
NON_PAST_3PL = R('(ο[υύ]|[αά])νε?$')                           # έχουν, πάνε
PAST_3PL = R('(?<!ντ)([αά])νε?$')                              # έπαιξαν, but not passive γράφουνταν

@rule
def verb_3pl(s):
    for t in s.find(**VERBAL, feats={**FINITE_INDICATIVE, **THIRD_PLURAL}):
        pattern = PAST_3PL if t.matches(feats=PAST_TENSE) else NON_PAST_3PL
        form, count = pattern.subn(r'\1σιν', t.form)
        if not count:
            continue
        position = stress_position(form)
        if position is None:
            form = place_stress(form, 2)
        elif position > 3:                                     # the new syllable pushed the accent too far back
            form = place_stress(form, 3)
        t.form = form

@rule
def verb_final_nu(s):
    for t in s.find(**VERBAL, feats=FINITE_INDICATIVE):
        is_first_plural = t.matches(feats={'Person': '1', 'Number': 'Plur'}) and t.form.endswith('με')
        is_past_third_singular = (t.matches(feats={**PAST_TENSE, 'Person': '3', 'Number': 'Sing'})
                                  and t.form.endswith('ε'))
        if is_first_plural or is_past_third_singular:
            t.form += 'ν'

eimai_variant_forms = {
    "είναι": "ένι",
    "είμαστε": "είμαστεν", #-ιν
    "ήμασταν": "ήμαστεν", #-ον
    "ήταν": "ήτουν", # ήτον
    "είστε": "είσαστιν",
    "είσαστε": "είσαστιν",
}

eimai_variant_forms.update({"'"+k.lstrip("είή"): v for k, v in eimai_variant_forms.items()})
print(f"\n\n\n\n{eimai_variant_forms}\n\n\n\n")

EIMAI_APOSTROPHE_CONDITION = lambda x : (x.form.lower() in ('είναι', "'ναι")) and x.next is not None and (not x.next.matches(upos={"PUNCT", "INTJ"}))

@rule
def eimai(s):
    ## 89 Newton
    for t in s.find(lemma={"είμαι"}):
        key = t.form if t.form.lower() in eimai_variant_forms else None
        if not key:
            continue
        target_form = eimai_variant_forms[key.lower()]
        if EIMAI_APOSTROPHE_CONDITION(t):
            target_form = target_form[:-1] + "'"
        sub = lambda x : keep_case(x, target_form)
        t.form = sub(t.form)

LIGO = R(rf"^λ[ιί]γ")

@rule
def ligos_llios(s):
    new_maintain_case_and_accent = lambda m: keep_case(m.group(), 'λλι' if not is_accented(m.group()) else 'λλί')
    sub = lambda old: LIGO.sub(new_maintain_case_and_accent, old)
    for t in s.find(lemma={"λίγος", "λίγο"}, upos={'DET', "ADV"}):
        t.form, t.lemma = sub(t.form), sub(t.lemma)
        if t.form.lower()[-1] in ("ο","η") and (t.matches(feats={"Case": 'Acc', "Gender": "Neut"}, any_=True) or t.matches(upos="ADV")):
            t.form += 'ν'

NU_LEMMA_EXCEPTIONS = ['κάθε', 'κάτι']

@rule
def final_nu(s):
    ## This one can become a bit complicated with ADV and DET / PRON
    # I have also omitted verbs from this rule, it might be best to handle verbs separately.
    for t in s.find(upos={'NOUN', 'ADJ', 'VERB'},
                    form=R(r'[ιίοόαάεέηήυύ]$'),
                    not_=dict(feats={'PronType': 'Art'}),
                    mwt=False):
        feats = [{'Case': 'Acc', 'Number': 'Sing'},
                 {'Case': 'Nom', 'Number': 'Sing', 'Gender': 'Neut'},
                 ]
        if t.matches(feats=feats[0]):
            if t.form[-2:] != "ού":
                t.form += 'ν'
        elif t.matches(feats=feats[1]):
            if t.form[-2:] != "ού":
                t.form += 'ν'
                if t.lemma[-1] != 'ν': t.lemma += 'ν'



# ── clitics go after the verb ───
forms = "μου|σου|του|της|μας|σας|τους|με|σε|τον|την|τη|το|τα|τις|τες|μ'|σ'" ## we could filter by lemma ?
CLITIC = dict(upos='PRON', feats={'PronType': 'Prs', 'Poss': None},           # personal, not possessive
              form=R(rf'(?i)^({forms})$'), ## case-insensitive match
              deprel={'obj', 'iobj', 'obl', 'expl'}, mwt=False)
REVERSE_CLUSTER = False            # μου το είπε → είπεν το μου (True) or είπε μου το (False)
MAINTAIN_PROCLISIS_IF_VERB_CHILDREN_ARE = [                      ### contexts where the clitic stays before the verb
    dict(upos='SCONJ', where=lambda t: t.next and t.next.form not in ('και', 'τζ̆αι')),                    #   ότι τον ξέρω -> ότι  (αν και τον είδα -> αν τζαι είδα τον)
    dict(lemma={'θα', 'εννά', 'ας'}),                        #   εννά μου πει
    dict(feats={'Polarity': 'Neg'}, where=lambda t: t.next and t.next.form not in ('και', 'τζ̆αι')),                 #   negation: uncomment to keep εν μου το είπε
    dict(feats={'PronType': 'Int'})
]

@rule
def clitics_after_verb(s):
    """
    Move pronominal clitics from before their verb to after it.

    Cypriot Greek places clitic pronouns after the verb (Newton, pp. 64-5),
    where Standard Greek has them before it, e.g. "τον είδα" -> "είδα τον".
    For each verb (or the copula είμαι), the contiguous run of clitics
    immediately preceding it and depending on it is collected as a cluster
    and repositioned after the verb.

    A verb is skipped when:
      - the sentence contains no clitics;
      - it is an auxiliary other than είμαι;
      - it has a child in KEEP_BEFORE_IF_VERB_HAS_CHILD (a trigger that keeps
        clitics proclitic) and is not preceded two words earlier by και/τζ̆αι
        (cf. "An tze (*ton) ida ton", Stergios, Cypriot clitic positioning account, p. 5);
      - no clitics directly precede it.

    """
    if not s.find(**CLITIC):
        logging.info('No valid clitics')
        return
    for verb in s.find(upos={'VERB', 'AUX'}):
        if verb.matches(upos="AUX") and not verb.matches(lemma="είμαι"):
            continue
        if any(verb.matches(children=c) for c in MAINTAIN_PROCLISIS_IF_VERB_CHILDREN_ARE):
            continue
            #two_words_ago = verb.prev.prev.form or None
            #if two_words_ago not in ('και', 'τζ̆αι'): ## exclusion --> A dynamic account of clitic positioning in Cypriot Greek, page 5 "An tze (*ton) ida ton."
            #    continue
        cluster, t = [], verb.prev
        while t and t.head is verb and t.matches(**CLITIC): # gather all clitics positioned before their verb
            cluster.insert(0, t)
            t = t.prev
        if not cluster:
            continue

        no_previous_token = cluster[0].prev is None
        punct_before_token = cluster[0].prev.matches(upos='PUNCT') if not no_previous_token else False
        sentence_initial = no_previous_token or (punct_before_token and cluster[0].prev.prev is None)

        flag = verb.misc.pop('SpaceAfter', None)  # checks whether verb was in front of punctuation
        anchor = verb

        for c in (reversed(cluster) if REVERSE_CLUSTER else cluster):
            s.move(c, after=anchor)
            anchor = c

        if flag:
            anchor.misc['SpaceAfter'] = flag

        if sentence_initial:                          # Μου το είπε → Είπε το μου
            for c in cluster:
                c.form = c.form.lower()
            verb.form = verb.form[:1].upper() + verb.form[1:]

        cluster[-1].form = no_elision(cluster[-1]) #never allow for apostrophe if one existed

# the following two are restricted to DET, so they cannot affect relevant personal pronouns
@rule
def definite_articles(s):
    # 3rd person singular accusative, feminine: τη / την → την
    for t in s.find(upos='DET', feats={'PronType': 'Art', 'Definite': 'Def','Case': 'Acc',
            'Number': 'Sing','Gender': 'Fem'},form=R(r'^(?i:τη)$')):
        inflect(t, 'την')

    # 3rd person singular accusative, masculine: το / τον → τον
    for t in s.find(upos='DET',feats={'PronType': 'Art','Definite': 'Def','Case': 'Acc',
            'Number': 'Sing','Gender': 'Masc'},form=R(r'^(?i:το)$')):
        inflect(t, 'τον')

    # 3rd person plural accusative, feminine: τις → τες
    for t in s.find(upos='DET',feats={'PronType': 'Art','Definite': 'Def','Case': 'Acc',
            'Number': 'Plur','Gender': 'Fem'},form=R(r'^(?i:τις)$')):
        inflect(t, 'τες')

@rule
def indefinite_articles_and_nums(s):
    # Singular nominative, feminine: μία / μια → μια
    for t in s.find(upos={'DET', 'NUM'}, feats={'Case': 'Nom', 'Number': 'Sing','Gender': 'Fem' }, form=R(r'^(?i:μία)$')):
        inflect(t, 'μια')

    # Singular nominative/accusative, neuter & singular accusative, masculine: ένα / έναν → έναν
    for t in s.find(upos={'DET', 'NUM'},feats={'Case': 'Nom', 'Number': 'Sing', 'Gender': 'Neut'},form=R(r'^(?i:ένα)$')):
        inflect(t, 'έναν')

    for t in s.find(upos={'DET', 'NUM'}, feats={'Case': 'Acc','Number': 'Sing', 'Gender': {'Neut', 'Masc'} }, form=R(r'^(?i:ένα)$')):
        inflect(t, 'έναν')

    # Singular accusative, feminine: μία / μια → μιαν
    for t in s.find( upos={'DET', 'NUM'}, feats={'Case': 'Acc', 'Number': 'Sing','Gender': 'Fem'},form=R(r'^(?i:μία|μια)$')):
        inflect(t, 'μιαν')

    # Singular genitive, feminine: μίας / μιας → μιας
    for t in s.find(upos={'DET', 'NUM'},feats={'Case': 'Gen', 'Number': 'Sing','Gender': 'Fem'},form=R(r'^(?i:μίας)$')):
        inflect(t, 'μιας')

    # Singular genitive, masculine/neuter: ενός → ενιού
    for t in s.find(upos={'DET', 'NUM'},feats={'Case': 'Gen', 'Number': 'Sing','Gender': {'Masc', 'Neut'}},form=R(r'^(?i:ενός)$')):
        inflect(t, 'ενιού')

@rule
def personal_pronouns(s):
    # 1st and 2nd person singular accusative, stressed type: Forms ending in -α → -αν (e.g. εμένα → εμέναν, εσένα → εσέναν)
    for t in s.find(upos='PRON',feats={'Person': {'1', '2'},'Number': 'Sing','Case': 'Acc'},form=R(r'α$')):
        inflect(t, t.form + 'ν')

    # 3rd person singular accusative, feminine, unstressed: τη / την → την
    for t in s.find(upos='PRON',
        feats={'Person': '3','Number': 'Sing','Gender': 'Fem','Case': 'Acc' }, form=R(r'^(?i:τη|την)$')):
        inflect(t, 'την')

    # 3rd person singular accusative, masculine, unstressed: το / τον → τον
    for t in s.find(upos='PRON',feats={'Person': '3',
            'Number': 'Sing','Gender': 'Masc','Case': 'Acc' },form=R(r'^(?i:το|τον)$')):
        inflect(t, 'τον')

    # 3rd person plural accusative, feminine, unstressed τις → τες
    for t in s.find(upos='PRON',feats={'Person': '3','Number': 'Plur',
            'Gender': 'Fem','Case': 'Acc'},form=R(r'^(?i:τις)$')):
        inflect(t, 'τες')

# All inflected forms of αυτός receive the Cypriot lemma τούτος
@rule
def demonstrative_pronouns_and_det(s):
    # Singular nominative, masculine: αυτός → τούτος
    for t in s.find( upos={'PRON', 'DET'},lemma='αυτός', feats={'Number': 'Sing',
            'Gender': 'Masc','Case': 'Nom'}):
        t.form = keep_case(t.form, 'τούτος')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Singular nominative, feminine: αυτή → τούτη
    for t in s.find( upos={'PRON', 'DET'},lemma='αυτός', feats={'Number': 'Sing','Gender': 'Fem','Case': 'Nom' }):
        t.form = keep_case(t.form, 'τούτη')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Singular nominative/accusative, neuter & Singular accusative, masculine: αυτό / αυτόν → τούτον
    for t in s.find(upos={'PRON', 'DET'}, lemma='αυτός',feats={
            'Number': 'Sing','Gender': 'Neut','Case': {'Nom', 'Acc'}}):
        t.form = keep_case(t.form, 'τούτον')
        t.lemma = 'τούτος'
        if t.prev: t.prev.form = no_elision(t.prev)  # repair previous word

    for t in s.find(upos={'PRON', 'DET'}, lemma='αυτός',feats={
            'Number': 'Sing','Gender': 'Masc','Case': 'Acc'}):
        t.form = keep_case(t.form, 'τούτον')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Singular genitive, masculine/neuter: αυτού → τούτος
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός', feats={
            'Number': 'Sing','Gender': {'Masc', 'Neut'},'Case': 'Gen'}):
        t.form = keep_case(t.form, 'τούτος')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Singular genitive, feminine: αυτής → τούτης
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός',feats={
            'Number': 'Sing','Gender': 'Fem','Case': 'Gen'}):
        t.form = keep_case(t.form, 'τούτης')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Singular accusative, feminine: αυτή(ν) → τούτην
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός',feats={
            'Number': 'Sing', 'Gender': 'Fem','Case': 'Acc'}):
        t.form = keep_case(t.form, 'τούτην')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Plural nominative, masculine: αυτοί → τούτοι
    for t in s.find( upos={'PRON', 'DET'},lemma='αυτός',feats={
            'Number': 'Plur','Gender': 'Masc','Case': 'Nom'}):
        t.form = keep_case(t.form, 'τούτοι')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Plural nominative, feminine: αυτές → τούτες
    for t in s.find(upos={'PRON', 'DET'}, lemma='αυτός', feats={
            'Number': 'Plur','Gender': 'Fem', 'Case': 'Nom'}):
        t.form = keep_case(t.form, 'τούτες')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Plural nominative/accusative, neuter: αυτά → τούτα
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός',feats={
            'Number': 'Plur','Gender': 'Neut','Case': {'Nom', 'Acc'}}):
        t.form = keep_case(t.form, 'τούτα')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Plural genitive, all genders: αυτών → τούτων
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός',feats={
            'Number': 'Plur', 'Gender': {'Masc', 'Fem', 'Neut'},'Case': 'Gen'}):
        t.form = keep_case(t.form, 'τούτων')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    # Plural accusative, masculine: αυτούς → τούτους
    for t in s.find(upos={'PRON', 'DET'},lemma='αυτός',feats={'Number': 'Plur',
            'Gender': 'Masc','Case': 'Acc'}):
        t.form = keep_case(t.form, 'τούτους')
        t.lemma = 'τούτος'
        if t.prev : t.prev.form = no_elision(t.prev)  # repair previous word

    for t in s.find(upos={'PRON', 'DET'}, form=R(r'^(?i:ε(?:κ|τζ̆)ε[ίι]ν)'), feats={'PronType': 'Dem'}):
        remove_e = lambda x: x[1:] if x[0].lower() == 'ε' else x
        t.form = keep_case(t.form, remove_e(t.form))
        if t.prev : t.prev.form = no_elision(t.prev) # repair previous word
        t.lemma = remove_e(t.lemma)
        if t.feats['Case'] == 'Acc':
            if VOWELS.find(t.form[-1]) > -1 : t.form += 'ν'

CONSONANT_GROUPS = {
    "voiceless_stops": ["π", "τ", "κ"],
    "voiced_fricatives": ["β", "δ", "γ"],
    "voiceless_fricatives": ["φ", "θ", "χ"],
    "voiceless_sibilants": ["σ", "ς"],
    "voiced_sibilants": ["ζ"],
    "voiced_liquids": ["λ", "ρ"],
    "voiced_nasals": ["μ", "ν"],
    "double": ["ξ", "ψ"],
}

# Πρέπει να ρωτήσουμε κατά πόσο αυτές οι λέξεις είναι σωστές/επαρκείς
EUPHONIC_TRIGGERS = ["τον", "την", "τις", "τες", "εν", "δεν", "μη", "μην", "αν", "εάν", "άμα"]

def is_valid_cluster_for_euphonic(cluster, count_voiced_stops=True):
    """The coverage of this filter is not perfect - e.g. does not differentiate [c] from [k].
    However, it should be good enough for our purposes, since the rule itself is unlikely to have full
    coverage in natural language."""

    assert len(cluster) == 2

    if cluster[0] not in CONSONANTS:
        return False

    if not count_voiced_stops:
        if cluster in ("μπ", "ντ", "γκ", "γγ"):
            return False

    double = f"[{''.join(CONSONANT_GROUPS['double'])}]"
    geminate_or_doubles = R(rf"^({CONSONANTS})\1+|^{double}", re.I)
    voiced_sibilants = R(rf"^[{''.join(CONSONANT_GROUPS['voiced_sibilants'])}]|^τζ", re.I)

    if re.match(geminate_or_doubles, cluster) or re.match(voiced_sibilants, cluster):
        return True

    if cluster[1] not in CONSONANTS: # since [0] is not double, if second letter is vowel, it is invalid
        return False

    comp1 = [(gr, c) for gr, con in CONSONANT_GROUPS.items() for c in con if cluster[0] == c][0]
    comp2 = [(gr, c) for gr, con in CONSONANT_GROUPS.items() for c in con if cluster[len(comp1[1]):] == c][0]
    type1 = comp1[0]
    type2 = comp2[0]

    if type1 == type2 or type1.startswith('voiceless') and type2.startswith('voiced'):
        return False
    return True

@rule
def euphonic_prothesis(s):
    """Currently, this rule writes MGloss as euphonic-??? to avoid having to use a translation library."""
    # Newton p. 83, 3.2.6
    for v in s.find(upos='VERB', feats={'VerbForm': 'Fin'}, where= lambda x: is_valid_cluster_for_euphonic(x.form[:2])):
        previous = v.prev.form if v.prev else None
        if previous in EUPHONIC_TRIGGERS:
            v.form = "ι-" + v.form
            v.misc['MSeg'] = v.form
            v.misc['MGloss'] = 'euphonic-???' ## I did not want to import a translation library, so I'm leaving as is for now.

@rule
def tountos_tzeintos_mwt(s):
    for t in s.find(upos={"DET", "PRON"},
                    form=R(r'^(?i:τούτ)|^(?i:τζ̆ε[ιί])'), mwt=False, # ε not followed by ι
                    ):
        #, feats = {'Polarity': 'Neg'}, any_ = True
        if not t.next or not t.next.matches(feats={'PronType': 'Art'}):
            continue

        match_length = re.search(R(r'^(?i:τού)|^(?i:τζ̆ε[ιί])'), t.form).end()

        final_form = keep_case(t.form, f'{t.form[:match_length]}ν{'τ'+t.next.form if t.next.form[0].lower() != 'τ' else t.next.form}')

        if "SpaceAfter" in t.next.misc:
            s.make_mwt([t, t.next], final_form,
                       SpaceAfter="No")

        else:
            s.make_mwt([t, t.next], final_form)


@rule
def annen_ennen_mwt(s):
    for t in s.find(feats={'Polarity': 'Neg'},
                    form=R(r'^(?i:[εα]ν)$'), mwt=False,  # ε not followed by ι
                    ):
        # , feats = {'Polarity': 'Neg'}, any_ = True
        if not t.next or not t.next.matches(form=R(r"^(?i:έν')$"),
                                            mwt=False):
            continue
        
        l = 'αέ' if t.form[0].lower() in ('α', 'ά') else 'έε'
        final_form = keep_case(t.form, f"{l[0]}νν{l[1]}ν'")

        if "SpaceAfter" in t.next.misc:
            s.make_mwt([t, t.next], final_form,
                       SpaceAfter="No")

        else:
            s.make_mwt([t, t.next], final_form)

@rule
def phonological_mwt(s):
    """
    This must fire after all rules.
    ...-ου ε-... -> ...-ο-...
    """
    for t in s.find(not_=dict(upos={"DET", "PRON", "NOUN", "VERB"}),
                    form=R(r'(?i:ο[υύ])$'), mwt=False, # ε not followed by ι
                    ):
        #, feats = {'Polarity': 'Neg'}, any_ = True
        if not t.next or not t.next.matches(form=R(r'^[εέ](?![ϊΐιίυύΰϋ])'),
                                            not_=dict(upos={"NOUN"}),  mwt=False) or len(t.next.form) > 5:
            continue

        assert isinstance(t.form, str) == True

        prev_hits:list[str] = re.findall(R(VOWELS), t.form[:-2])
        last = prev_hits[-1] if prev_hits else None
        my_prev_syll_is_accented = is_accented(last) if last is not None else False

        after_hits:list[str] = re.findall(R(VOWELS), t.next.form[1:])
        first = after_hits[0] if after_hits else None
        the_next_syll_is_accented = is_accented(first) if first is not None else False

        my_segment_is_accented = is_accented(t.form[-2:]) or is_accented(t.next.form[0])

        if not my_segment_is_accented:
            # Skips for now, because the rule might over apply, enabling cases like που εν -> πον
            # ... but also που ξαναγύρισαν -> ποξαναγύρισαν. I am allowing verbs as the second
            # component of the multiword to enable cases such as που έχεις -> πόχεις. If we want to
            # exclude function words and only allow cases like που εννά -> πόννα
            continue

        if my_segment_is_accented and (my_prev_syll_is_accented or the_next_syll_is_accented):
            continue

        if "SpaceAfter" in t.next.misc:
            s.make_mwt([t, t.next], f'{t.form[:-2]}{"ό" if my_segment_is_accented else "ο"}{t.next.form[1:]}',
                       SpaceAfter="No")
        else:
            s.make_mwt([t, t.next], f'{t.form[:-2]}{"ό" if my_segment_is_accented else "ο"}{t.next.form[1:]}')



# ───────────────────────────── command line ─────────────────────────────
def convert(s, rules):
    """Apply rules in order; returns the names of the rules that changed the sentence."""
    fired = []
    for r in rules:
        snapshot = str(s)
        r(s)
        if str(s) != snapshot: fired.append(r.__name__)
    if fired:
        new = s.text()
        if new != s.meta.get('text'): s.meta['text_orig'], s.meta['text'] = s.meta.get('text'), new
        s.meta['rules'] = ', '.join(fired)
    return fired

def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('-o', '--output', help='write the converted CoNLL-U here')
    ap.add_argument('--diff', nargs='?', const='text', choices=['text', 'conllu'],
                    help='print before/after of every changed sentence (text, or full conllu diff)')
    ap.add_argument('--only', help='comma-separated rule names to run (default: all)')
    args = ap.parse_args()

    rules = [r for r in RULES if not args.only or r.__name__ in args.only.split(',')]
    sents, changed, bad = read(args.input), 0, 0
    if args.diff: Path('differences.conllu').unlink(missing_ok=True)
    if args.diff: Path('before_and_after.txt').unlink(missing_ok=True)
    for s in sents:
        fired = convert(s, rules)
        changed += bool(fired)
        if fired and args.diff:
            print(f"[{s.meta.get('sent_id')}] {s.meta['rules']}")
            print(f"- {s.meta.get('text_orig', s.meta.get('text'))}\n+ {s.meta.get('text')}")
            if args.diff == 'conllu':
                diffs = '\n'.join(difflib.unified_diff(s.before.splitlines(), str(s).splitlines(), lineterm='', n=0))
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                log_entry = f"[{timestamp}]\n{diffs}\n"
                with open('differences.conllu', 'a', encoding='utf-8') as f:
                    f.write(log_entry)
            print()

            with open('before_and_after.txt', 'a', encoding='utf-8') as f:
                f.write(f"[{s.meta.get('sent_id')}] {s.meta['rules']}\n- {s.meta.get('text_orig', s.meta.get('text'))}\n+ {s.meta.get('text')}\n\n")
        problems = validate(s)
        bad += bool(problems)
        for p in problems: print(f"[{s.meta.get('sent_id')}] {p}", file=sys.stderr)
    if args.output: write(sents, args.output)
    print(f'{len(sents)} sentences, {changed} changed, {bad} with validation problems', file=sys.stderr)

if __name__ == '__main__':
    main()
