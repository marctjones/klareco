"""A from-scratch, pure Python parser for Esperanto.

This parser is built on the 16 rules of Esperanto and does not use any
external parsing libraries like Lark. It performs morphological and syntactic
analysis to produce a detailed, Esperanto-native Abstract Syntax Tree (AST)."""
import re
import json
import logging
from functools import lru_cache
from copy import deepcopy
from pathlib import Path

from klareco.ast_storage import compact_ast, expand_ast

logger = logging.getLogger(__name__)

# Dictionary roots — the language's own vocabulary. This is the artifact the
# parser's NEGATIVE DETECTION rests on: "capitalised AND the root is not a known
# Esperanto morpheme -> proper noun". With an EMPTY lexicon that rule fires on
# every ordinary word it has never heard of.
#
# ⚠️ THIS FILE WENT MISSING IN THE JUNE 2026 MIGRATION AND THE PARSER CARRIED ON.
# `merged_roots.json` was absent, `DICTIONARY_ROOTS` silently became `set()`, and
# the parser ran on 2,481 Fundamento roots — which do not contain `centr`,
# `list`, `muze` or `krom`. Consequence, measured on the live store: 41.8% of all
# 5.39M sentences were given a `propra_nomo` SUBJECT, 700,925 of them an ordinary
# Esperanto word (`Ĝia` x29,222, `Krome` x6,369, `Ambaŭ` x4,783). See #821.
#
# CLAUDE.md: "A silently-degrading dependency is a bug." This was one, in the
# parser's own first twenty lines. It now FAILS LOUDLY.
_VOCAB_DIR = Path(__file__).parent.parent / "data" / "vocabularies"

def _load_root_lexicon() -> set:
    # merged_roots.json is the legacy artifact (a bare list). root_vocab.json is
    # the rebuilt one (scripts/index/build_root_lexicon.py) and carries provenance.
    legacy = _VOCAB_DIR / "merged_roots.json"
    if legacy.exists():
        return set(json.loads(legacy.read_text(encoding="utf-8")))
    rebuilt = _VOCAB_DIR / "root_vocab.json"
    if rebuilt.exists():
        return set(json.loads(rebuilt.read_text(encoding="utf-8"))["roots"])
    raise FileNotFoundError(
        "The parser has NO ROOT LEXICON, and without one its proper-noun rule "
        "misfires on every ordinary word (see #821 — this cost 700,925 corrupted "
        "subjects).\n"
        f"  looked for: {legacy}\n"
        f"              {rebuilt}\n"
        "  build it:   python scripts/index/build_root_lexicon.py\n"
        "Refusing to parse with an empty lexicon rather than degrade silently."
    )

DICTIONARY_ROOTS = _load_root_lexicon()

# Fundamento roots (authoritative, tier-1 vocabulary). Used to disambiguate
# prefix/suffix conflicts. Also a REQUIRED artifact — it too used to fail silently
# (`except Exception: pass`).
_fundamento_path = _VOCAB_DIR / "fundamento_roots.json"
if not _fundamento_path.exists():
    raise FileNotFoundError(
        f"Fundamento roots missing: {_fundamento_path}\n"
        "This is the normative floor of the language. Refusing to degrade silently."
    )
# JSON structure: {"hund": {...}, "libr": {...}, ...}
_FUNDAMENTO_ROOTS = set(json.loads(_fundamento_path.read_text(encoding="utf-8")).keys())

# All function words (grammatical morphemes, not content words)
# Used for negative detection: these should NEVER be marked as proper nouns
# even if capitalized at sentence start
_ALL_FUNCTION_WORDS = set()

def _build_function_word_set():
    """Build comprehensive set of all Esperanto function words."""
    # This will be populated after the constants are defined below
    # We use a function to avoid forward reference issues
    function_words = set()

    # Pronouns
    function_words.update(KNOWN_PRONOUNS)

    # Conjunctions
    function_words.update(KNOWN_CONJUNCTIONS)

    # Prepositions
    function_words.update(KNOWN_PREPOSITIONS)

    # Particles
    function_words.update(KNOWN_PARTICLES)

    # Correlatives
    function_words.update(KNOWN_CORRELATIVES)

    # Article
    function_words.add("la")

    return function_words

# -----------------------------------------------------------------------------
# --- Hardcoded Vocabulary (Lexicon)
# -----------------------------------------------------------------------------
# In a real system, this would be much larger, but for our static parser,
# we define the known morphemes directly here.

KNOWN_PREFIXES = {
    "mal",  # opposite
    "re",   # again
    "ge",   # both genders
    "eks",  # former, ex-
    "ek",   # sudden action, beginning
    "pra",  # primordial, great- (as in great-grandfather)
    "for",  # away, completely
    "dis",  # dispersal, separation
    "mis",  # wrongly, mis-
    "bo",   # in-law (bopatro = father-in-law)
    "fi",   # shameful, morally bad
    "vic",  # vice-, deputy
}

KNOWN_SUFFIXES = {
    "ul",   # person characterized by
    "ej",   # place for
    "in",   # feminine
    "et",   # diminutive
    "ad",   # continuous action
    "ig",   # make/cause to be
    "iĝ",   # become
    "ism",  # doctrine/system
    "ist",  # professional/adherent
    "ar",   # collection/group
    "an",   # member of group/place (urbano, kristano)
    "aĉ",   # pejorative
    "aĵ",   # concrete thing
    "ebl",  # possible to
    "end",  # must be done
    "ec",   # quality/abstract noun
    "eg",   # augmentative
    "em",   # tendency to
    "er",   # smallest unit
    "estr", # leader/chief
    "id",   # offspring
    "il",   # tool/instrument
    "ind",  # worthy of
    "ing",  # holder/socket
    "uj",   # container/country
    "um",   # indefinite meaning
    "ĉj",   # male affectionate diminutive (paĉjo from patro)
    "nj",   # female affectionate diminutive (panjo from patrino)
    # Participial suffixes (active and passive)
    "ant",  # present active participle (seeing)
    "int",  # past active participle (having seen)
    "ont",  # future active participle (about to see)
    "at",   # present passive participle (being seen)
    "it",   # past passive participle (having been seen)
    "ot",   # future passive participle (about to be seen)
}

# Participle metadata for Issue #84
PARTICIPLE_SUFFIXES = {
    "ant": {"voĉo": "aktiva", "tempo": "prezenco"},
    "int": {"voĉo": "aktiva", "tempo": "pasinteco"},
    "ont": {"voĉo": "aktiva", "tempo": "futuro"},
    "at": {"voĉo": "pasiva", "tempo": "prezenco"},
    "it": {"voĉo": "pasiva", "tempo": "pasinteco"},
    "ot": {"voĉo": "pasiva", "tempo": "futuro"},
}

# =============================================================================
# Affectionate suffix root recovery (-ĉj, -nj)
# =============================================================================
# These suffixes truncate the root after the first vowel:
#   patro → pa + ĉj + o → paĉjo (daddy)
#   patrino → pa + nj + o → panjo (mommy)
#   frato → fra + ĉj + o → fraĉjo (bro)
#   Johano → Jo + ĉj + o → Joĉjo (Johnny)
#
# Since the truncated form loses information, we need a lookup table
# to recover the full root for proper semantic embedding.
# =============================================================================
AFFECTIONATE_ROOT_LOOKUP = {
    # -ĉj (male affectionate)
    "pa": "patr",       # paĉjo → patro (daddy)
    "fra": "frat",      # fraĉjo → frato (bro)
    "fi": "fil",        # fiĉjo → filo (sonny)
    "ne": "nev",        # neĉjo → nevo (nephew dear)
    "o": "onkl",        # oĉjo → onklo (uncle dear)
    "a": "av",          # aĉjo → avo (grandpa)
    "ku": "kuz",        # kuĉjo → kuzo (cousin dear)
    # Common names (male)
    "Jo": "Johan",      # Joĉjo → Johano (Johnny)
    "Pe": "Petr",       # Peĉjo → Petro (Pete)
    "Mi": "Miĥael",     # Miĉjo → Miĥaelo (Mike)
    "To": "Tomas",      # Toĉjo → Tomaso (Tommy)
    "Da": "David",      # Daĉjo → Davido (Davey)
    "Ma": "Mark",       # Maĉjo → Marko (Marky)
    "Ja": "Jakob",      # Jaĉjo → Jakobo (Jake)

    # -nj (female affectionate) - same truncated forms often
    # Note: Some overlap with -ĉj forms, context determines meaning
    # "pa" is used for both paĉjo (daddy) and panjo (mommy) but roots differ!
    # We handle this by checking the actual suffix used.
}

# Separate lookup for -nj since truncated "pa" maps to different roots
# NOTE: We recover just the BASE root, not root+in, because -nj already implies feminine
# The -in suffix is implicit in the -nj affectionate form
AFFECTIONATE_ROOT_LOOKUP_NJ = {
    "pa": "patr",       # panjo → patrino (mommy) - base root is patr
    "fra": "frat",      # franjo → fratino (sis) - base root is frat
    "fi": "fil",        # finjo → filino (daughter dear) - base root is fil
    "ne": "nev",        # nenjo → nevino (niece dear) - base root is nev
    "o": "onkl",        # onjo → onklino (auntie) - base root is onkl
    "a": "av",          # anjo → avino (grandma) - base root is av
    "ku": "kuz",        # kunjo → kuzino (cousin dear, female) - base root is kuz
    # Common names (female) - these don't have -in since they're proper nouns
    "Ma": "Mari",       # Manjo → Mario (Mary dear)
    "An": "An",         # Annjo → Anno (Annie)
    "Ka": "Katerin",    # Kanjo → Katerino (Katie)
    "So": "Sofi",       # Sonjo → Sofio (Sophie)
    "El": "Elizabet",   # Elnjo → Elizabeto (Lizzy)
}

# Correlative decomposition for Issue #76
CORRELATIVE_PREFIXES = {
    "ki": "demanda",      # interrogative/relative
    "ti": "montra",       # demonstrative
    "i": "nedefinita",    # indefinite
    "ĉi": "universala",   # universal
    "neni": "nea",        # negative
}

CORRELATIVE_SUFFIXES = {
    "o": "aĵo",     # thing
    "u": "persono", # person
    "a": "eco",     # quality
    "e": "loko",    # place
    "am": "tempo",  # time
    "el": "maniero",# manner
    "om": "kvanto", # quantity
    "al": "kaŭzo",  # reason
    "es": "posedo", # possession
}

# The order of endings matters. Longer ones must be checked first.
KNOWN_ENDINGS = {
    # Tense (indicative mood - 3 tenses)
    "as": {"vortspeco": "verbo", "tempo": "prezenco"},
    "is": {"vortspeco": "verbo", "tempo": "pasinteco"},
    "os": {"vortspeco": "verbo", "tempo": "futuro"},
    # Mood (non-indicative - no inherent tense) - Issue #91 fix
    "us": {"vortspeco": "verbo", "modo": "kondicionalo"},  # Conditional mood (not tense!)
    "u": {"vortspeco": "verbo", "modo": "imperativo"},     # Imperative/volitional
    "i": {"vortspeco": "verbo", "modo": "infinitivo"},     # Infinitive (non-finite)
    # Part of Speech
    "o": {"vortspeco": "substantivo"},
    "a": {"vortspeco": "adjektivo"},
    "e": {"vortspeco": "adverbo"},
    # Case/Number - handled separately
    "j": {},
    "n": {},
}

# Personal pronouns (personaj pronomoj) - grammatically function exactly like nouns
# Source: Wikipedia Esperanto Grammar, Fundamento de Esperanto (1905)
# "Personal pronouns take the accusative suffix -n as nouns do" - can be subjects/objects
# Rule 5 (Fundamento): mi (I), vi (you), li (he), ŝi (she), ĝi (it),
#                       si (self-reflexive), ni (we), ili (they), oni (one/people)
# Accusative forms: min, vin, lin, ŝin, ĝin, sin, nin, ilin, onin
KNOWN_PRONOUNS = {"mi", "vi", "li", "ŝi", "ĝi", "si", "ni", "ili", "oni"}

# Conjunctions (konjunkcioj) - connect clauses and words
# These are uninflected words (no endings)
KNOWN_CONJUNCTIONS = {
    "kaj",    # and
    "aŭ",     # or
    "sed",    # but
    "nek",    # neither/nor
    "se",     # if
    "ĉar",    # because
    "kvankam", # although
    "ke",     # that (subordinating)
    "tamen",  # however/nevertheless
    "do",     # therefore/so
}

# Prepositions (prepozicioj) - show relationships
# These are uninflected words (no endings)
KNOWN_PREPOSITIONS = {
    "al",      # to, toward
    "ĉe",      # at, by
    "de",      # of, from
    "da",      # of (quantity)
    "dum",     # during, while
    "el",      # out of, from
    "en",      # in, into
    "ekster",  # outside
    "ĝis",     # until, up to
    "inter",   # between, among
    "je",      # (undefined meaning - used when no other preposition fits)
    "kontraŭ", # against
    "krom",    # besides, except
    "kun",     # with
    "laŭ",     # according to, along
    "per",     # by means of, with
    "po",      # at (distributive)
    "por",     # for (purpose, benefit) - Issue #89
    "ol",      # than (comparative complement; also opens finite clauses)
    "post",    # after, behind
    "preter",  # past, by
    "pri",     # about, concerning
    "pro",     # because of
    "sen",     # without
    "sub",     # under, below
    "super",   # above, over
    "sur",     # on, upon
    "tra",     # through
    "trans",   # across
    "antaŭ",   # before, in front of
    "apud",    # beside, next to
    "ĉirkaŭ",  # around
    "anstataŭ", # instead of
    "malgraŭ",  # despite
    "ekde",     # since (compound preposition)
    "depost",   # since (compound preposition, formal)
    "spite",    # despite
}

# Correlatives (korelativoj) - the famous Esperanto correlative table
# These are uninflected words formed from 5 beginnings × 9 endings
KNOWN_CORRELATIVES = {
    # Ki- (interrogative/relative)
    "kia",     # what kind of
    "kial",    # why
    "kiam",    # when
    "kie",     # where
    "kiel",    # how, as (manner)
    "kien",    # where to (direction)
    "kies",    # whose
    "kio",     # what
    "kiom",    # how much/many
    "kiu",     # who, which

    # Ti- (demonstrative)
    "tia",     # that kind of
    "tial",    # therefore
    "tiam",    # then (at that time)
    "tie",     # there
    "tiel",    # thus, so (manner)
    "tien",    # there (direction)
    "ties",    # that one's
    "tio",     # that
    "tiom",    # that much/many
    "tiu",     # that (one)

    # Ĉi- (universal)
    "ĉia",     # every kind of
    "ĉial",    # for every reason
    "ĉiam",    # always
    "ĉie",     # everywhere
    "ĉiel",    # in every manner
    "ĉien",    # in every direction
    "ĉies",    # everyone's
    "ĉio",     # everything
    "ĉiom",    # all (the amount)
    "ĉiu",     # everyone, each

    # Neni- (negative)
    "nenia",   # no kind of
    "nenial",  # for no reason
    "neniam",  # never
    "nenie",   # nowhere
    "neniel",  # in no manner
    "nenien",  # in no direction
    "nenies",  # no one's
    "nenio",   # nothing
    "neniom",  # none (amount)
    "neniu",   # no one, nobody

    # I- (indefinite)
    "ia",      # some kind of
    "ial",     # for some reason
    "iam",     # sometime
    "ie",      # somewhere
    "iel",     # somehow (manner)
    "ien",     # somewhere (direction)
    "ies",     # someone's
    "io",      # something
    "iom",     # some (amount)
    "iu",      # someone, somebody
}

# Common particles and adverbs
KNOWN_PARTICLES = {
    "ajn",     # any (modifier: kiu ajn = whoever)
    "ankaŭ",   # also, too
    "ankoraŭ",  # still, yet
    "apenaŭ",  # hardly, scarcely
    "baldaŭ",  # soon
    "ĉi",      # this/here (modifier)
    "ĉu",      # whether, question particle
    "des",     # the (in correlatives: ju...des = the...the)
    "eĉ",      # even
    "ha",      # ha (interjection)
    "hieraŭ",  # yesterday
    "ho",      # oh (interjection)
    "hodiaŭ",  # today
    "ja",      # indeed, you know
    "jam",     # already
    "jen",     # behold, here is/are
    "jes",     # yes
    "ju",      # the (in correlatives: ju...des = the...the)
    "kvazaŭ",  # as if, as though
    "morgaŭ",  # tomorrow
    "ne",      # no, not
    "nek",     # neither, nor
    "nu",      # well (interjection)
    "nun",     # now
    "nur",     # only
    "pli",     # more (comparative)
    "plej",    # most (superlative)
    "plu",     # more, further
    "preskaŭ", # almost
    "ree",     # again (adverb)
    "tamen",   # however, nevertheless (also conjunction)
    "tre",     # very
    "tro",     # too (excessive)
    "tuj",     # immediately
    "tju",     # phew, whew (interjection)
    "ve",      # woe, alas (interjection)
    "ĵus",     # just (recently)
}

# Number words (numeraloj) - can function as adjectives or substantives
KNOWN_NUMBERS = {
    "nul",     # zero
    "unu",     # one
    "du",      # two
    "tri",     # three
    "kvar",    # four
    "kvin",    # five
    "ses",     # six
    "sep",     # seven
    "ok",      # eight
    "naŭ",     # nine
    "dek",     # ten
    "cent",    # hundred
    "mil",     # thousand
    "milion",  # million
    "miliard", # billion
    # Compound numbers
    "dek unu", # eleven
    "dek du",  # twelve
    "dek tri", # thirteen
    "dek kvar", # fourteen
    "dek kvin", # fifteen
    "dek ses", # sixteen
    "dek sep", # seventeen
    "dek ok",  # eighteen
    "dek naŭ", # nineteen
    "dudek",   # twenty
    "tridek",  # thirty
    "kvardek", # forty
    "kvindek", # fifty
    "sesdek",  # sixty
    "sepdek",  # seventy
    "okdek",   # eighty
    "naŭdek",  # ninety
}

# Generate compound numerals algorithmically: ducent (200), tricent (300), ..., dumil (2000), ...
_DIGIT_WORDS_FOR_COMPOUND = ["du", "tri", "kvar", "kvin", "ses", "sep", "ok", "naŭ"]
for _d in _DIGIT_WORDS_FOR_COMPOUND:
    KNOWN_NUMBERS.add(_d + "cent")   # ducent, tricent, kvarcent, kvincent, sescent, sepcent, okcent, naŭcent
    KNOWN_NUMBERS.add(_d + "mil")    # dumil, trimil, kvarmil, ...
del _DIGIT_WORDS_FOR_COMPOUND, _d

# Simple (non-compound) numeral roots — these CAN take grammatical endings (a/e/o/i)
# to form adjectives/adverbs/nouns and must NOT be caught by the inflected-compound check.
_BASIC_NUMERAL_ROOTS = frozenset({
    "unu", "du", "tri", "kvar", "kvin", "ses", "sep", "ok", "naŭ",
    "dek", "cent", "mil", "nul",
})

# Semantic roots (radikoj) - core vocabulary
# Expanded to cover common Esperanto words
KNOWN_ROOTS = {
    # Original roots
    "san", "hund", "kat", "program", "vid", "am", "bon", "grand", "la",

    # From test corpus (essential for tests to pass)
    "est",     # be/is (most important verb!)
    "manĝ",    # eat
    "dorm",    # sleep
    "kur",     # run
    "tag",     # day
    "amik",    # friend
    "aspekt",  # look/appear
    "labor",   # work
    "vol",     # want
    "help",    # help
    "bel",     # beautiful
    "rapid",   # quick/fast

    # Common verbs
    "far",     # do/make
    "dir",     # say
    "ven",     # come
    "ir",      # go
    "don",     # give
    "pren",    # take
    "hav",     # have
    "pov",     # can/be able
    "dev",     # must
    "sci",     # know
    "komprен",  # understand
    "parol",   # speak
    "skrib",   # write
    "leg",     # read
    "pens",    # think
    "sent",    # feel
    "stud",    # study
    "lern",    # learn
    "instru",  # teach
    "paf",     # shoot

    # Common nouns
    "hom",     # human/person
    "vir",     # man
    "infan",   # child
    "patr",    # father
    "patrın",  # mother
    "frat",    # brother
    "fil",     # son
    "dom",     # house
    "urb",     # city
    "land",    # land/country
    "mond",    # world
    "temp",    # time
    "jar",     # year
    "monat",   # month
    "semajn",  # week
    "hor",     # hour
    "minut",   # minute
    "lok",     # place
    "voj",     # way/road
    "aŭt",     # car
    "libr",    # book
    "tabl",    # table
    "seĝ",     # chair
    "pord",    # door
    "fenеstr", # window
    "akvо",    # water
    "pаn",     # bread
    "viаnd",   # meat
    "frukt",   # fruit
    "arb",     # tree
    "flor",    # flower
    "sun",     # sun
    "lun",     # moon
    "stel",    # star

    # Common adjectives
    "nov",     # new
    "malnov",  # old
    "jung",    # young
    "alt",     # high/tall
    "bas",     # low
    "long",    # long
    "kurt",    # short
    "larg",    # wide
    "gras",    # fat/thick
    "dik",     # thick
    "varm",    # warm
    "malvarm", # cold
    "vеr",     # true
    "fals",    # false
    "bon",     # good (duplicate but keep for clarity)
    "malbon",  # bad
    "bel",     # beautiful (duplicate but keep)
    "malbel",  # ugly
    "feliĉ",   # happy
    "trist",   # sad
    "fru",     # early
    "malfru",  # late
    "facil",   # easy
    "malfacil", # difficult
    "fort",    # strong
    "malfort", # weak
    "riĉ",     # rich
    "malriĉ",  # poor
    "plen",    # full
    "malplen", # empty
    "pеz",     # heavy
    "malpеz",  # light

    # Colors
    "ruĝ",     # red
    "blu",     # blue
    "verd",    # green
    "flav",    # yellow
    "nigr",    # black
    "blank",   # white
    "griz",    # gray

    # Numbers (as roots, can take endings)
    "unu",     # one
    "du",      # two
    "tri",     # three
    "kvar",    # four
    "kvin",    # five
    "ses",     # six
    "sep",     # seven
    "ok",      # eight
    "naŭ",     # nine
    "dek",     # ten
    "cent",    # hundred
    "mil",     # thousand

    # Additional common roots from Gutenberg corpus
    "reĝ",     # king
    "best",    # beast/animal
    "leon",    # lion
    "kolomb",  # dove/pigeon
    "bird",    # bird
    "roz",     # rose
    "pom",     # apple
    "ter",     # earth/ground
    "ŝton",    # stone
    "ĉiel",    # sky/heaven
    "krajon",  # pencil
    "plum",    # pen/feather
    "dent",    # tooth
    "man",     # hand
    "respond", # respond/answer
    "reg",     # rule/reign
    "obed",    # obey
    "rajt",    # right/entitle
    "apart",   # belong to
    "kuŝ",     # lie down
    "bril",    # shine
    "peto",    # request/petition
    "dang",    # danger
    "kuraĝ",   # courage
    "rajd",    # ride
    "mor",     # die
    "pet", # request (alternative)
    "fenestr", # window (fixed spelling)
    "akv",     # water (fixed spelling)
    "pan",     # bread (fixed spelling)
    "viand",   # meat (fixed spelling)
    "aŭt",     # car (fixed spelling)
    "just",    # just/fair
    "ĝust",    # correct/exact
    "hon",     # shame/be ashamed
    "lev",     # lift/raise
    "ŝancel",  # stagger/totter
    "cel",     # aim/goal
    "ekst",    # ecstasy (noun root, not prefix)
    "enu",     # bore/annoy
    "aŭd",     # hear
    "ramp",    # crawl/creep
    "viv",     # live
    "ricev",   # receive
    "konsil",  # advise/counsel
    "turn",    # turn
    "duon",    # half

    # From literary corpus analysis (analyze_failures.py - verified standard Esperanto)
    "region",  # region (regiono)
    "trankv",  # calm, tranquil (trankvila)
    "alfabet", # alphabet (alfabeto)
    "liĝ",     # law (leĝo)
    "punkt",   # point (punkto)
    "manier",  # manner (maniero)
    "preciz",  # precise (preciza)
    "sven",    # faint, swoon (sveni)
    "disting", # distinguish (distingi)
    "renkont", # encounter, meet (renkonti)
    "distanc", # distance (distanco)
    "demand",  # ask, demand (demandi)
    "bord",    # edge, border (bordo)
    "miz",     # misery (mizero)
    "memor",   # memory (memoro)
    "fakt",    # fact (fakto)
    "mir",     # wonder, marvel (miri)
    "ofer",    # offer, sacrifice (oferi)
    "kord",    # cord, heart (koro)
    "nask",    # birth, be born (naski)
    "redakt",  # edit, redact (redakti)
    "prezid",  # preside (prezidi)
    "akademi", # academy (akademio)
    "vok",     # call (voki)
    "konfirm", # confirm (konfirmi)
    "absolut", # absolute (absoluta)
    "dialog",  # dialogue (dialogo)
    "sistematik", # systematic (sistematika)
}

# Merge with 8,232 roots extracted from Gutenberg English-Esperanto Dictionary
# This massively expands our vocabulary coverage
# Also merge number words so they can be used as roots
KNOWN_ROOTS = KNOWN_ROOTS | DICTIONARY_ROOTS | KNOWN_NUMBERS

# -----------------------------------------------------------------------------
# --- Protected Roots: Fundamento roots that look like they contain affixes
# --- These must NEVER be decomposed - they are atomic roots.
# --- Loaded from data/vocabularies/protected_roots.json for maintainability
# -----------------------------------------------------------------------------

# Load protected roots from JSON file (single source of truth)
# Word classes that mean "we did NOT successfully analyse this as an Esperanto
# word". `nekonata` = we could not identify it; `fremda_vorto` = we identified it
# as foreign. Counting either as a parse success is how sukcesoprocento came to
# report 1.0 on "Xyzzy plugh frobnicate." and on English. See #818.
NON_ESPERANTO_VORTSPECOJ = frozenset({'nekonata', 'fremda_vorto'})


PROTECTED_PREFIX_ROOTS = set()
PROTECTED_SUFFIX_ROOTS = set()

_protected_roots_path = Path(__file__).parent.parent / "data" / "vocabularies" / "protected_roots.json"
if _protected_roots_path.exists():
    with open(_protected_roots_path, 'r', encoding='utf-8') as f:
        _protected_data = json.load(f)
    # v2 schema (scripts/index/build_surface_lexical_facts.py): a flat `roots`
    # list derived from DERIVATIONAL PRODUCTIVITY over RAW SURFACE TEXT. A stem
    # that takes many distinct derivational tails has LEXICALIZED and must not be
    # split — `esperant` (esperant-ist-o, esperant-uj-o, …), `milit` (NOT mil+it),
    # `regul` (NOT reg+ul). This is a USAGE fact, so no grammar rule recovers it.
    PROTECTED_SUFFIX_ROOTS.update(_protected_data.get('roots', []))
    # v1 schema (hand-grouped by the affix they must not be split on).
    for _prefix, _roots in _protected_data.get('prefix_protected', {}).items():
        PROTECTED_PREFIX_ROOTS.update(_roots)
    for _suffix, _roots in _protected_data.get('suffix_protected', {}).items():
        PROTECTED_SUFFIX_ROOTS.update(_roots)

# ReVo-derived protections (scripts/index/build_root_lexicon.py v2).
#
# **ReVo says X is a root => X is ATOMIC => never split X.**
#
# This is what neutralises the laundering loop (#806) WITHOUT throwing away the
# corpus tier. A laundered root like `org` is harmless sitting in the lexicon —
# it is harmful only when it lets `organo` become org+an. So we do not remove it;
# we make the dictionary's reading WIN. `organ`, `banan`, `milit`, `regul` are
# ReVo headwords and therefore protected. `amerikan` and `kristan` are NOT in
# ReVo, so `amerikano` correctly stays amerik+an.
_rv = _VOCAB_DIR / 'root_vocab.json'
NAME_ROOTS: frozenset[str] = frozenset()
if _rv.exists():
    _rv_data = json.loads(_rv.read_text(encoding='utf-8'))
    PROTECTED_SUFFIX_ROOTS.update(_rv_data.get('protected', []))

    # NAME ROOTS — 1,835 ReVo roots whose bare form IS a proper noun
    # (`Zamenhof`, `Varsovi`, `Amerik`), typed person vs place by voko-akrido.
    #
    # A name root is still a ROOT: `amerik` must be in the lexicon or `amerikano`
    # cannot decompose. What it is not is a COMMON WORD. So the two facts are
    # INDEPENDENT, and the rule falls out of the lexicon rather than out of
    # capitalisation guesswork:
    #
    #     Zamenhof  = zamenhof + ø       name root, NO derivation  -> PROPER NOUN
    #     Varsovio  = varsovi  + o       name root, NO derivation  -> PROPER NOUN
    #     amerikano = amerik + AN + o    name root + DERIVATION    -> common noun
    #
    # This is a LEXICAL FACT, and it outranks every capitalisation heuristic — it
    # holds sentence-initially, in ALL-CAPS, and in a language we have never seen
    # the word capitalised in.
    NAME_ROOTS = frozenset(_rv_data.get('name_roots', []))

# Combined set for fast lookup
PROTECTED_ROOTS = PROTECTED_PREFIX_ROOTS | PROTECTED_SUFFIX_ROOTS

# ---------------------------------------------------------------------------
# CAPITALIZATION RATIO — namehood as a USAGE statistic.
#
# P(capitalised MID-SENTENCE | word type), counted over raw surface text with
# sentence-initial tokens excluded (every sentence starts with a capital, so that
# position carries no information). Names are capitalised mid-sentence almost
# always; common nouns almost never:
#
#     ruslando 1.000   zamenhof 0.996   petro 0.986   esperanto 0.956
#     libro    0.150   hundo    0.116   urbo  0.025
#
# This is the ONLY signal that reaches the residue. `Petro` decomposes to petr+o
# ("rock"): morphology says ordinary word, syntax says ordinary word. Only USAGE
# says name — and usage is countable.
#
# ⚠️ It is a MEMOIZATION OF USAGE, not world knowledge, and it generalises to ZERO
# unseen tokens. The morphological rules still carry those. So it shrinks the
# residue, it does not abolish it. See docs/PROPER_NOUNS.md and #819.
#
# DEGRADING (not REQUIRED): absent -> empty -> the rule simply never fires, and
# the parser falls back to morphology. Build it with:
#     ./scripts/index/build_surface_lexical_facts.sh
CAPITALIZATION_RATIO: dict[str, float] = {}
_cap_ratio_path = Path(__file__).parent.parent / "data" / "vocabularies" / "capitalization_ratio.json"
if _cap_ratio_path.exists():
    CAPITALIZATION_RATIO = json.loads(
        _cap_ratio_path.read_text(encoding='utf-8')).get('types', {})

# The corpus separates names from common nouns with a wide, empty gap (see the
# anchors above), so these thresholds are not finely tuned — anything in
# [0.5, 0.9] and [0.2, 0.4] gives the same partition on the anchors.
_CAP_RATIO_NAME = 0.85      # at or above: behaves like a NAME
_CAP_RATIO_COMMON = 0.30    # at or below: behaves like a COMMON word


def _usage_says_name(surface: str) -> bool | None:
    """Does the corpus's own usage call this type a name? None = it has no opinion."""
    r = CAPITALIZATION_RATIO.get((surface or '').lower())
    if r is None:
        return None
    if r >= _CAP_RATIO_NAME:
        return True
    if r <= _CAP_RATIO_COMMON:
        return False
    return None

# Common Esperanto abbreviations — matched before any morphological analysis
_KNOWN_ABBREVIATIONS: dict[str, str] = {
    "s-ro":   "Sinjoro",        # Mr.
    "s-ino":  "Sinjorino",      # Mrs./Ms.
    "d-ro":   "doktoro",        # Dr. (male)
    "d-ra":   "doktorino",      # Dr. (female)
    "n-ro":   "numero",         # No. (number)
    "k.t.p.": "kaj tiel plu",   # etc.
    "ktp":    "kaj tiel plu",   # etc. (no-dot form)
    "k.a.":   "kaj aliaj",      # et al.
    "prof.":  "profesoro",      # Prof.
    "kp.":    "komparu",        # cf. / compare
}

# Phonological validity check for Esperanto roots (for neologism acceptance)
_EO_VOWELS = frozenset("aeiou")
_EO_VALID_CHARS = frozenset("abcĉdefgĝhĥijĵklmnoprstŭvzŝ") | _EO_VOWELS


# Rules 2-7: every CONTENT word carries a grammatical ending. This is the test
# that separates a ROOT from a WORD — and the parser did not have it.
#
# `sam` is a root (Fundamento: `sama` = "same"). `Sam` is not a word: it carries
# no ending. Negative detection asked only "is the ROOT known?", answered yes,
# and so refused to call `Sam` a name — leaving it `nekonata` forever. Same for
# `Peter` (`pet` + `er`: a suffix is not an ending).
#
# The closed ending-less class (la, kaj, mi, tiu, ĉar, ankaŭ, …) is the grammar's
# own named exception and is handled separately via _ALL_FUNCTION_WORDS.
_GRAMMATICAL_ENDINGS = (
    'ojn', 'oj', 'on', 'o',        # substantivo
    'ajn', 'aj', 'an', 'a',        # adjektivo
    'en', 'e',                     # adverbo
    'as', 'is', 'os', 'us', 'i', 'u',   # verbo
)


def _has_grammatical_ending(surface: str) -> bool:
    """Does the surface form carry one of the grammatical endings (Rules 2-7)?

    A root without an ending is not a word. This is what makes "capitalised AND
    not a well-formed Esperanto word -> proper noun" decidable WITHOUT any list
    of names.
    """
    s = (surface or '').lower()
    return any(s.endswith(e) for e in _GRAMMATICAL_ENDINGS)


_CONTENT_VORTSPECOJ = ('substantivo', 'adjektivo', 'adverbo', 'verbo', 'nekonata')

# Only the EVIDENTIAL rules may be vetoed by a usage count. The DEDUCTIVE ones
# (no_valid_ending, foreign_e_ending, adjective_unlicensed) are grammar, and a
# frequency statistic does not get to overrule grammar.
_USAGE_VETOABLE = ('mid_sentence_capitalization', 'preceded_by_la',
                   'morphology_no_decomposition')


def _apply_capitalization_ratio(word_asts: list) -> None:
    """Promote a capitalised token to `propra_nomo` when the corpus's OWN USAGE
    says so, even though it decomposed to a perfectly good Esperanto word.

    This is the residue rule (#819). `Petro` = petr-o = "rock"; `Esperanto` =
    esper-ant-o; `Ruslando` = rus-land-o. Morphology and syntax both correctly
    analyse them as ordinary words, because *as words* that is what they are.
    Lexicalization is a fact about USAGE, and usage is the one thing the corpus
    can count.

    Deliberately conservative:
      * only CAPITALISED tokens are considered
      * only tokens the corpus has a STRONG opinion about (>= 0.85) are promoted
      * function words and correlatives are never touched
      * silent on unseen types — morphology still carries those, which is why
        this MEMOIZES usage rather than replacing the rules
    """
    if not CAPITALIZATION_RATIO:
        return
    for ast in word_asts:
        if not isinstance(ast, dict):
            continue
        pv = ast.get('plena_vorto') or ''
        if not pv[:1].isupper() or pv.isupper():
            continue                                  # ALL-CAPS carries no signal
        if ast.get('vortspeco') not in _CONTENT_VORTSPECOJ:
            continue                                  # never touch function words
        if pv.lower() in _ALL_FUNCTION_WORDS:
            continue
        if _usage_says_name(pv) is True:
            ast['vortspeco'] = 'propra_nomo'
            ast['kategorio'] = 'propranomo'
            # DO NOT clobber `radiko`. An assimilated name INFLECTS, and keeping the
            # stem is what makes Esperanto/Esperanton both resolve to `esperant`, and
            # Petro/Petron to `petr`. Overwriting radiko with the surface form throws
            # that away — and roots are the whole point.
            ast['propra_nomo_evidence'] = 'capitalization_ratio'


_MORPHOLOGY_KEYS = frozenset({'tigo', 'kunmetitaj_radikoj', 'morfemoj',
                              'morfologia_formo', 'alternativoj', 'sencoj'})


def _veto_by_usage(word_asts: list) -> None:
    """Usage also says NO — and that is where the precision was hiding.

    The weak rules (`mid_sentence_capitalization`, `preceded_by_la`,
    `morphology_no_decomposition`) fire on capitalisation and absence-of-evidence.
    When the corpus has a STRONG opinion that a type behaves like a COMMON word
    (`urbo` 0.025, `hundo` 0.116), that opinion beats them.

    Measured: Prago precision 44.3% -> 49.1%, F1 61.4% -> 65.9%, RECALL UNCHANGED
    at 100%. Cairo unchanged (already clean). Pure false-positive removal.

    It does NOT veto the deductive rules — `no_valid_ending`, `foreign_e_ending`
    and `adjective_unlicensed` are grammar, and a frequency count does not
    overrule grammar.
    """
    if not CAPITALIZATION_RATIO:
        return
    for ast in word_asts:
        if not isinstance(ast, dict):
            continue
        if ast.get('vortspeco') != 'propra_nomo':
            continue
        if ast.get('propra_nomo_evidence') not in _USAGE_VETOABLE:
            continue
        if _usage_says_name(ast.get('plena_vorto')) is False:
            # RESTORE the morphological reading — do not GUESS one. Hardcoding
            # 'substantivo' here turned `Intertempe` (an ADVERB) into a noun, and
            # a noun can take the subject slot. Re-analysing the LOWERCASED form
            # gives the reading the morphology would have produced if the word had
            # never been capitalised, which is exactly what the corpus says it is.
            lower = (ast.get('plena_vorto') or '').lower()
            real = _parse_word_impl(lower)
            if real.get('vortspeco') not in ('propra_nomo', 'nekonata', None):
                # Run the SAME morphology pass parse_word() runs, and carry its
                # whole output over. Copying only radiko/prefiksoj/sufiksoj left
                # `tigo` unset, so the deparser rebuilt `Sudtirola` from the
                # lossy impl radiko 'tirol' and emitted `tirola`.
                real = _apply_senses(_apply_morphology(real, lower))
                for k in ('vortspeco', 'radiko', 'prefiksoj', 'sufiksoj',
                          'kazo', 'nombro', 'tempo', 'tigo',
                          'kunmetitaj_radikoj', 'morfemoj', 'morfologia_formo',
                          'alternativoj', 'sencoj'):
                    if k in real:
                        ast[k] = real[k]
                    elif k in _MORPHOLOGY_KEYS:
                        ast.pop(k, None)    # no stale reading of the old stem
                ast['kategorio'] = real.get('kategorio')
                ast['propra_nomo_evidence'] = None



# Determiner-like correlatives: ĉiu, tiu, iu, kiu, neniu, and tia/ĉia/… They
# MODIFY a noun; they do not HEAD the phrase. Role assignment was first-come-
# first-served over nominative tokens, so in "Ĉiu etna lingvo estas…" the
# correlative arrived first, took `subjekto`, and the real head noun `lingvo`
# found the slot occupied. 10% of our subject-precision errors.
# Suffix `u` = "which individual" (ĉiu/tiu/iu/kiu), `a` = "of which kind"
# (ĉia/tia/ia). Both MODIFY a noun. Suffix `o` (ĉio/tio = "everything/that
# thing") is a genuine HEAD and must keep the slot.
_DETERMINER_KORELATIVOJ = frozenset({'u', 'a'})


def _is_determiner_like(ast: dict) -> bool:
    if not isinstance(ast, dict) or ast.get('vortspeco') != 'korelativo':
        return False
    return ast.get('korelativo_sufikso') in _DETERMINER_KORELATIVOJ


def _heads_a_following_noun(word_asts: list, i: int) -> bool:
    """Does an AGREEING noun follow within the same phrase?

    Rule 3 again: `Ĉiu` (sg, nom) agrees with `lingvo` (sg, nom), so `lingvo` is
    the head and `Ĉiu` is a `priskribo`. If nothing agrees, the correlative IS
    the head (`Ĉiu estas egala` — "everyone is equal"), and it correctly keeps
    the slot.
    """
    d = word_asts[i]
    for j in range(i + 1, min(i + 5, len(word_asts))):
        w = word_asts[j]
        if not isinstance(w, dict):
            continue
        vs = w.get('vortspeco')
        if vs in ('substantivo', 'propra_nomo'):
            return (w.get('kazo') == d.get('kazo')
                    and w.get('nombro') == d.get('nombro'))
        if vs in ('adjektivo',):
            continue                 # "Ĉiu ETNA lingvo" — adjectives intervene
        return False                 # a verb or anything else: no head follows
    return False


def _has_finite_verb(word_asts: list) -> bool:
    """A sentence with no finite verb has NO SUBJECT to find.

    `Manifesto de Prago`, `DEMOKRATIO`, `IV.` are HEADINGS. We were inventing a
    subject for them, which was 63% of our subject-precision errors — the single
    largest class.
    """
    return any(isinstance(w, dict) and w.get('vortspeco') == 'verbo'
               and w.get('tempo') for w in word_asts)


def _is_valid_eo_stem(s: str) -> bool:
    """Return True if s is phonologically valid as an Esperanto root.

    Criteria: at least one vowel, only Esperanto characters, minimum length 2.
    Used to accept neologisms whose roots are not yet in any vocabulary.
    """
    if len(s) < 2:
        return False
    s_lower = s.lower()
    return any(c in _EO_VOWELS for c in s_lower) and all(c in _EO_VALID_CHARS for c in s_lower)


# -----------------------------------------------------------------------------
# --- Layer 1: Morphological Analyzer (Fundamento-first design)
# --- See wiki: Esperanto-Parser-Design.md for architecture
# -----------------------------------------------------------------------------

# Build comprehensive function word set (now that all constants are defined)
_ALL_FUNCTION_WORDS = _build_function_word_set()


# Foreign orthography signals: characters and digraphs that aren't Esperanto.
# Esperanto uses ŝ/ĉ/ĝ/ĵ/ŭ for sounds spelled "sh"/"ch"/"j"/etc. in foreign
# alphabets. Words containing these patterns are very likely foreign / propra_nomo.
_FOREIGN_LETTERS = frozenset('qwxy')
_FOREIGN_DIGRAPHS = ('sh', 'ch', 'th', 'ph')


# Compounding-prefix whitelist for science / international vocabulary not in
# Fundamento as bare roots. These are unambiguous: when a compound starts with
# one, it's an Esperanto/Greek-Latin coinage, not a foreign name. Used by
# _is_genuine_esperanto_compound to accept e.g. "mikronaci" = mikro + naci.
EXTENDED_PREFIXES = frozenset({
    'mikro', 'makro', 'meta', 'pseŭdo', 'arki', 'tele', 'multi',
    'omni', 'nano', 'mez', 'kvazaŭ', 'ekster',
})


def _has_foreign_orthography(word: str) -> bool:
    """True if `word` contains characters or digraphs not in Esperanto orthography."""
    if not word:
        return False
    lower = word.lower()
    if any(c in _FOREIGN_LETTERS for c in lower):
        return True
    if any(d in lower for d in _FOREIGN_DIGRAPHS):
        return True
    return False


# Surface-form ending constants (used by validation and post-processing).
# These are inflectional endings, not radikos. Adjective endings are
# unambiguously plural / accusative for the marked forms (-aj/-an/-ajn);
# bare -a is more ambiguous (real adjectives + names like Maria/Mona/Lisa).
_ADJ_SURFACE_ENDINGS = ('ajn', 'aj', 'an', 'a')
_NOUN_SURFACE_ENDINGS = ('ojn', 'oj', 'on', 'o')


def _surface_looks_adj(pv: str) -> bool:
    return bool(pv) and any(pv.endswith(e) for e in _ADJ_SURFACE_ENDINGS)


def _surface_looks_noun(pv: str) -> bool:
    return bool(pv) and any(pv.endswith(e) for e in _NOUN_SURFACE_ENDINGS)


def _is_genuine_esperanto_compound(stem: str) -> bool:
    """Decompose `stem` (lowercase, no inflectional ending) and verify both
    halves are recognized Esperanto morphemes. Used to discriminate genuine
    compounds (sonfilm = son + film) from foreign names whose tail syllables
    coincidentally match Fundamento roots (Madrid → mad + rid is rejected
    because 'mad' / 'rid' aren't recognized; sonfilm passes because 'son' and
    'film' are both in Fundamento).

    Three acceptance paths:

      Path A (binary-split, conservative):
        - second-half in _FUNDAMENTO_ROOTS, AND
        - first-half is in KNOWN_PREFIXES, EXTENDED_PREFIXES, or _FUNDAMENTO_ROOTS
          (with optional trailing linking-o stripped from first-half).

      Path B (suffix-base, productive):
        - stem ends with a known Esperanto suffix (-ist, -ej, -ec, -ad, ...), AND
        - the base before that suffix is in DICTIONARY_ROOTS.
        Catches productive derivations like "atomist" (atom + ist) where atom
        isn't in the small Fundamento but IS in the broad dictionary.

      Path C (extended-prefix, productive):
        - first-half is in EXTENDED_PREFIXES, AND
        - second-half is in DICTIONARY_ROOTS (and ≥3 chars, no foreign orthography).
        Catches scientific compounds like "mikronaci" / "tele(skop)" where the
        first-half is unambiguously an Esperanto/Greek-Latin combining form.

    DICTIONARY_ROOTS is used in Paths B and C only when there's a strong
    Esperanto-morphology signal (known suffix or extended prefix) — that
    signal compensates for the dictionary's foreign-name pollution. Path A
    stays Fundamento-only for the cases without that signal.
    """
    if not stem or len(stem) < 4:
        return False
    s = stem.lower()

    # Path B: suffix-base. Try longest suffixes first so we don't mistakenly
    # match a shorter suffix when a longer one applies (e.g. 'estr' before 'er').
    for suffix in sorted(KNOWN_SUFFIXES, key=len, reverse=True):
        if not s.endswith(suffix):
            continue
        base = s[: -len(suffix)]
        if len(base) < 3:
            continue
        if base in DICTIONARY_ROOTS and not _has_foreign_orthography(base):
            return True

    # Paths A and C: binary split.
    for i in range(2, len(s) - 1):
        first = s[:i]
        second = s[i:]
        # Path A: second-half is Fundamento.
        if second in _FUNDAMENTO_ROOTS:
            if (first in KNOWN_PREFIXES
                    or first in EXTENDED_PREFIXES
                    or first in _FUNDAMENTO_ROOTS):
                return True
            # Linking-o between two roots: first ends in 'o', stripping it
            # yields a Fundamento root. (membr+o+ŝtat → membroŝtato)
            if (first.endswith('o') and len(first) > 2
                    and first[:-1] in _FUNDAMENTO_ROOTS):
                return True
        # Path C: extended-prefix + DICTIONARY_ROOTS second-half.
        if first in EXTENDED_PREFIXES and len(second) >= 3:
            if second in DICTIONARY_ROOTS and not _has_foreign_orthography(second):
                return True
    return False

def _parse_word_impl(word: str) -> dict:
    """
    Parse a single Esperanto word using Fundamento-first design.

    Architecture (from Esperanto-Parser-Design.md):
    1. Function word check (closed list)
    2. Correlative check (45 entries)
    3. Strip grammatical ending (-o, -a, -e, -i, -as, -is, -os, -us, -u, -j, -n)
    4. FUNDAMENTO ROOT CHECK (critical) - if match, STOP
    5. Prefix extraction (with Fundamento guard)
    6. Suffix extraction (with Fundamento guard)
    7. Compound word check (last resort)

    Key insight: Esperanto grammar is 100% deterministic. The ONLY complexity
    is vocabulary-level ambiguity (roots that look like they contain affixes).
    This is solved by checking Fundamento roots FIRST.
    """
    original_word = word
    lower_word = word.lower()

    # ALL-CAPS normalization. In running Esperanto text an all-uppercase
    # token is typographic emphasis / a header (DEMOKRATIO, EDUKADO,
    # RAJTOJ, DE) — NOT a proper-noun signal; real proper nouns are
    # Title-Case (Zamenhof, Parizo). The capitalization-based
    # proper-noun routing keys on word[0].isupper(), which fires on
    # ALL-CAPS and (via mid-sentence reanalysis) flips these common
    # words to propra_nomo — the dominant proper-noun false-positive
    # class on UD-Prago (16/49). If an all-caps token's stem is a known
    # Esperanto root, classify it as the common word it is. Genuine
    # all-caps acronyms / foreign names have no Esperanto root and fall
    # through unchanged, so existing proper-noun logic still applies.
    if len(word) > 1 and word.isupper() and word.isalpha():
        _lw = word.lower()
        # Use the real morphology engine, not a stem guess: recursively
        # parse the lowercased form (terminates — _lw is lowercase so
        # this branch can't re-trigger). If it analyses as a genuine
        # Esperanto content word, that IS the correct reading; emphasis
        # capitalization is irrelevant. Only genuine acronyms / foreign
        # names fail to analyse and keep proper-noun treatment.
        _lc = parse_word(_lw)
        if _lc.get('vortspeco') not in (
                'propra_nomo', 'nekonata', 'fremda_vorto', None):
            return _lc

    # --- Initialize AST ---
    ast = {
        "tipo": "vorto",
        "plena_vorto": original_word,
        "radiko": None,
        "vortspeco": "nekonata",
        "nombro": "singularo",
        "kazo": "nominativo",
        "prefiksoj": [],
        "sufiksoj": [],
    }

    # ==========================================================================
    # STEP -1: Abbreviation check (before hyphen split so S-ro is not torn apart)
    # ==========================================================================
    if lower_word in _KNOWN_ABBREVIATIONS:
        ast["radiko"] = lower_word
        ast["vortspeco"] = "mallongigo"
        ast["ekspansiita"] = _KNOWN_ABBREVIATIONS[lower_word]
        ast["estas_mallongigo"] = True
        return ast

    # ==========================================================================
    # STEP 0: Hyphenated Compound Word Check
    # ==========================================================================
    # Esperanto compound words with hyphens: Esperanto-klubo, hundo-domo
    # The RIGHTMOST component is the HEAD, left components are MODIFIERS
    # Example: "Esperanto-klubon" → HEAD=klub, MODIFIER=esperant
    if '-' in word:
        parts = word.split('-')
        # klareco#936-adjacent: a word like "-ujo" (Esperantists citing a
        # SUFFIX in isolation -- "la formoj -ujo kaj -io", a common pattern
        # in grammar/linguistics discussion) or "ujo-" splits to an EMPTY
        # leading/trailing part, not a genuine modifier+head compound
        # ("Esperanto-klubo" -> ["Esperanto", "klubo"], both non-empty).
        # Recursing into parse_word('') hits `original_word[0]` further down
        # this function with an empty string and raises IndexError (2/80,000
        # sampled store sentences, from a Wikipedia talk-page discussion
        # thread literally about the -ujo/-io suffixes). Not a genuine
        # compound: fall through to the rest of this function instead.
        if len(parts) >= 2 and all(parts):
            # Parse each component
            modifier_parts = parts[:-1]  # All except last
            head_part = parts[-1]  # Last part is HEAD

            # Parse the HEAD (determines grammatical properties)
            head_ast = parse_word(head_part)

            # Parse modifiers
            modifier_asts = []
            for mod_part in modifier_parts:
                # Modifiers are typically bare roots (no endings) or with -o
                mod_ast = parse_word(mod_part)
                modifier_asts.append(mod_ast)

            # Build compound word AST
            # The HEAD's grammatical properties apply to the whole compound
            ast = head_ast.copy()
            ast["plena_vorto"] = original_word
            ast["kunmetajhoj"] = modifier_asts  # Store modifier ASTs
            ast["estas_kunmetita"] = True  # Flag as compound word

            # The radiko remains the HEAD's root
            # Modifiers are stored separately for retrieval
            return ast

    # ==========================================================================
    # STEP 1: Function Word Check (closed lists - no morphology)
    # ==========================================================================

    # Handle numeric literals
    if word.isdigit():
        ast["vortspeco"] = "numero"
        ast["radiko"] = word
        return ast

    # Article "la" - the only article
    if lower_word == "la":
        ast["vortspeco"] = "artikolo"
        ast["radiko"] = "la"
        return ast

    # Check pronouns (can take -n accusative)
    pronoun_check = lower_word
    if pronoun_check.endswith("n"):
        pronoun_check = pronoun_check[:-1]
    if pronoun_check in KNOWN_PRONOUNS:
        ast["radiko"] = pronoun_check
        ast["vortspeco"] = "pronomo"
        if lower_word.endswith("n"):
            ast["kazo"] = "akuzativo"
        return ast

    # Conjunctions - uninflected
    if lower_word in KNOWN_CONJUNCTIONS:
        ast["vortspeco"] = "konjunkcio"
        ast["radiko"] = lower_word
        return ast

    # Prepositions - uninflected
    if lower_word in KNOWN_PREPOSITIONS:
        ast["vortspeco"] = "prepozicio"
        ast["radiko"] = lower_word
        return ast

    # Particles - uninflected adverbs and modifiers
    if lower_word in KNOWN_PARTICLES:
        ast["vortspeco"] = "partiklo"
        ast["radiko"] = lower_word
        return ast

    # Productive MAL preserves a particle's class (pli -> malpli), even when
    # its last letter looks like an infinitive or noun ending.
    if lower_word.startswith("mal") and lower_word[3:] in KNOWN_PARTICLES:
        ast["vortspeco"] = "partiklo"
        ast["radiko"] = lower_word[3:]
        ast["prefiksoj"] = ["mal"]
        return ast

    # Number words - check before stripping endings
    # Numbers can be inflected: dua (second), duaj, duan, etc.
    temp_num = lower_word
    if temp_num.endswith("n"):
        temp_num = temp_num[:-1]
    if temp_num.endswith("j"):
        temp_num = temp_num[:-1]
    if temp_num.endswith(("a", "e", "o")):
        temp_num = temp_num[:-1]
    if temp_num in KNOWN_NUMBERS or lower_word in KNOWN_NUMBERS:
        # If bare number word, return immediately
        if lower_word in KNOWN_NUMBERS:
            ast["radiko"] = lower_word
            ast["vortspeco"] = "numero"
            return ast
        # Inflected compound numeral: ducentoj → ducent + oj
        # Exclude basic digit roots (du, tri, ...) — they take grammatical endings
        # to form adjectives/adverbs/nouns (dua, trio, duoj) and must fall through.
        if temp_num in KNOWN_NUMBERS and temp_num not in _BASIC_NUMERAL_ROOTS:
            ast["radiko"] = temp_num
            ast["vortspeco"] = "numero"
            suffix_part = lower_word[len(temp_num):]
            if "n" in suffix_part:
                ast["kazo"] = "akuzativo"
            if "j" in suffix_part:
                ast["nombro"] = "pluralo"
            return ast
        # Otherwise continue with regular parsing for inflected numbers

    # ==========================================================================
    # STEP 2: Correlative Check (45 entries × inflectional forms)
    # ==========================================================================
    # Strip plural -j and accusative -n in either order (-jn is plural+acc)
    # before checking against the closed list of 45 correlative bases.
    # Without this, "tiuj"/"ĉiuj"/"iujn" etc. fall through to morphology
    # and end up misclassified (often as verbs, since the parser treats
    # the leftover stem as a verb root candidate).

    correl_check = lower_word
    correl_accusative = False
    correl_plural = False
    if correl_check.endswith("jn"):
        correl_check = correl_check[:-2]
        correl_accusative = True
        correl_plural = True
    elif correl_check.endswith("n") and len(correl_check) > 1:
        correl_check = correl_check[:-1]
        correl_accusative = True
    elif correl_check.endswith("j") and len(correl_check) > 1:
        correl_check = correl_check[:-1]
        correl_plural = True

    if correl_check in KNOWN_CORRELATIVES:
        ast["vortspeco"] = "korelativo"
        ast["radiko"] = correl_check
        if correl_accusative:
            ast["kazo"] = "akuzativo"
        if correl_plural:
            ast["nombro"] = "pluralo"

        # Decompose correlative into prefix + suffix
        for prefix in sorted(CORRELATIVE_PREFIXES.keys(), key=len, reverse=True):
            if correl_check.startswith(prefix):
                suffix = correl_check[len(prefix):]
                if suffix in CORRELATIVE_SUFFIXES:
                    ast["korelativo_prefikso"] = prefix
                    ast["korelativo_sufikso"] = suffix
                    ast["korelativo_signifo"] = CORRELATIVE_PREFIXES[prefix]
                    break
        return ast

    # ==========================================================================
    # STEP 3: Strip Grammatical Ending (-o, -a, -e, -i, -as, -is, -os, -us, -u)
    # Also strip -j (plural) and -n (accusative)
    # ==========================================================================

    remaining = lower_word

    # Handle elision (Rule 16): l' = la, hund' = hundo
    if remaining.endswith(("'", "'")):
        remaining = remaining.rstrip("'").rstrip("'")
        ast["elidita"] = True

        # Special case: l' is the elided article "la"
        if remaining == "l":
            ast["vortspeco"] = "artikolo"
            ast["radiko"] = "la"
            return ast

        # For elided nouns, the ending is implicitly -o
        ast["vortspeco"] = "substantivo"
        # Continue to check if this is a valid stem

    # Strip accusative (-n) first (rightmost)
    if remaining.endswith("n") and len(remaining) > 2:
        ast["kazo"] = "akuzativo"
        remaining = remaining[:-1]

    # Strip plural (-j)
    if remaining.endswith("j") and len(remaining) > 2:
        ast["nombro"] = "pluralo"
        remaining = remaining[:-1]

    # Strip grammatical ending - try longest first
    ending_info = {}
    for ending in ["as", "is", "os", "us"]:  # 2-char verb endings first
        if remaining.endswith(ending) and len(remaining) > len(ending) + 1:
            ending_info = KNOWN_ENDINGS[ending].copy()
            remaining = remaining[:-len(ending)]
            break
    else:
        for ending in ["u", "i", "o", "a", "e"]:  # 1-char endings
            if remaining.endswith(ending) and len(remaining) > len(ending):
                ending_info = KNOWN_ENDINGS[ending].copy()
                remaining = remaining[:-len(ending)]
                break

    if ending_info:
        ast.update(ending_info)

    stem = remaining

    # ==========================================================================
    # STEP 4: FUNDAMENTO ROOT CHECK (CRITICAL!)
    # If the stem is a Fundamento root AND cannot be prefix + another Fundamento root,
    # it's ATOMIC - do NOT decompose!
    # ==========================================================================

    sorted_prefixes = sorted(KNOWN_PREFIXES, key=len, reverse=True)
    sorted_suffixes = sorted(KNOWN_SUFFIXES, key=len, reverse=True)

    def find_fundamento_root(s: str) -> str | None:
        """Find if s or s-minus-suffixes is a Fundamento/protected root."""
        # Direct match
        if s in _FUNDAMENTO_ROOTS or s in PROTECTED_ROOTS:
            return s
        # Try stripping suffixes
        temp = s
        for _ in range(3):  # Max 3 suffix layers
            found = False
            for suffix in sorted_suffixes:
                if temp.endswith(suffix) and len(temp) > len(suffix) + 1:
                    potential = temp[:-len(suffix)]
                    if potential in _FUNDAMENTO_ROOTS or potential in PROTECTED_ROOTS:
                        return potential
                    if potential in KNOWN_ROOTS:
                        temp = potential
                        found = True
                        break
            if not found:
                break
        return None

    def check_prefix_gives_fundamento(s: str) -> tuple[str, str] | None:
        """Check if s = prefix(es) + Fundamento root.

        Returns (first_prefix, ultimate_fundamento_root) or None.
        Handles double-prefix cases (e.g. malrefar → mal + re + far).
        """
        for prefix in sorted_prefixes:
            if s.startswith(prefix) and len(s) > len(prefix):
                remainder = s[len(prefix):]
                # Check if remainder is directly a Fundamento root
                if remainder in _FUNDAMENTO_ROOTS:
                    return (prefix, remainder)
                # Check if remainder minus suffixes leads to Fundamento
                fund = find_fundamento_root(remainder)
                if fund:
                    return (prefix, fund)
                # Double-prefix: remainder itself starts with a prefix + Fundamento root
                for prefix2 in sorted_prefixes:
                    if remainder.startswith(prefix2) and len(remainder) > len(prefix2):
                        remainder2 = remainder[len(prefix2):]
                        if remainder2 in _FUNDAMENTO_ROOTS:
                            return (prefix, remainder2)
                        fund2 = find_fundamento_root(remainder2)
                        if fund2:
                            return (prefix, fund2)
        return None

    def check_suffix_gives_fundamento(s: str) -> tuple[str, list[str]] | None:
        """Check if stripping suffixes from s leads to a known root.

        Returns (root, [suffix1, suffix2, ...]) or None.
        Suffixes are returned in extraction order (right-to-left).
        """
        temp = s
        extracted = []
        for _ in range(3):  # Max 3 suffix layers
            for suffix in sorted_suffixes:
                if temp.endswith(suffix) and len(temp) > len(suffix) + 1:
                    potential = temp[:-len(suffix)]
                    # Stop when we reach a Fundamento or protected root.
                    # KNOWN_ROOTS is intentionally excluded: it contains corpus-extracted stems
                    # (e.g. "bopatr", "bof") that would cause false early stops.
                    # Protected roots handle the key case: "esperant" stops "esperant+an" decomposition.
                    if potential in _FUNDAMENTO_ROOTS or potential in PROTECTED_ROOTS:
                        extracted.append(suffix)
                        return (potential, extracted)
                    # Continue stripping if potential is not a valid root yet
                    extracted.append(suffix)
                    temp = potential
                    break
            else:
                # No suffix matched at this layer
                break
        return None

    # Protected roots: if stem is in PROTECTED_ROOTS, keep it atomic
    if stem in PROTECTED_ROOTS:
        ast["radiko"] = stem
        return ast

    # Check if stem is Fundamento root
    stem_is_fundamento = stem in _FUNDAMENTO_ROOTS

    # Check if stem could be prefix + Fundamento
    prefix_parse = check_prefix_gives_fundamento(stem)

    # Check if stem could be Fundamento + suffix
    suffix_parse = check_suffix_gives_fundamento(stem)

    # Highly productive prefixes that should be preferred when ambiguous
    PRODUCTIVE_PREFIXES = {"mal", "re", "ne", "ek", "eks", "dis", "mis"}

    # Disambiguation logic - Order of priority:
    # 1. If stem is Fundamento and NO affix parses exist → keep atomic
    # 1b. If stem is Fundamento AND suffix parse exists BUT stem is LONGER → keep atomic
    #     Example: "esperant" (language) vs "esper+ant" (one who hopes)
    #     Prefer the longer Fundamento root "esperant"
    # 2. If ONLY suffix parse exists → skip prefix extraction (do suffix)
    # 3. If ONLY prefix parse exists → do prefix extraction
    # 4. If BOTH exist:
    #    a. If prefix is highly productive (re-, mal-) → prefer prefix (re+leg > rel+eg)
    #    b. Otherwise → prefer suffix (bon+eg > bo+neg)
    # 5. If stem is Fundamento AND prefix parse exists → prefer prefix (re+leg > rel)

    skip_prefix = False
    if stem_is_fundamento and not prefix_parse and not suffix_parse:
        # Stem is Fundamento and no affix parse exists - keep atomic
        ast["radiko"] = stem
        return ast
    elif stem_is_fundamento and suffix_parse and not prefix_parse:
        # CRITICAL: stem is Fundamento AND suffix parse exists
        # Prefer the LONGER Fundamento root
        # Example: "esperant" vs "esper+ant" → prefer "esperant"
        suffix_root = suffix_parse[0]  # e.g., "esper"
        if len(stem) > len(suffix_root):
            # stem is longer → keep atomic (e.g., "esperant" > "esper")
            ast["radiko"] = stem
            return ast
        # Otherwise fall through to suffix extraction
    elif suffix_parse and not prefix_parse:
        # Only suffix parse exists - skip prefix extraction
        skip_prefix = True
    elif suffix_parse and prefix_parse:
        # BOTH exist - check if prefix is highly productive
        # prefix_parse = (prefix, root)
        extracted_prefix = prefix_parse[0]
        if extracted_prefix in PRODUCTIVE_PREFIXES:
            # Highly productive prefix - prefer prefix parse
            # Example: releg = re+leg (not rel+eg)
            skip_prefix = False
        else:
            # Less common prefix - prefer suffix parse
            # Example: boneg = bon+eg (not bo+neg)
            skip_prefix = True
    elif not stem_is_fundamento and prefix_parse:
        # Stem is NOT Fundamento, only prefix parse exists - do prefix extraction
        skip_prefix = False
    elif stem_is_fundamento and prefix_parse:
        # AMBIGUOUS: stem is Fundamento AND prefix parse exists
        # Example: releg = re+leg (not rel)
        # Prefer the prefix parse (more compositional)
        skip_prefix = False

    extracted_prefixes = []

    if not skip_prefix:
        max_prefix_depth = 3
        for _ in range(max_prefix_depth):
            # STOP if stem is now a Fundamento/protected root
            if stem in _FUNDAMENTO_ROOTS or stem in PROTECTED_ROOTS:
                break

            # STOP if stem can be cleanly decomposed as fundamento_root + suffix,
            # UNLESS a prefix+Fundamento decomposition also exists (which takes priority).
            # Without this guard, "bonec" after "mal" → incorrectly "bo"+"nec" (corpus root).
            # Exception: "disig" has dis+ig (both Fundamento) — prefix should win.
            _local_suf = check_suffix_gives_fundamento(stem)
            if _local_suf and (_local_suf[0] in _FUNDAMENTO_ROOTS or _local_suf[0] in PROTECTED_ROOTS):
                if not check_prefix_gives_fundamento(stem):
                    break

            found_prefix = False
            for prefix in sorted_prefixes:
                if stem.startswith(prefix) and len(stem) > len(prefix):
                    remainder = stem[len(prefix):]

                    # Check if remainder leads to a Fundamento root (directly or via suffixes)
                    fund_root = find_fundamento_root(remainder)
                    if fund_root:
                        extracted_prefixes.append(prefix)
                        stem = remainder
                        found_prefix = True
                        break

                    # Double-prefix: remainder = prefix2 + fundamento_root (e.g. malrefar → mal + refar)
                    # We extract the outer prefix and let the next loop iteration handle the inner one.
                    if check_prefix_gives_fundamento(remainder) is not None:
                        extracted_prefixes.append(prefix)
                        stem = remainder
                        found_prefix = True
                        break

                    # Corpus-vocabulary fallback: only accept if no Fundamento-based
                    # decomposition was possible and the remainder is a complete word.
                    if remainder in KNOWN_ROOTS and len(remainder) >= 2:
                        extracted_prefixes.append(prefix)
                        stem = remainder
                        found_prefix = True
                        break

            if not found_prefix:
                break

    ast["prefiksoj"] = extracted_prefixes

    # ==========================================================================
    # STEP 6: Suffix Extraction (with Fundamento guard)
    # Strip suffixes right-to-left until we reach a Fundamento/known root
    # ==========================================================================

    extracted_suffixes = []
    max_suffix_depth = 3

    # If we already determined a suffix parse leads to Fundamento AND we didn't extract prefixes,
    # use it directly. This handles cases like belul+in+o where intermediate "belul" is not a known root.
    # BUT: if we extracted prefixes, the suffix_parse was computed on the ORIGINAL stem, not the
    # POST-prefix stem. So we need to recalculate.
    if suffix_parse and not extracted_prefixes:
        # suffix_parse = (root, [suffix1, suffix2, ...]) in extraction order
        root_from_suffix, suffixes_found = suffix_parse
        stem = root_from_suffix
        extracted_suffixes = suffixes_found
    else:
        # Standard suffix extraction - one layer at a time
        for _ in range(max_suffix_depth):
            # If stem is now a Fundamento/protected root, stop
            if stem in _FUNDAMENTO_ROOTS or stem in PROTECTED_ROOTS:
                break

            found_suffix = False
            for suffix in sorted_suffixes:
                if stem.endswith(suffix):
                    potential = stem[:-len(suffix)]

                    # Special case: affectionate suffixes (-ĉj, -nj) accept truncated stems
                    # that exist in our lookup tables, even if they're very short (e.g., "a")
                    if suffix == "ĉj" and potential in AFFECTIONATE_ROOT_LOOKUP:
                        extracted_suffixes.append(suffix)
                        stem = potential
                        found_suffix = True
                        break
                    if suffix == "nj" and potential in AFFECTIONATE_ROOT_LOOKUP_NJ:
                        extracted_suffixes.append(suffix)
                        stem = potential
                        found_suffix = True
                        break

                    # For non-affectionate suffixes, require minimum stem length
                    if len(stem) <= len(suffix) + 1:
                        continue

                    # Accept if potential is a valid root
                    if (potential in _FUNDAMENTO_ROOTS or
                        potential in PROTECTED_ROOTS or
                        potential in KNOWN_ROOTS or
                        potential in KNOWN_PARTICLES or
                        potential in KNOWN_PREPOSITIONS):

                        # Make sure we're not incorrectly splitting a protected root
                        if stem not in PROTECTED_SUFFIX_ROOTS:
                            extracted_suffixes.append(suffix)
                            stem = potential
                            found_suffix = True
                            break

            if not found_suffix:
                break

    # Reverse suffixes (we extracted from right-to-left, but want left-to-right order)
    ast["sufiksoj"] = extracted_suffixes

    # Add participle metadata if found
    for suffix in extracted_suffixes:
        if suffix in PARTICIPLE_SUFFIXES:
            participle_info = PARTICIPLE_SUFFIXES[suffix]
            ast["participo_voĉo"] = participle_info["voĉo"]
            ast["participo_tempo"] = participle_info["tempo"]
            break

    # ==========================================================================
    # STEP 6b: Affectionate Suffix Root Recovery (-ĉj, -nj)
    # ==========================================================================
    # These suffixes truncate the root, so we need to recover the full root
    # from a lookup table. E.g., paĉjo has stem "pa" but root should be "patr"
    # For -nj (female affectionate), we also add the implicit -in suffix since
    # panjo comes from patrino (patr + in + o), not just patro
    if "ĉj" in extracted_suffixes or "nj" in extracted_suffixes:
        truncated_root = stem
        recovered_root = None

        if "nj" in extracted_suffixes:
            # Use -nj lookup (female affectionate)
            recovered_root = AFFECTIONATE_ROOT_LOOKUP_NJ.get(truncated_root)
            # Add implicit -in suffix since -nj words derive from feminine forms
            # panjo = patr + in + nj + o (from patrino)
            # We insert -in BEFORE -nj in the suffix list
            if recovered_root and "in" not in extracted_suffixes:
                nj_idx = extracted_suffixes.index("nj")
                extracted_suffixes.insert(nj_idx, "in")
                ast["sufiksoj"] = extracted_suffixes
        elif "ĉj" in extracted_suffixes:
            # Use -ĉj lookup (male affectionate)
            recovered_root = AFFECTIONATE_ROOT_LOOKUP.get(truncated_root)

        if recovered_root:
            # Store both truncated and recovered for debugging/training
            ast["radiko_trunkita"] = truncated_root  # The truncated form found
            stem = recovered_root  # Use recovered root for embeddings

    # ==========================================================================
    # STEP 7: Identify Root (with compound word fallback)
    # ==========================================================================

    # FOREIGN-ORTHOGRAPHY FAST-PATH: a capitalized word containing
    # characters or digraphs that aren't Esperanto orthography (Q/W/X/Y or
    # sh/ch/th/ph) is foreign with very high confidence. Don't bother trying
    # morphology — these stems coincidentally matching DICTIONARY_ROOTS
    # would otherwise produce misclassifications like "Christian" → adjektivo.
    if original_word[0].isupper() and _has_foreign_orthography(original_word):
        return categorize_unknown_word(original_word)

    # Capitalization guard: if the original word was capitalized and its
    # stem is not a recognized Esperanto root, it's a proper noun (or foreign
    # word). Route to categorize_unknown_word.
    #
    # EXCEPTIONS that fall through to morphology:
    #   1. Adjectival ending (-a/-aj/-an/-ajn) AND stem in DICTIONARY_ROOTS
    #      — catches "Genetika" (stem "genetik"), "Hungaraj" (stem "hungar").
    #      Adjectival endings are reliable because adjectives MUST agree with
    #      a noun, so genuine modifier-position usage self-evidences.
    #   2. Substantivo ending (-o/-oj/-on/-ojn) AND stem in DICTIONARY_ROOTS
    #      — catches "Manifesto" (stem "manifest"), "Espero" (stem "esper"),
    #      "Hundo" (stem "hund"). A capitalized -o-ending word whose stem is
    #      a recognized Esperanto root (full inventory, not just the ~2K
    #      Fundamento set) HAS a valid common-noun reading. Whether it is
    #      actually proper here is then decided structurally by the
    #      sentence-level reanalysis (sentence-initial → trust morphology;
    #      mid-sentence capitalization → proper). This widens the
    #      morphological-validity gate from _FUNDAMENTO_ROOTS to the full
    #      root inventory, mirroring exception 1 for nouns. Foreign names
    #      that merely look -o-final are already filtered upstream by the
    #      foreign-orthography fast-path; the irreducibly-ambiguous residual
    #      (esperantized names like "Leono"/"Marko" sharing a root) is what
    #      the position logic and a future learned tie-breaker resolve.
    #   3. Substantivo ending AND stem is a *verified* Esperanto compound
    #      (both halves recognized via _is_genuine_esperanto_compound).
    #      Catches "Membroŝtatoj" (membr+ŝtat) where no single root matches.
    #
    # We deliberately do NOT extend to -e (adverb) endings — many foreign
    # names end in -e ("Shakespeare", "Goethe", "Marie") and DICTIONARY_ROOTS
    # contains their stems too. The -e adverb case is handled by the
    # sentence-level reanalysis using alt-subject case-marking.
    if (original_word[0].isupper()
            and stem not in _FUNDAMENTO_ROOTS
            and stem not in PROTECTED_ROOTS):
        lower_word = original_word.lower()
        had_adjectival_ending = (
            lower_word != stem
            and (lower_word.endswith(('aj', 'an', 'ajn'))
                 or lower_word.endswith('a'))
        )
        had_substantivo_ending = (
            lower_word != stem
            and (lower_word.endswith(('oj', 'on', 'ojn'))
                 or lower_word.endswith('o'))
        )
        had_substantivo_compound = (
            had_substantivo_ending
            and _is_genuine_esperanto_compound(stem)
        )
        # ADVERBS (-e). This used to be excluded on the grounds that "many foreign
        # names end in -e (Shakespeare, Goethe, Marie)". That reasoning is now
        # obsolete: CAPITALIZATION_RATIO separates them cleanly and empirically —
        #     intertempe 0.20 · multokaze 0.00 · krome 0.09   (common words)
        #     shakespeare 1.00 · nietzsche 0.98               (names)
        # and it runs AFTER this guard, so a real name is still promoted. Excluding
        # -e cost us `Intertempe`, `Multokaze`, `Krome` — sentence-initial adverbs
        # tagged propra_nomo, which then STOLE THE SUBJECT SLOT. 26% of our
        # subject-precision errors.
        had_adverbial_ending = lower_word != stem and lower_word.endswith(('e', 'en'))
        had_adverbial_compound = (
            had_adverbial_ending
            and (stem in DICTIONARY_ROOTS or _is_genuine_esperanto_compound(stem))
        )
        # VERBS. The guard had no verb branch at all, so a capitalized PREFIXED
        # verb fell through to "unknown -> proper noun":
        #     `Enhavas` = en + hav  ->  stem `enhav` is not a whole root  ->  PROPN
        # Bare verbs (`Venis`, `Estas`) survived because their stem IS a root, which
        # is why this went unnoticed. Sentence-initial verbs are ordinary Esperanto.
        had_verbal_ending = lower_word != stem and lower_word.endswith(
            ('as', 'is', 'os', 'us', 'i', 'u'))
        had_verbal_compound = (
            had_verbal_ending
            and (stem in DICTIONARY_ROOTS or _is_genuine_esperanto_compound(stem))
        )
        # Adjectival compounds (e.g., "Multiklasa" = multi + klas + a) — same
        # idea as substantivo compounds but for -a-ending words. Stem must
        # decompose into recognized Esperanto morphemes.
        had_adjectival_compound = (
            had_adjectival_ending
            and _is_genuine_esperanto_compound(stem)
        )
        if not (
            (had_adjectival_ending and stem in DICTIONARY_ROOTS)
            or (had_substantivo_ending and stem in DICTIONARY_ROOTS)
            or had_substantivo_compound
            or had_adjectival_compound
            or had_adverbial_compound
            or had_verbal_compound
        ):
            return categorize_unknown_word(original_word)
        # Fall through: word is capitalized + valid Esperanto morphology.

    if stem in KNOWN_ROOTS or stem in _FUNDAMENTO_ROOTS or stem in PROTECTED_ROOTS:
        ast["radiko"] = stem
        return ast

    if stem in KNOWN_PARTICLES or stem in KNOWN_PREPOSITIONS:
        ast["radiko"] = stem
        return ast

    # Try compound word decomposition (root + root)
    # Patterns run in priority order across ALL split positions before the next pattern.
    # This prevents an early split with a lower-priority pattern from shadowing the
    # correct split found at a later position by a higher-priority pattern.
    if len(stem) >= 4:
        splits = [(stem[:i], stem[i:]) for i in range(2, len(stem) - 2)]

        # Pattern 1 (highest priority): root1 + o + root2 (linking vowel)
        for first, rest in splits:
            if rest.startswith("o") and len(rest) > 2:
                second = rest[1:]
                if first in KNOWN_ROOTS and second in KNOWN_ROOTS:
                    ast["radiko"] = second
                    ast["kunmetitaj_radikoj"] = [first, second]
                    return ast

        # Pattern 2b: root1 + (fundamento_root2 + suffix)
        # Preferred over Pattern 2 to produce a Fundamento root as the head.
        # Example: librvendejo → libr + (vend + ej) rather than libr + vendej.
        for first, rest in splits:
            if (first in KNOWN_ROOTS or first in _FUNDAMENTO_ROOTS) and len(rest) >= 3:
                for suffix in sorted_suffixes:
                    if rest.endswith(suffix) and len(rest) > len(suffix) + 1:
                        second = rest[:-len(suffix)]
                        if second in _FUNDAMENTO_ROOTS or second in PROTECTED_ROOTS:
                            ast["radiko"] = second
                            ast["kunmetitaj_radikoj"] = [first, second]
                            ast["sufiksoj"] = ast.get("sufiksoj", []) + [suffix]
                            return ast

        # Pattern 2: root1 + root2 (no linking vowel)
        for first, rest in splits:
            if first in KNOWN_ROOTS and rest in KNOWN_ROOTS:
                ast["radiko"] = rest
                ast["kunmetitaj_radikoj"] = [first, rest]
                return ast

        # Pattern 3: preposition + root
        for prep in KNOWN_PREPOSITIONS:
            if stem.startswith(prep) and len(stem) > len(prep):
                remainder = stem[len(prep):]
                if remainder in KNOWN_ROOTS:
                    ast["radiko"] = remainder
                    ast["prefiksoj"].insert(0, prep)
                    return ast

    # Last resort: if no valid Esperanto root found, try phonological acceptance
    # for neologisms (valid Esperanto phonology but not yet in any vocabulary),
    # then fall back to categorize_unknown_word for genuine foreign/unknown words.
    if stem not in KNOWN_ROOTS and stem not in _FUNDAMENTO_ROOTS:
        if _is_valid_eo_stem(stem):
            # Phonologically valid Esperanto root not in vocabulary = neologism.
            # Accept it so modern words (komput, ekran, retum, ...) parse correctly.
            ast["radiko"] = stem
            ast["kategorio"] = "neologismo"
            return ast
        return categorize_unknown_word(original_word, f"Ne povis trovi validan radikon. Restaĵo: '{stem}'")

    ast["radiko"] = stem
    return ast





# ---------------------------------------------------------------------------
# #828 — THE PARSER STOPS COMMITTING SILENTLY.
#
# `klareco/morphology.py` enumerates every reading the grammar permits and RANKS
# them by SELECTIONAL RESTRICTIONS (voko-akrido's typed lexicon + affix table).
# The parser now packs them into OR-nodes stamped with WHO collapsed each (an
# earlier standalone `klareco/forest.py` was never wired in and was deleted).
#
# The parser called NEITHER. It ran its own morphology, picked one reading, and
# discarded the rest without recording that a choice had been made. That is how
# `Esperanton` -> esper+ant happened: it did not FAIL, it COMMITTED.
#
# MEASURED, comparing the two implementations on 10,223 corpus word types:
#     same root      78.8%
#     DIFFERENT       2.1%   <- and morphology.py is RIGHT in almost all of them
#     parser only    19.0%   <- closed classes: function words, correlatives, numerals
#
# The disagreements are the parser OVER-APPLYING PREFIXES — precisely the bug the
# selectional table already fixes (`p(re, verb)`: `re-` demands a VERB):
#     diskuto   parser: dis+kut    morphology: diskut    "discussion"
#     eklezio   parser: ek+lezi    morphology: eklezi    "church"
#     revuo     parser: re+vu      morphology: revu      "magazine"
#
# So morphology.py OWNS the decomposition of CONTENT words. The parser keeps the
# closed classes it does better — correlatives, pronouns, function words,
# numerals, proper nouns — which morphology.py does not model at all.
# ---------------------------------------------------------------------------

_MORPH_OWNS = ('substantivo', 'adjektivo', 'adverbo', 'verbo')

# How far apart two readings must be before the ranker may claim it DECIDED.
# Below this they are effectively tied, and claiming a decision we did not make
# is exactly the arbitrariness this exercise abolishes.
_DECISION_MARGIN = 0.5


def _apply_morphology(ast: dict, word: str) -> dict:
    """Let klareco.morphology own the decomposition — and RECORD THE ALTERNATIVES."""
    from klareco import morphology as _m

    if not isinstance(ast, dict) or ast.get('vortspeco') not in _MORPH_OWNS:
        return ast
    readings = _m.analyze(word)
    if not readings:
        return ast

    best = readings[0]
    ast['radiko'] = best.radiko
    ast['prefiksoj'] = best.prefiksoj
    ast['sufiksoj'] = best.sufiksoj
    ast['kunmetitaj_radikoj'] = best.kunmetitaj_radikoj

    # THE STEM, EXACTLY AS IT APPEARS. Without this the word cannot be rebuilt:
    # the LINKING VOWEL of a compound is optional in Esperanto (`hundodomo` has
    # one, `mondmilito` does not), and the old AST threw it away — so the deparser
    # GUESSED, always inserted an `o`, and turned `jarcento` into `jarocento` and
    # `enhavas` into `enohavas`. Nothing caught it, because there was no
    # round-trip test.
    ast['tigo'] = ''.join(m.form for m in best.morphemes if m.kind != 'finaĵo')
    ast['morfemoj'] = best.to_dict()['morfemoj']
    ast['morfologia_formo'] = best.surface

    if len(readings) == 1:
        # `parse_word` calls `_apply_morphology` twice for a hyphenated
        # compound: once on the HEAD sub-word alone (recursively, via
        # `_parse_word_impl`'s hyphen-split), then again on the copied
        # compound ast with the FULL hyphenated string. If the head had
        # multiple readings, that first call left a self-consistent
        # `alternativoj` on `ast` (all options' surface matching the HEAD's
        # own `morfologia_formo`). This second call just overwrote `radiko`/
        # `tigo`/`morfemoj`/`morfologia_formo` to the FULL compound's single
        # reading — but without this pop, the stale `alternativoj` survives
        # with candidates whose surface no longer matches, which
        # syntax_graph's validator (rightly) rejects on compact_ast()
        # (klareco#933-adjacent: reproduced on 'Bel-Horizonto', 2/20,000
        # sampled store sentences).
        ast.pop('alternativoj', None)
        return ast                      # One candidate in this bounded search.

    margin = best.score - readings[1].score
    solved = margin >= _DECISION_MARGIN
    ast['alternativoj'] = {
        'version': 1,
        'nivelo': 'morfemo',
        'aplikita': 0,
        'selection_policy': 'lexical-types-and-morpheme-cost-v1',
        'selection_status': 'heuristic' if solved else 'unresolved',
        'completeness': 'bounded_lexicon_search',
        'elektita': 0 if solved else None,
        'fonto': 'regulo' if solved else None,
        'kialo': (
            ((f'the runner-up violates a selectional restriction '
              f'({readings[1].violations[0]})') if readings[1].violations
             else f'fewer morphemes (Occam): {len(best.morphemes)} vs '
                  f'{len(readings[1].morphemes)}')
            if solved else
            (f'TIED within the heuristic margin: top scores {best.score:+.1f} '
             f'and {readings[1].score:+.1f}; bounded search returned '
             f'{len(readings)} readings')
        ),
        'opcioj': [r.to_dict() for r in readings],
    }
    return ast



def _apply_senses(ast: dict) -> dict:
    """SENSE-level OR-nodes (#830) — the third level of the forest.

    Same node type as the morpheme level, same `fonto`/`kialo` machinery. Only
    `nivelo` changes. That is the payoff of having ONE mechanism:

        morfemo   papero = paper|o  OR  pap|er|o
        alligo    "kun teleskopo" attaches to VIDIS  OR  to VIRON
        senco     `hundo` = the ANIMAL  OR  an INSULT for an aggressive man

    `hund` has THREE senses in ReVo. **Which one is meant is not a grammatical
    question**, and nothing in this parser answers it. So we do not pretend to:
    `fonto=None`, and the OR-node stands.

    Bick measured this on Esperanto: 3.8% of noun lemmas are semantically
    ambiguous in running text. That is the sense residue, and it is where a
    learned ranker belongs — and nowhere else.
    """
    root = (ast.get('radiko') or '').lower()
    if not root or ast.get('vortspeco') not in _MORPH_OWNS:
        return ast
    from klareco.ontology import ontology
    onto = ontology()

    # ── DO NOT EMBED DICTIONARY TEXT IN THE AST ─────────────────────────────
    #
    # This used to write the full ReVo DEFINITION into every token:
    #
    #     senco: "Membro: ano de la Berlina Grupo; anoj de la ..."   162 bytes
    #
    # 162 of 436 bytes per token — 37% of the AST — and the token dicts are
    # serialised THREE times over (`vortoj`, `propozicioj`, `aliaj`). Across 5.4M
    # sentences that turned a 20 GB corpus into **101 GB** and filled the disk.
    #
    # It is also pure duplication: a sense is a property of the ROOT, it is static,
    # and it already lives in `ontology_nodes` keyed by exactly that root. The AST
    # is a parse of THIS sentence; it is not a place to cache a dictionary.
    #
    # `senco` had no consumer at all outside one test. So we record the FACT of the
    # ambiguity — which is what the residue accounting needs (VISION.md: `fonto`
    # None IS the residue, counted) — and NOT the text of it. Anyone who wants the
    # definitions looks them up by `radiko`, which is right there.
    senses = onto.senses(root)
    if len(senses) < 2:
        return ast                 # a single sense is not a choice

    ast['sencoj'] = {
        'nivelo': 'senco',
        'elektita': None,          # NOTHING deterministic can choose
        'fonto': None,             # == THE RESIDUE
        'n_opcioj': len(senses),   # the COUNT. Look the text up by `radiko`.
    }
    return ast


def parse_word(word: str) -> dict:
    """Parse a single word, then let the corpus's own USAGE overrule morphology.

    `parse_word` is the CONTEXT-FREE entry point: no sentence, so no position, no
    agreement, no neighbours. Morphology is all it has — and morphology alone is
    wrong for a lexicalized name:

        Brisbane -> brisban + e -> ADVERBO

    `brisban` really IS a ReVo headword (Brisbano, the city), so the adverb
    reading is morphologically impeccable. It is just not what the word means. The
    corpus settles it: `brisbane` is capitalised mid-sentence 100% of the time.

    Safe to apply here because the gap is wide and empty — the adjectives the
    agreement pass exists to protect sit far below the threshold:

        brisbane 1.00  shakespeare 1.00  maria 0.99  petro 0.98
        centra   0.34  nova        0.26  polaj 0.17  usona 0.15

    Sentence-level parsing applies the same rule again in
    `_apply_capitalization_ratio`; doing it here as well means the word-level API
    and the sentence-level API agree, instead of quietly disagreeing.
    """
    ast = _parse_word_impl(word)

    # (0) THE LEXICAL FACT: ReVo says this root's bare form is a PROPER NOUN, and
    # no derivational affix has been applied. `Zamenhof`, `Varsovio`, `Ameriko`.
    # (`amerikano` = amerik + AN + o carries a derivation, so it is NOT caught.)
    #
    # But a root can be BOTH — and this is not a technicality, it is 30 of our
    # false positives:
    #     gent  = "tribe"  (common)  AND  Gento = Ghent  (a city)
    #     aldon = "add"    (common)  AND  Aldono
    # So the lexical fact is NECESSARY, not SUFFICIENT. Capitalisation
    # disambiguates the homonym — and note this is capitalisation doing the job it
    # is actually good at: separating two readings the LEXICON has already
    # narrowed to two, rather than guessing from scratch.
    #
    # The usage check is the third leg: if the corpus strongly says this type
    # behaves like a common word, believe the corpus.
    if (isinstance(ast, dict)
            and word[:1].isupper()
            and (ast.get('radiko') or '').lower() in NAME_ROOTS
            and not ast.get('sufiksoj') and not ast.get('prefiksoj')
            and ast.get('vortspeco') != 'verbo'
            and word.lower() not in _ALL_FUNCTION_WORDS
            and _usage_says_name(word) is not False):
        ast['vortspeco'] = 'propra_nomo'
        ast['kategorio'] = 'propranomo'
        ast['propra_nomo_evidence'] = 'revo_name_root'
        return ast

    if (isinstance(ast, dict)
            and word[:1].isupper() and not word.isupper()
            and ast.get('vortspeco') in _CONTENT_VORTSPECOJ
            and word.lower() not in _ALL_FUNCTION_WORDS
            and _usage_says_name(word) is True):
        ast['vortspeco'] = 'propra_nomo'
        ast['kategorio'] = 'propranomo'
        # DO NOT clobber `radiko`. An assimilated name INFLECTS, and keeping the
        # stem is what makes Esperanto/Esperanton both resolve to `esperant`, and
        # Petro/Petron to `petr`. Overwriting radiko with the surface form throws
        # that away — and roots are the whole point.
        ast['propra_nomo_evidence'] = 'capitalization_ratio'
    # The grammar may permit more than one reading. SAY SO, rather than
    # committing to one and discarding the rest in silence.
    return _apply_senses(_apply_morphology(ast, word))

def categorize_unknown_word(word: str, error_msg: str = "") -> dict:
    """
    Categorize an unknown word that failed to parse.

    Returns an AST node marking the word as non-Esperanto with best-guess categorization.
    Categories (Pure Esperanto):
    - propranomo_konata: Known proper noun from dictionary (analizstato=sukceso!)
    - propranomo: Capitalized word (person, place)
    - fremda_vorto: Lowercase but not Esperanto
    - numero_laŭvorta: Numeric
    - nekonata: Cannot categorize
    """
    ast = {
        "tipo": "vorto",
        "plena_vorto": word,
        "radiko": word,
        "vortspeco": "nekonata",
        "analizstato": "malsukceso",
        "analizeraro": error_msg,
        "kategorio": "nekonata",
        "nombro": "singularo",
        "kazo": "nominativo",
        "prefiksoj": [],
        "sufiksoj": [],
    }

    # Categorization heuristics

    # 1. Number literal (digits)
    if word.isdigit():
        ast["kategorio"] = "numero_laŭvorta"
        ast["vortspeco"] = "numero"
        return ast

    # 2. Proper name (starts with capital letter).
    #
    # No gazetteer. A capitalized word only reaches categorize_unknown_word
    # when the morphology layer found NO valid Esperanto decomposition
    # against the root lexicon (the capitalization guard already let every
    # decomposable word fall through to morphology). Non-decomposable +
    # capitalized IS a proper noun by deterministic negative detection —
    # this needs no world-knowledge lookup. Entity *type*
    # (persono/loko/organizaĵo) is deliberately NOT decided here; that is
    # the sense axis and belongs to the ontology/learned layer downstream,
    # not to a Wikipedia-title gazetteer in the parser.
    if word[0].isupper() and len(word) > 1:
        # Successfully classified — deterministically, as a proper noun.
        ast["analizstato"] = "sukceso"
        ast["analizeraro"] = ""
        ast["vortspeco"] = "propra_nomo"
        ast["kategorio"] = "propranomo"
        ast["propra_nomo_evidence"] = "morphology_no_decomposition"

        # Esperantized proper nouns carry Esperanto case/number endings
        # (Parizon, Berlinoj). Extract them deterministically; bare-foreign
        # names (Washington) have none and stay nominative singular.
        if word.endswith(('o', 'on', 'oj', 'ojn')):
            ast["kategorio"] = "propranomo_esperantigita"
            if word.endswith('n'):
                ast["kazo"] = "akuzativo"
                word = word[:-1]
            if word.endswith('j'):
                ast["nombro"] = "pluralo"

        return ast

    # 3. Single letter (often grammar examples)
    if len(word) == 1:
        ast["kategorio"] = "unusola_litero"
        ast["vortspeco"] = "ekzemplo"
        return ast

    # 4. Foreign word (lowercase, no Esperanto structure)
    # Has no recognizable Esperanto endings or morphology
    ast["kategorio"] = "fremda_vorto"
    ast["vortspeco"] = "fremda_vorto"

    return ast


# -----------------------------------------------------------------------------
# --- Layer 2: Syntactic Analyzer (parse)
# -----------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Preprocess text before parsing to normalize punctuation and whitespace.

    - Converts CX-system (cx, gx, etc.) to Unicode (ĉ, ĝ, etc.)
    - Converts em-dashes, en-dashes to spaces
    - Normalizes smart quotes to straight quotes
    - Normalizes whitespace
    """
    # Normalize CX-system (ASCII representation) to Unicode
    # This is used in older Esperanto texts from Project Gutenberg
    cx_replacements = {
        'Cx': 'Ĉ', 'cx': 'ĉ', 'CX': 'Ĉ',
        'Gx': 'Ĝ', 'gx': 'ĝ', 'GX': 'Ĝ',
        'Hx': 'Ĥ', 'hx': 'ĥ', 'HX': 'Ĥ',
        'Jx': 'Ĵ', 'jx': 'ĵ', 'JX': 'Ĵ',
        'Sx': 'Ŝ', 'sx': 'ŝ', 'SX': 'Ŝ',
        'Ux': 'Ŭ', 'ux': 'ŭ', 'UX': 'Ŭ',
    }
    for old, new in cx_replacements.items():
        text = text.replace(old, new)

    # Replace various dash types with spaces to separate words
    # Pad rather than delete: the dash is then tokenised as punctuation and
    # woven back into `vortoj` (the parser never sees it), so the round trip
    # keeps it instead of silently dropping `NGC 5765 — NGC 5765A` -> `NGC 5765 NGC...`.
    text = text.replace('—', ' — ')  # em-dash
    text = text.replace('–', ' – ')  # en-dash
    text = text.replace('―', ' ― ')  # horizontal bar

    # Normalize smart quotes to straight quotes (will be removed later)
    text = text.replace('"', '"')  # left double quote
    text = text.replace('"', '"')  # right double quote
    text = text.replace(''', "'")  # left single quote
    text = text.replace(''', "'")  # right single quote
    text = text.replace('‚', "'")  # low single quote
    text = text.replace('„', '"')  # low double quote

    # Normalize whitespace (multiple spaces to single space)
    text = ' '.join(text.split())

    return text


# =============================================================================
# Subordinate Clause Parsing (Issue #691)
# =============================================================================

# Subordinating conjunctions that introduce clauses
SUBORDINATING_CONJUNCTIONS = {
    # Complement clauses (ke-clauses) - become objects
    "ke": "complement",

    # Relative clauses (attach to nouns)
    "kiu": "relative",
    "kio": "relative",
    "kiuj": "relative",
    "kiujn": "relative",
    "kiun": "relative",

    # Temporal clauses (adverbial)
    "kiam": "temporal",
    "dum": "temporal",
    "antaŭ": "temporal",  # antaŭ ol
    "post": "temporal",   # post kiam

    # Conditional clauses (adverbial)
    "se": "conditional",

    # Causal clauses (adverbial)
    "ĉar": "causal",

    # Concessive clauses (adverbial)
    "kvankam": "concessive",
    "malgraŭ": "concessive",  # malgraŭ ke

    # Purpose clauses (adverbial)
    "por": "purpose",  # por ke
}


# Words that are BOTH a preposition and a subordinating conjunction. As a
# preposition they head a fronted PP ("Post la milito, …", "Dum la vojaĝo …")
# that must not be mistaken for a clause. See _is_fronted_pp_not_clause (#871).
_DUAL_USE_PREP_CONJ = frozenset({"post", "antaŭ", "dum", "por", "malgraŭ"})
# Words that, right after a dual-use word, mark a genuine subordinate clause.
_EXPLICIT_SUBORDINATORS = frozenset({"ke", "ol", "se"})


def _is_fronted_pp_not_clause(word_asts: list, i: int) -> bool:
    """A dual-use word at index i: is it a PREPOSITION (fronted PP), not a
    subordinating conjunction? (#871)

    Conjunction (returns False) iff it introduces a real clause:
      - an explicit subordinator (ke/ol/se) or a ki-correlative follows, OR
      - a finite verb sits before the next comma (a delimited fronted clause,
        e.g. "Dum ŝi legis, li dormis").
    Otherwise it heads a fronted PP ("Post la milito, homoj revenis") → True.
    """
    nxt = None
    for j in range(i + 1, len(word_asts)):
        if isinstance(word_asts[j], dict) and word_asts[j].get("vortspeco") != "interpunkcio":
            nxt = word_asts[j]
            break
    if nxt is None:
        return True
    if _is_ki_correlative(nxt) or (nxt.get("radiko", "").lower() in _EXPLICIT_SUBORDINATORS):
        return False
    comma_j = next((j for j in range(i + 1, len(word_asts))
                    if isinstance(word_asts[j], dict)
                    and word_asts[j].get("plena_vorto") == ","), None)
    if comma_j is not None and any(
            isinstance(word_asts[j], dict)
            and word_asts[j].get("vortspeco") == "verbo"
            and word_asts[j].get("tempo")
            for j in range(i + 1, comma_j)):
        return False
    return True


# =============================================================================
# RELATIVE CLAUSE HANDLING
# =============================================================================


def _is_ki_correlative(ast: dict) -> bool:
    """Return True if *ast* is a ki- correlative (kiu/kiun/kio/kie/kiam…)."""
    return (ast.get("vortspeco") == "korelativo" and
            ast.get("korelativo_prefikso") == "ki")


def _find_relative_clause_end(word_asts: list, start: int) -> int:
    """
    Return the end index (exclusive) of the relative clause whose
    ki-correlative is at *start*.

    The clause ends right before the second finite verb at nesting depth 0.
    Each new subordinate opener (another ki-correlative or ke/se/ĉar/…)
    pushes depth; the next verb at that depth pops it.

    Returns len(word_asts) if the clause runs to the end of the sentence.
    """
    depth = 0       # extra nesting inside this relative clause
    verb_count = 0  # finite verbs seen at depth 0

    non_sub_coords = {"kaj", "sed", "aŭ", "nek", "do", "tial"}

    for j in range(start + 1, len(word_asts)):
        ast = word_asts[j]
        radiko = ast.get("radiko", "").lower()
        vortspeco = ast.get("vortspeco", "")

        if _is_ki_correlative(ast):
            depth += 1
        elif radiko in SUBORDINATING_CONJUNCTIONS and radiko not in non_sub_coords:
            depth += 1
        elif vortspeco == "verbo":
            if depth > 0:
                depth -= 1      # verb closes a nested sub-clause
            else:
                verb_count += 1
                if verb_count >= 2:
                    return j    # second verb = first word of main clause

    return len(word_asts)


def find_relative_clause_spans(word_asts: list) -> list:
    """
    Return list of (start, end) spans (end exclusive) for every relative
    clause in *word_asts*.

    A relative clause is introduced by a ki-correlative that is NOT at
    sentence position 0 (position-0 ki-correlatives are question words).
    Multi-level nesting is handled transparently: scanning jumps past each
    already-found span.

    Fronted-PP question exception: when a ki-correlative is preceded by a
    preposition (`En kiu lando…?`, `Al kiu…?`, `Per kio…?`, `Pri kio…?`),
    it's a fronted-PP interrogative pattern, NOT a relative clause. The
    relative-clause analysis would null out the main-clause subjekto /
    verbo / objekto for these very common natural Esperanto questions.
    """
    spans = []
    i = 0
    while i < len(word_asts):
        if i > 0 and _is_ki_correlative(word_asts[i]):
            # Fronted-PP question check: any preposition appears in the
            # prefix [0:i] without an intervening noun/pronoun antecedent.
            # The antecedent of a relative clause is the noun immediately
            # before the ki-correlative; a preceding preposition without
            # an intervening noun means we're inside (or just past) a
            # sentence-initial PP — a question pattern, not a relative.
            is_fronted_pp_question = False
            for j in range(i - 1, -1, -1):
                vs = word_asts[j].get('vortspeco')
                if vs in ('substantivo', 'propra_nomo', 'pronomo'):
                    break  # found antecedent → real relative clause
                if vs == 'prepozicio':
                    is_fronted_pp_question = True
                    break
            if is_fronted_pp_question:
                i += 1
                continue
            end = _find_relative_clause_end(word_asts, i)
            spans.append((i, end))
            i = end         # jump past the whole clause
        else:
            i += 1
    return spans


def _build_relative_clause_node(correlative_ast: dict,
                                 clause_words: list) -> dict:
    """
    Build a *rilata_subfrazo* node from a ki-correlative and its body words.

    Handles multi-level nesting recursively: nested ki-correlatives inside
    *clause_words* are detected and turned into their own rilata_subfrazo
    nodes attached to the appropriate inner noun group.

    The outer correlative's case tells its syntactic role:
      - nominativo (kiu)  → fills inner subjekto if empty
      - akuzativo (kiun)  → fills inner objekto if empty
    """
    # --- nested relative clauses inside the clause body ---
    nested_spans = find_relative_clause_spans(clause_words)
    nested_set = {i for s, e in nested_spans for i in range(s, e)}

    # Parse the main (non-nested) words
    main_words = [w for i, w in enumerate(clause_words) if i not in nested_set]
    if main_words:
        inner = parse_clause(main_words)
    else:
        inner = {
            "tipo": "frazo",
            "subjekto": None, "verbo": None, "objekto": None, "aliaj": []
        }

    # Fill in the outer correlative's own syntactic role
    kazo = correlative_ast.get("kazo", "nominativo")
    if kazo == "nominativo" and inner["subjekto"] is None:
        inner["subjekto"] = {
            "tipo": "vortgrupo", "kerno": correlative_ast, "priskriboj": []
        }
    elif kazo == "akuzativo" and inner["objekto"] is None:
        inner["objekto"] = {
            "tipo": "vortgrupo", "kerno": correlative_ast, "priskriboj": []
        }

    # Recursively build and attach nested rilata_subfrazo nodes
    for n_start, n_end in nested_spans:
        n_corr = clause_words[n_start]
        n_words = clause_words[n_start + 1:n_end]
        nested_node = _build_relative_clause_node(n_corr, n_words)

        # Find antecedent: last content word before n_start that is not
        # itself inside another nested span
        def _inner_head(slot):
            if not slot:
                return None
            if slot.get("tipo") == "vortgrupo":
                return slot.get("kerno")
            return slot

        def _attach(role):
            slot = inner[role]
            if slot.get("tipo") != "vortgrupo":
                inner[role] = {
                    "tipo": "vortgrupo",
                    "kerno": slot,
                    "priskriboj": [nested_node],
                }
            else:
                slot.setdefault("priskriboj", []).append(nested_node)

        attached = False
        for i in range(n_start - 1, -1, -1):
            if i in nested_set:
                continue
            ast = clause_words[i]
            vs = ast.get("vortspeco", "")
            if vs in ("substantivo", "propra_nomo", "pronomo", "nekonata"):
                if ast is _inner_head(inner["subjekto"]):
                    _attach("subjekto")
                    attached = True
                elif ast is _inner_head(inner["objekto"]):
                    _attach("objekto")
                    attached = True
                break
        if not attached:
            inner.setdefault("aliaj", []).append(nested_node)

    return {
        "tipo": "rilata_subfrazo",
        "rilata_pronomo": correlative_ast,
        "subjekto": inner["subjekto"],
        "verbo": inner["verbo"],
        "objekto": inner["objekto"],
        "aliaj": inner.get("aliaj", []),
    }


def _attach_relative_clauses(sentence_ast: dict, word_asts: list,
                               relative_spans: list) -> dict:
    """
    For each relative clause span: build a rilata_subfrazo, attach it to the
    antecedent noun's priskriboj, and strip the clause words from aliaj.
    """
    if not relative_spans:
        return sentence_ast

    def _head(slot):
        # subjekto/objekto can be either a vortgrupo (with 'kerno') or a bare vorto
        if not slot:
            return None
        if slot.get("tipo") == "vortgrupo":
            return slot.get("kerno")
        return slot

    # All indices covered by any relative clause
    relative_indices: set = set()
    for start, end in relative_spans:
        relative_indices.update(range(start, end))

    for start, end in relative_spans:
        correlative_ast = word_asts[start]
        clause_words = word_asts[start + 1:end]
        rilata_node = _build_relative_clause_node(correlative_ast, clause_words)

        # Antecedent = last content word strictly before *start* that is not
        # itself inside a relative clause
        antecedent_role = None
        for i in range(start - 1, -1, -1):
            if i in relative_indices:
                continue
            ast = word_asts[i]
            vs = ast.get("vortspeco", "")
            if vs in ("substantivo", "propra_nomo", "pronomo", "nekonata"):
                if ast is _head(sentence_ast.get("subjekto")):
                    antecedent_role = "subjekto"
                elif ast is _head(sentence_ast.get("objekto")):
                    antecedent_role = "objekto"
                break

        if antecedent_role:
            slot = sentence_ast[antecedent_role]
            # If slot is a bare vorto, wrap it in a vortgrupo so we can attach priskriboj
            if slot.get("tipo") != "vortgrupo":
                sentence_ast[antecedent_role] = {
                    "tipo": "vortgrupo",
                    "kerno": slot,
                    "priskriboj": [rilata_node],
                }
            else:
                slot.setdefault("priskriboj", []).append(rilata_node)
        else:
            sentence_ast["aliaj"].append(rilata_node)

    # Strip relative clause words from aliaj (now inside rilata_subfrazo nodes)
    relative_ids = {id(word_asts[i]) for i in relative_indices}
    sentence_ast["aliaj"] = [
        w for w in sentence_ast["aliaj"]
        if not (isinstance(w, dict) and id(w) in relative_ids)
    ]
    return sentence_ast


# =============================================================================


def parse_subordinate_clauses(sentence_ast: dict, word_asts: list) -> dict:
    """
    Parse subordinate clauses from aliaj[] and create nested frazo nodes.

    Handles:
    - ke-clauses (complement): attach to objekto
    - Adverbial clauses (kiam/se/ĉar): keep in aliaj[] but as frazo
    - Relative clauses are handled separately by _attach_relative_clauses.

    Args:
        sentence_ast: The sentence AST with subject, verb, object, aliaj
        word_asts: List of all word ASTs (for reference)

    Returns:
        Modified sentence_ast with subordinate clauses parsed as nested frazo
    """
    aliaj = sentence_ast.get("aliaj", [])
    if not aliaj:
        return sentence_ast

    new_aliaj = []
    i = 0

    while i < len(aliaj):
        word = aliaj[i]
        radiko = word.get("radiko", "").lower()

        # Check if this is a subordinating conjunction
        if radiko in SUBORDINATING_CONJUNCTIONS:
            clause_type = SUBORDINATING_CONJUNCTIONS[radiko]

            # Relative clauses are handled separately by _attach_relative_clauses.
            if clause_type == "relative":
                new_aliaj.append(word)
                i += 1
                continue

            # Collect words for subordinate clause
            clause_words = []
            depth = 1  # Track nesting depth for nested subordinates
            j = i + 1

            while j < len(aliaj) and depth > 0:
                next_word = aliaj[j]
                next_radiko = next_word.get("radiko", "").lower()

                # Check if we hit another subordinating conjunction (nested)
                if next_radiko in SUBORDINATING_CONJUNCTIONS:
                    depth += 1

                # Check if we hit a verb in conditional mood (marks end of se-clause)
                if clause_type == "conditional" and next_word.get("modo") == "kondicionalo":
                    clause_words.append(next_word)
                    j += 1
                    # se-clause ends after conditional verb
                    break

                # Check if we hit a comma or conjunction (might mark end of clause)
                if next_word.get("vortspeco") == "konjunkcio" and next_radiko in ["kaj", "sed", "aŭ"]:
                    # Coordinate conjunction marks end of subordinate clause
                    break

                clause_words.append(next_word)
                j += 1

            # Parse collected words as a subordinate clause
            if clause_words:
                # Reconstruct sentence text from clause words
                clause_text = " ".join(w.get("plena_vorto", "") for w in clause_words)

                try:
                    # Recursively parse subordinate clause
                    # Use parse_clause() to avoid infinite recursion on same text
                    sub_frazo = parse_clause(clause_words)
                    sub_frazo["clause_type"] = clause_type

                    # Attach based on clause type
                    if clause_type == "complement":
                        # ke-clause becomes the object
                        sentence_ast["objekto"] = sub_frazo
                    else:
                        # Adverbial clauses (temporal, conditional, causal, etc.)
                        # Keep in aliaj[] but as frazo, not individual words
                        new_aliaj.append(sub_frazo)

                    # Skip past all the words we consumed
                    i = j
                    continue

                except Exception as e:
                    # If parsing fails, fall back to keeping individual words
                    new_aliaj.append(word)
                    i += 1
            else:
                # No words collected, keep conjunction
                new_aliaj.append(word)
                i += 1
        else:
            # Not a subordinating conjunction, keep word
            new_aliaj.append(word)
            i += 1

    sentence_ast["aliaj"] = new_aliaj
    return sentence_ast



def _is_pp_governed(word_asts: list, i: int) -> bool:
    """Is word i governed by a PREPOSITION?

    ⚠️ This used to check only the IMMEDIATELY preceding token, so `en la domon`
    — preposition, ARTICLE, accusative noun — looked ungoverned, and `domon`
    became the DIRECT OBJECT of the verb. "The dog ran INTO THE HOUSE" was parsed
    as "the dog ran the house".

    That corrupted `obj_radiko`, which DuckDBRetriever and every reranker read.
    Any preposition + article/adjective + noun was affected, which in Esperanto is
    most prepositional phrases.

    Look back past articles and adjectives — they are inside the phrase.
    """
    for j in range(i - 1, max(i - 5, -1), -1):
        if any(mark in (',', ';', '.', '!', '?')
               for mark in word_asts[j + 1].get('punctuation_before', [])):
            return False
        w = word_asts[j]
        if not isinstance(w, dict):
            return False
        vs = w.get('vortspeco')
        if vs in ('artikolo', 'adjektivo') or _is_determiner_like(w):
            continue
        return vs == 'prepozicio' or w.get('comparison_marker', False)
    return False


def parse_clause(word_asts: list) -> dict:
    """
    Parse a list of word ASTs into a frazo structure (subordinate clause).

    This is similar to the main parse() function but operates on pre-parsed words
    instead of raw text, and doesn't recursively handle subordinates (to avoid infinite recursion).

    Args:
        word_asts: List of word AST dictionaries

    Returns:
        frazo AST dictionary
    """
    # Build basic frazo structure
    frazo = {
        "tipo": "frazo",
        "subjekto": None,
        "verbo": None,
        "objekto": None,
        "aliaj": []
    }

    # Find subject, verb, object using same rules as main parser
    for i, ast in enumerate(word_asts):
        # PP-governance check: if the preceding token is a prepozicio,
        # this noun belongs to a prepositional phrase, NOT to a clause
        # role. Skip it as a subject/object candidate. This kills the
        # fronted-PP misattribution bug (`En Volterra, li skribis…` had
        # been treating Volterra as the subject).
        is_pp_governed = _is_pp_governed(word_asts, i)
        if ast["vortspeco"] == "verbo" and not frazo["verbo"]:
            frazo["verbo"] = ast
            # Check for negation: `ne` immediately before the verb, OR
            # any neni-prefixed correlative (`neniam`, `nenie`, `nenial`,
            # `neniu`, …) immediately before. The previous check only
            # handled `ne` and silently missed `Bach neniam aŭdis…`
            # (true negation in the source). neni-correlatives carry the
            # absolute-negation meaning equivalent to `ne` + verb here.
            if i > 0:
                prev = word_asts[i-1]
                if (prev.get("radiko") == "ne"
                        or (prev.get("vortspeco") == "korelativo"
                            and prev.get("korelativo_prefikso") == "neni")):
                    ast["negita"] = True
        # A DETERMINER IS NOT THE OBJECT.
        #
        #     direktas TIUN manifeston
        #
        # `tiun` is accusative, so it matched here and became the object — while
        # `manifeston`, the actual object, fell through to the generic pass and
        # was labelled `obl`. The guard for this already existed and was applied
        # ONLY TO THE SUBJECT (see the next branch); the object branch never got
        # it. On the live store that is **39,034 rows (3.1%) whose `obj_radiko` is
        # a determiner** — `tiu`, `ĉiu`, `unu` — instead of the noun. Every one of
        # them is a retrieval miss, because DuckDBRetriever filters on obj_radiko.
        elif (_nominal(ast) and ast["vortspeco"] != "numero" or ast["vortspeco"] == "nekonata") and ast["kazo"] == "akuzativo" and not frazo["objekto"] and not is_pp_governed \
                and not (_is_determiner_like(ast) and _heads_a_following_noun(word_asts, i)):
            frazo["objekto"] = {"tipo": "vortgrupo", "kerno": ast, "priskriboj": []}
        elif (_nominal(ast) and ast["vortspeco"] != "numero" or ast["vortspeco"] == "nekonata") and ast["kazo"] == "nominativo" and not frazo["subjekto"] and not is_pp_governed \
                and not (_is_determiner_like(ast) and _heads_a_following_noun(word_asts, i)):
            frazo["subjekto"] = {"tipo": "vortgrupo", "kerno": ast, "priskriboj": []}

    # Associate adjectives with their nouns
    for i, ast in enumerate(word_asts):
        if ast["vortspeco"] == "adjektivo":
            if frazo["objekto"] and ast["kazo"] == frazo["objekto"]["kerno"]["kazo"] and ast["nombro"] == frazo["objekto"]["kerno"]["nombro"]:
                frazo["objekto"]["priskriboj"].append(ast)
            elif frazo["subjekto"] and ast["kazo"] == frazo["subjekto"]["kerno"]["kazo"] and ast["nombro"] == frazo["subjekto"]["kerno"]["nombro"]:
                frazo["subjekto"]["priskriboj"].append(ast)
            else:
                frazo["aliaj"].append(ast)
        elif ast["vortspeco"] == "artikolo":
            # Find noun this article modifies
            for j in range(i + 1, len(word_asts)):
                next_ast = word_asts[j]
                if next_ast["vortspeco"] in ["substantivo", "pronomo"]:
                    if frazo["objekto"] and next_ast == frazo["objekto"]["kerno"]:
                        frazo["objekto"]["artikolo"] = "la"
                        break
                    elif frazo["subjekto"] and next_ast == frazo["subjekto"]["kerno"]:
                        frazo["subjekto"]["artikolo"] = "la"
                        break
                elif next_ast["vortspeco"] != "adjektivo":
                    break

    # Clean up unassociated words
    placed_words = []
    if frazo["verbo"]:
        placed_words.append(frazo["verbo"])
    if frazo["subjekto"]:
        placed_words.append(frazo["subjekto"]["kerno"])
        placed_words.extend(frazo["subjekto"]["priskriboj"])
    if frazo["objekto"]:
        placed_words.append(frazo["objekto"]["kerno"])
        placed_words.extend(frazo["objekto"]["priskriboj"])

    for ast in word_asts:
        if ast["vortspeco"] != 'artikolo' and ast not in placed_words:
            frazo["aliaj"].append(ast)

    return frazo





# ---------------------------------------------------------------------------
# COORDINATION (#827) — 11.5% of LAS, and Bick found it 4x over-represented among
# Esperanto attachment errors, second only to PP attachment.
#
# The STRUCTURE is completely deterministic, and the gold data says so:
#
#     conj:  NOUN<-NOUN 92 · VERB<-VERB 45 · ADJ<-ADJ 18   LIKE coordinates LIKE
#     direction: head BEFORE conj   177/177 = 100%         the FIRST conjunct heads
#     cc:        head AFTER cc      150/153 =  98%         the coordinator attaches RIGHT
#
# So: the second conjunct attaches to the FIRST with `conj`; the coordinator
# attaches to the conjunct that FOLLOWS it with `cc`. No guessing required.
#
# WHAT IS *NOT* DETERMINISTIC IS SCOPE — and Esperanto rescues most of it for free
# in a way English cannot:
#
#     maljunaj viroj kaj virinoj    `maljunaj` is PLURAL -> may scope over BOTH
#     maljuna  viro  kaj virino     `maljuna` is SINGULAR -> scopes over `viro` ONLY
#
# The adjective's number and case AGREE with what it modifies, so agreement
# decides the scope. Our `amod` rule already checks agreement, so this falls out.
# Where agreement does NOT decide (both conjuncts same number and case), the scope
# is genuinely ambiguous — Ficler & Goldberg (2016) found the Berkeley parser
# recovers coordination boundaries at 68.9 F1 while scoring >90 on constituents
# overall, because the two signals that work (conjunct SIMILARITY, and
# substitutability) are SEMANTIC, not syntactic.
# ---------------------------------------------------------------------------

# UD's own priority: coordinate the HIGHEST elements. `Li venis kaj ŝi foriris`
# coordinates the VERBS (venis/foriris), not the pronouns — even though `ŝi` is
# the first content word after `kaj`.
_CONJUNCT_CLASSES = (
    ('verbo',),
    ('substantivo', 'propra_nomo', 'pronomo', 'korelativo'),
    ('adjektivo',),
    ('adverbo',),
)


def _attach_coordination(word_asts: list, i: int, w: dict, verb: int) -> None:
    """`kaj`, `sed`, `aŭ`, `nek` — attach the coordinator and the second conjunct.

    Finds a conjunct PAIR of the same class, one on each side, preferring the
    highest class present on BOTH sides. That is what makes
    `Zamenhof kaj Ludoviko venis` coordinate the NAMES (no verb precedes `kaj`)
    while `Li venis kaj ŝi foriris` coordinates the VERBS.
    """
    n = len(word_asts)

    def _scan(rng):
        out = []
        for j in rng:
            x = word_asts[j - 1]
            if not isinstance(x, dict):
                continue
            if x.get('vortspeco') == 'konjunkcio':
                break                       # stop at the next/previous coordinator
            out.append(x)
        return out

    left = _scan(range(i - 1, max(i - 9, 0), -1))
    right = _scan(range(i + 1, min(i + 9, n) + 1))

    # ── THE ADJACENT PAIR WINS. COORDINATION IS LOCAL. ──────────────────────
    #
    #     lingvaj KAJ kulturaj baroj
    #
    # `kaj` joins `lingvaj` and `kulturaj` — the two words either side of it.
    # But the class-preference loop below ranks NOUNS above ADJECTIVES, so if any
    # noun appeared within nine tokens to the left it would out-rank the adjective
    # standing immediately there, pair it with `baroj`, and coordinate the wrong
    # things entirely.
    #
    # Class preference is the right tie-breaker when the neighbours DISAGREE
    # (`Li venis kaj ŝi foriris` — `venis`/`ŝi` are different classes, so we must
    # search out to the verbs). It is the wrong rule when they AGREE: two words of
    # the SAME class flanking a coordinator are what it coordinates, full stop.
    _ADJACENT = {
        'verbo': ('verbo',),
        'substantivo': ('substantivo', 'propra_nomo', 'pronomo', 'korelativo'),
        'propra_nomo': ('substantivo', 'propra_nomo', 'pronomo', 'korelativo'),
        'pronomo': ('substantivo', 'propra_nomo', 'pronomo', 'korelativo'),
        'korelativo': ('substantivo', 'propra_nomo', 'pronomo', 'korelativo'),
        'adjektivo': ('adjektivo',),
        'adverbo': ('adverbo', 'partiklo'),
        'partiklo': ('partiklo', 'adverbo'),
    }
    l0 = left[0] if left else None
    r0 = right[0] if right else None
    if (isinstance(l0, dict) and isinstance(r0, dict)
            and r0.get('vortspeco') in _ADJACENT.get(l0.get('vortspeco') or '', ())):
        if r0.get('kapo') is None:
            r0['kapo'], r0['rolo'] = l0['id'], 'conj'
        w['kapo'], w['rolo'] = r0['id'], 'cc'
        return

    for cls in _CONJUNCT_CLASSES:
        l = next((x for x in left if x.get('vortspeco') in cls), None)
        r = next((x for x in right if x.get('vortspeco') in cls), None)
        if l is None or r is None:
            continue
        # The FIRST conjunct heads the second (UD, 177/177 in gold).
        #
        # …UNLESS it already has a head. GAPPING got there first: in
        # `Maria gajnis bronzon, Petro arĝenton, kaj Jane oron`, `Jane` is the
        # promoted head of a GAPPED CLAUSE and belongs to the VERB, not to the
        # nearest preceding noun. Overwriting it here re-broke the ellipsis.
        if r.get('kapo') is None:
            r['kapo'], r['rolo'] = l['id'], 'conj'
        # The coordinator attaches to the conjunct that FOLLOWS it (150/153).
        w['kapo'], w['rolo'] = r['id'], 'cc'
        return

    w['kapo'], w['rolo'] = verb, 'cc'       # nothing to coordinate: fall back


# ---------------------------------------------------------------------------
# #822 — THREE SYNTACTIC PROPER-NOUN SIGNALS we documented and never used.
#
# All three are DEDUCTIVE — they follow from the grammar — so unlike
# capitalisation they work SENTENCE-INITIALLY (where a capital proves nothing)
# and on names the corpus has NEVER SEEN (where the capitalisation ratio is
# silent). They replace `mid_sentence_capitalization`, which measured only ~48%
# precision on gold.
# ---------------------------------------------------------------------------

_TITLE_NOUNS = frozenset({
    # PMEG: an unassimilated name is treated as a QUOTATION and a HEAD NOUN
    # carries the case for it — "la urboN New York", "Mi konas sinjoroN
    # Glazunovski". So a bare common noun immediately before a capitalised token
    # LICENSES that token as a name. These are the classifiers that do it.
    'urb', 'land', 'ŝtat', 'vilaĝ', 'river', 'mont', 'insul', 'mar', 'lag',
    'sinjor', 'sinjorin', 'doktor', 'profesor', 'reĝ', 'reĝin', 'prezident',
    'firma', 'kompani', 'organiz', 'lingv', 'libr', 'verk', 'roman', 'film',
    'gazet', 'ĵurnal', 'partio', 'kluba', 'monat', 'tag',
})


# Evidence that rests on CAPITALISATION or on a frequency count. The rules below
# are DEDUCTIVE — they follow from the grammar — so they OUTRANK these and are
# allowed to overwrite them. Deduction before statistics, in that order, always.
_WEAK_EVIDENCE = frozenset({
    'mid_sentence_capitalization', 'preceded_by_la', 'capitalization_ratio',
    'morphology_no_decomposition',
})


def _apply_syntactic_name_signals(word_asts: list) -> None:
    """Two deductive proper-noun signals, in place. (#822)"""
    n = len(word_asts)

    def _content(w):
        return isinstance(w, dict) and w.get('vortspeco') not in (
            'artikolo', None)

    for i, w in enumerate(word_asts):
        if not isinstance(w, dict):
            continue
        pv = w.get('plena_vorto') or ''
        if not pv[:1].isupper() or pv.isupper():
            continue

        # (1) ADVERB-SLOT LICENSING — the twin of the adjective-agreement rule,
        #     and we built one and not the other.
        #
        #     `Jane` = jan + e is an ADVERB form. An adverb CANNOT be a subject.
        #     So a capitalised adverb-form token immediately before a finite verb,
        #     with no other nominative nominal to be the subject, is FILLING the
        #     subject slot — and therefore is not the adverb it looks like.
        #
        #     `Rapide venis li` does NOT fire: `li` is there to be the subject.
        # The word-level pass may already have tagged this as a name on WEAK
        # evidence. We are not changing the ANSWER — we are recording a better
        # REASON, which is what makes per-rule precision measurable and what lets
        # the rule work sentence-initially and on unseen names.
        ev = w.get('propra_nomo_evidence')
        looks_adverbial = (w.get('vortspeco') == 'adverbo'
                           or (pv.lower().endswith(('e', 'en'))
                               and ev in _WEAK_EVIDENCE))
        if looks_adverbial and (ev is None or ev in _WEAK_EVIDENCE):
            nxt = next((word_asts[j] for j in range(i + 1, n)
                        if _content(word_asts[j])), None)
            if isinstance(nxt, dict) and _is_finite_verb(nxt):
                has_other_subject = any(
                    isinstance(x, dict)
                    and x.get('vortspeco') in ('substantivo', 'propra_nomo',
                                               'pronomo', 'korelativo')
                    and x.get('kazo') == 'nominativo'
                    for k, x in enumerate(word_asts) if k != i)
                if not has_other_subject:
                    w['vortspeco'] = 'propra_nomo'
                    w['kategorio'] = 'propranomo'
                    w['propra_nomo_evidence'] = 'adverb_unlicensed'
                    continue

        # (2) HEAD-NOUN APPOSITION (PMEG). A bare common noun immediately before a
        #     capitalised token LICENSES it as a name, and tells us the name is
        #     APPOSED rather than the head:
        #         la urboN New York        `urbo` carries the case; the name does not
        #         Mi konas sinjoroN Glazunovski
        #     This is deductive and holds even sentence-initially.
        prev = word_asts[i - 1] if i > 0 else None
        if (isinstance(prev, dict)
                and prev.get('vortspeco') == 'substantivo'
                and (prev.get('radiko') or '').lower() in _TITLE_NOUNS
                and w.get('propra_nomo_evidence') in _WEAK_EVIDENCE | {None}):
            w['vortspeco'] = 'propra_nomo'
            w['kategorio'] = 'propranomo'
            w['propra_nomo_evidence'] = 'head_noun_apposition'

# ---------------------------------------------------------------------------
# PP ATTACHMENT (#826) — Bick's #1 error class, and the one place the grammar
# genuinely runs out.
#
# `Mi vidis la viron kun teleskopo` — "with the telescope" can attach to SEEING
# or to THE MAN. **No case, no agreement, and no rule in the 16 disambiguates
# it.** The grammar licenses BOTH trees and is CORRECT to. Church & Patil (1982):
# the parse count grows as the Catalan numbers, and you cannot write a rule that
# removes a parse the grammar correctly licenses without also losing the
# sentences that MEAN it.
#
# Bick (LREC 2020), measuring his own Constraint Grammar parser on Esperanto:
# postnominal PP attachment is ~1/4 to 1/3 of ALL his errors, and he concludes
# "ambiguity in this area arises from SEMANTICS rather than morphology".
#
# We were attaching EVERY modifier to the verb. Gold, measured:
#
#     nmod -> head is a NOUN   273        obl -> head is a VERB   73
#     `de`     -> nmod 105 : obl   2      (the genitive. overwhelming.)
#     (no prep)-> nmod 115 : obl   5      (bare nominal after a noun)
#     por/pri/kun/el/pro       -> mostly nmod
#     en / al / per / kiel     -> ~2:1    GENUINELY AMBIGUOUS
#
# So: take the deterministic half, and MARK the rest instead of guessing.
# ---------------------------------------------------------------------------

# Prepositions whose object attaches to a preceding NOUN, not to the verb.
# `de` is the genitive and is the strongest signal in the language (105:2).
_NMOD_PREPOSITIONS = frozenset({
    'de', 'por', 'pri', 'kun', 'el', 'pro', 'inter', 'sen', 'krom', 'laŭ',
})

# ---------------------------------------------------------------------------
# POSSESSIVES — 66 tokens in gold, and we scored 0.0% on every one.
#
# Esperanto builds a possessive REGULARLY: personal pronoun + `-a`.
#
#     mi -> mia      li -> lia      ĝi -> ĝia      ili -> ilia
#
# So `ĝiaj` parses as radiko `ĝi` + adjectival `-a`, agreeing in number and case
# exactly like any adjective. Our parser therefore called it an ADJECTIVE and
# labelled it `amod` — and it was RIGHT about the morphology and WRONG about the
# relation. UD calls a possessive `nmod`: it is a PRONOUN modifying a noun, not a
# property of it. `mia domo` is not a domo that is mia, the way `granda domo` is a
# domo that is granda.
#
# 41 of the 66 were ALREADY ATTACHED TO THE CORRECT HEAD and merely misnamed. This
# is a pure labelling fix, it is decidable from the ROOT alone, and it is free.
_PRONOUN_ROOTS = frozenset({
    'mi', 'vi', 'li', 'ŝi', 'ĝi', 'ni', 'ili', 'si', 'oni', 'ci',
})


# The POSSESSIVE CORRELATIVES — `kies` (whose), `ties`, `ies`, `ĉies`, `nenies`.
# The `-es` column of the correlative table IS the possessive column, and these
# behave exactly like `mia`: they precede their noun and they are `nmod`.
# `... lingvokomunumoj KIES parolantoj ...` — `kies` modifies `parolantoj`.
_POSSESSIVE_CORRELATIVES = frozenset({
    'kies', 'ties', 'ies', 'ĉies', 'nenies',
})


def _is_possessive(w) -> bool:
    """`mia`/`lia`/`ĝia`/`kies`… — anything that possesses the noun after it."""
    if not isinstance(w, dict):
        return False
    if (w.get('radiko') or '').lower() in _POSSESSIVE_CORRELATIVES:
        return True
    return (w.get('vortspeco') == 'adjektivo'
            and (w.get('radiko') or '').lower() in _PRONOUN_ROOTS)

# Prepositions the gold data says are genuinely two-way. These become OR-nodes.
_AMBIGUOUS_PREPOSITIONS = frozenset({'en', 'al', 'per', 'kiel', 'sur', 'sub',
                                     'ĉe', 'post', 'antaŭ', 'tra', 'super'})


def _nearest_noun_head(word_asts: list, i: int, verb_id: int):
    """The nearest preceding NOMINAL that could head this modifier.

    Must sit between the verb and us — a noun BEFORE the verb is the subject and
    is not a candidate for a postnominal modifier.
    """
    for j in range(i - 1, 0, -1):
        w = word_asts[j - 1]
        if not isinstance(w, dict):
            continue
        if w.get('id') == verb_id:
            return None                     # we walked back past the verb
        # SKIP THE DETERMINERS. `_nominal` counts `korelativo` and `numero` as
        # nominals — which they are, in isolation. But in
        #
        #     la anoj de ĈIUJ lingvoj
        #     la provizo de TIU ŝanco
        #
        # `ĉiuj`/`tiu` are DETERMINERS of the very word we are attaching. Stopping
        # on them made `lingvoj --nmod--> ĉiuj` (a noun modifying its own
        # determiner) instead of `lingvoj --nmod--> anoj`. The head we want is the
        # noun OUTSIDE this phrase, so walk past the whole determiner+adjective
        # run and land on a real substantive. 10 `de` phrases died on `ĉiuj`/`tiu`
        # alone.
        if w.get('vortspeco') in ('artikolo', 'adjektivo', 'prepozicio',
                                  'korelativo', 'numero'):
            continue
        if _nominal(w):
            return w.get('id')
        return None
    return None


def _attach_pp(word_asts: list, w: dict, i: int, gov, verb: int) -> None:
    """Attach a nominal that has no role yet: to a NOUN (`nmod`) or the VERB (`obl`).

    Deterministic where Esperanto decides it. An OR-node where it does not.
    """
    prep = (gov.get('radiko') or '').lower() if isinstance(gov, dict) else None
    noun = _nearest_noun_head(word_asts, i, verb)

    # (0) A NUMERAL PRECEDES ITS NOUN — `la TRI hundoj`. `_nearest_noun_head`
    #     searches BACKWARD (a PP follows what it modifies), so for a numeral it
    #     found nothing and fell through to "attach to the verb", giving
    #     `tri --nmod--> kuras`. Look FORWARD instead, and the relation is
    #     `nummod`, not `nmod`. 0/15 in gold before this.
    if w.get('vortspeco') in ('numero', 'numeralo'):
        for j in range(i + 1, min(i + 4, len(word_asts) + 1)):
            c = word_asts[j - 1]
            if _nominal(c):
                w['kapo'], w['rolo'] = c.get('id'), 'nummod'
                return
        w['kapo'], w['rolo'] = noun or verb, 'nummod'
        return

    # (0b) A RELATIVE PRONOUN AFTER A PREPOSITION belongs to ITS OWN clause:
    #      `la lando, en KIU mi naskiĝis` — `en kiu` is an adjunct of `naskiĝis`,
    #      not a modifier of `lando`. Searching backward for a noun found the
    #      antecedent, which is outside the clause the pronoun opens.
    if prep and verb and _is_ki_correlative(w):
        w['kapo'], w['rolo'] = verb, 'obl'
        return

    # (1) THE ACCUSATIVE OF DIRECTION. `en la domoN` = INTO the house — motion,
    #     therefore the VERB. This is a hard, morphological signal that English
    #     simply does not have, and it is free.
    if prep and w.get('kazo') == 'akuzativo':
        w['kapo'], w['rolo'] = verb, 'obl'
        return

    # (2) No candidate noun -> it can only be the verb.
    if noun is None:
        w['kapo'], w['rolo'] = verb, 'obl' if prep else 'nmod'
        return

    # (3) THE GENITIVE and its friends. `de` is 105:2 in gold — the strongest
    #     attachment signal in the language.
    if prep in _NMOD_PREPOSITIONS:
        w['kapo'], w['rolo'] = noun, 'nmod'
        return

    # (4) A BARE nominal following a noun (no preposition at all) — apposition /
    #     measure / genitive-like. 115:5 in gold.
    if prep is None:
        w['kapo'], w['rolo'] = noun, 'nmod'
        return

    # (5) THE RESIDUE. `en`, `al`, `per`, `kiel` run ~2:1 in gold — the grammar
    #     licenses BOTH and nothing deterministic separates them. We take the
    #     majority (the noun) and RECORD that a choice was made, with both
    #     options, so #834's ranker can collapse it and we can COUNT how often we
    #     had to guess. Guessing silently is what we are trying to stop doing.
    w['kapo'], w['rolo'] = noun, 'nmod'
    w['alligo_opcioj'] = [{'kapo': noun, 'rolo': 'nmod', 'fonto': None}]
    # A verbless fragment ("Ludgerus en Rheine-Elte") has no verb for the
    # `obl` alternative to point at — `verb` is 0 (this codebase's "no such
    # token" sentinel), and `{'kapo': 0, 'rolo': 'obl'}` is not a valid edge:
    # head_id 0 means ROOT, which requires relation 'root'. Recording it
    # anyway made syntax_graph's edge validator raise on compact_ast() for
    # every such fragment (4.24% of a 5,000-sentence store sample). With no
    # verb, the ambiguity is moot: `noun` is the only real candidate, so
    # attach deterministically and don't claim a choice was made.
    if verb:
        w['alligo_ambigua'] = True
        w['alligo_opcioj'].append({'kapo': verb, 'rolo': 'obl', 'fonto': None})

# ---------------------------------------------------------------------------
# ATTACHMENT — every token gets a HEAD and a ROLE. `aliaj` stops being a bucket.
#
# The AST modelled `subjekto`, `verbo`, `objekto` and dumped EVERYTHING ELSE into
# `aliaj`: a flat list, no heads, no roles. Worse, some tokens were absorbed and
# never emitted at all — `la` was folded into the `vortgrupo` as an attribute and
# simply vanished. 13 tokens in, 10 in the AST.
#
# MEASURED COST, on UD gold (share of LAS / our recall):
#     det   (`la` -> its noun)          9.1%  ->  0.0%
#     cc    (coordinator)               5.3%  ->  0.0%
#     mark  (subordinator ke/ĉar)       3.1%  ->  0.0%
#     aux+cop (`estas`)                 2.7%  ->  0.0%
#     advmod (adverb -> verb)           7.5%  ->  3.3%
#                                      ~20%   of LAS scored ZERO
#
# We were not attaching these WRONGLY. We were not emitting them.
#
# After this pass the AST IS a dependency tree, and klareco/conllu.py becomes a
# pure serializer. It used to RECONSTRUCT attachments at emit time, which meant
# the tree and the emitted dependencies could disagree and nothing would catch it.
# ---------------------------------------------------------------------------

# UD attaches the ADPOSITION to the noun it governs, not the other way round.
_CASE_ROLE = 'case'


def _adverbial_correlative(w) -> bool:
    return (isinstance(w, dict) and w.get('vortspeco') == 'korelativo'
            and w.get('korelativo_sufikso') in ('e', 'am', 'al', 'el'))


def _nominal(w) -> bool:
    return (isinstance(w, dict)
            and w.get('vortspeco') in ('substantivo', 'propra_nomo', 'pronomo',
                                       'korelativo', 'numero')
            and not _adverbial_correlative(w))


def attach_all(word_asts: list, clauses: list) -> None:
    """Give EVERY token a `kapo` (head id) and a `rolo` (relation). In place.

    Heads are 1-based surface positions; 0 means ROOT. Deterministic throughout —
    the ONE genuinely ambiguous decision (where a prepositional phrase attaches:
    to the verb, or to a preceding noun?) is marked, not guessed. See #826.
    """
    for i, w in enumerate(word_asts, start=1):
        if isinstance(w, dict):
            w['id'] = i

    def _id(node):
        if not isinstance(node, dict):
            return None
        k = node.get('kerno', node)
        return k.get('id') if isinstance(k, dict) else None

    def _set(node, kapo, rolo):
        k = node.get('kerno', node) if isinstance(node, dict) else None
        if isinstance(k, dict) and k.get('kapo') is None:
            k['kapo'], k['rolo'] = kapo, rolo

    # ---- 1. clause skeleton: verbs, subjects, objects --------------------
    main_verb = None
    for c in clauses:
        vid = _id(c.get('verbo'))
        if vid is None:
            continue
        if main_verb is None and c.get('rolo') == 'ĉefa':
            main_verb = vid
    if main_verb is None:
        main_verb = next((_id(c.get('verbo')) for c in clauses
                          if _id(c.get('verbo'))), None)

    # ---- 0a. A CORRELATIVE BEFORE AN AGREEING NOUN IS A DETERMINER --------
    #
    #     direktas TIUN manifeston al ĈIUJ registaroj
    #
    # `tiun` and `ĉiuj` are DETERMINERS. We were treating them as nominals in
    # their own right, and the damage fanned out in every direction:
    #
    #     tiun   -> became the OBJECT of `direktas`   (stealing the slot)
    #     al     -> attached to `ĉiuj`, not `registaroj`
    #     ĉiuj   -> attached to `manifeston`
    #
    # One bug, four broken relations (`det` 57, `case` 22, plus knock-ons in
    # `nmod` and `conj`). And Esperanto hands us the answer for free: a determiner
    # AGREES with its noun in CASE and NUMBER. `tiun manifeston` — both accusative
    # singular. `ĉiuj registaroj` — both nominative plural. Agreement is a hard
    # morphological signal, not a heuristic, and English does not have it.
    #
    # Runs FIRST so the later passes (which skip a token whose `kapo` is set)
    # cannot claim these as objects or subjects.
    for i, w in enumerate(word_asts, start=1):
        if not isinstance(w, dict) or w.get('kapo') is not None:
            continue
        if w.get('vortspeco') not in ('korelativo', 'numero'):
            continue
        if w.get('vortspeco') == 'korelativo' and not _is_determiner_like(w):
            continue
        for j in range(i + 1, min(i + 4, len(word_asts) + 1)):
            c = word_asts[j - 1]
            if not isinstance(c, dict):
                break
            if c.get('vortspeco') in ('artikolo', 'adjektivo'):
                continue                     # `ĉiuj GRANDAJ registaroj`
            # The focus particle `ajn` may intervene between a correlative
            # determiner and its noun (`iu ajn etna lingvo`).  It carries no
            # agreement of its own; skipping it preserves the same hard
            # case/number test used for an uninterrupted determiner phrase.
            if (c.get('vortspeco') == 'partiklo'
                    and (c.get('radiko') or '').lower() == 'ajn'):
                continue
            if c.get('vortspeco') not in ('substantivo', 'propra_nomo'):
                break                        # not a noun -> it stands alone
            # AGREEMENT is the test. A numeral does not inflect, so it is exempt.
            agrees = (w.get('vortspeco') == 'numero'
                      or (w.get('kazo') == c.get('kazo')
                          and w.get('nombro') == c.get('nombro')))
            if agrees:
                w['kapo'] = c.get('id')
                w['rolo'] = ('nummod' if w.get('vortspeco') == 'numero' else 'det')
            break

    # ---- 0b. AN ADJECTIVE BELONGS TO THE NOUN IT AGREES WITH --------------
    #
    #     Ni, anoj de la TUTMONDA movado, ...
    #
    # `tutmonda` modifies `movado` — both nominative singular. We attached it to
    # `Ni`, the clause SUBJECT, several words away, because the clause skeleton
    # sweeps `priskriboj` onto their noun-group's kerno and sets `kapo` first, and
    # every later pass skips a token whose `kapo` is already set. Whoever writes
    # first wins, and the pass that wrote first did not know the answer.
    #
    # This is the THIRD time that ordering has bitten (possessives -> `Kiam`;
    # determiners -> stealing the object slot). The rule is now explicit: any
    # attachment Esperanto decides by AGREEMENT is settled BEFORE the frame passes
    # run, because agreement is a fact and the frame is an inference.
    #
    # 57 `amod` errors, all "right label, wrong noun".
    for i, w in enumerate(word_asts, start=1):
        if not isinstance(w, dict) or w.get('kapo') is not None:
            continue
        if w.get('vortspeco') != 'adjektivo' or _is_possessive(w):
            continue
        if not w.get('kazo'):
            continue
        # …but NOT an adjective that is a CONJUNCT. In
        #
        #     La domo estas granda kaj BELA.
        #
        # `bela` agrees with `domo` (nominative singular) and this pass would
        # happily call it an `amod` of it — but it is a conjunct of `granda`, and
        # coordination must have it. Agreement is necessary for `amod`, not
        # sufficient: a coordinator standing immediately to the left outranks it.
        prev = word_asts[i - 2] if i >= 2 else None
        if isinstance(prev, dict) and (prev.get('radiko') or '').lower() in _COORDINATORS:
            continue
        # Look RIGHT first (`granda domo`), then LEFT (`la domo, granda kaj bela`).
        # The first nominal that agrees in CASE and NUMBER wins.
        for j in (list(range(i + 1, min(i + 5, len(word_asts) + 1)))
                  + list(range(i - 1, max(i - 5, 0), -1))):
            c = word_asts[j - 1]
            if not isinstance(c, dict):
                continue
            if c.get('vortspeco') not in ('substantivo', 'propra_nomo'):
                continue
            if (c.get('kazo') == w.get('kazo')
                    and c.get('nombro') == w.get('nombro')):
                w['kapo'], w['rolo'] = c.get('id'), 'amod'
                break

    # ---- 0. POSSESSIVES CLAIM THEIR NOUN FIRST ---------------------------
    #
    # A possessive in Esperanto ALWAYS PRECEDES its noun — `mia domo`, `lia
    # patro`, `ĝiaj parolantoj`. It never follows. So its head is not something to
    # search for in both directions; it is the next nominal to the right, full
    # stop. That is a fact about the language, not a heuristic.
    #
    # This must run BEFORE the clause skeleton, because that pass sweeps
    # `priskriboj` onto their noun-group's kerno and CLAIMS the possessive
    # (`kapo` is set, so every later pass skips it). That is how `mia` in
    # `... pri mia lingvo gepatra ...` ended up headed by `Kiam` — a token in a
    # different clause entirely. Whoever sets `kapo` first wins, so the pass that
    # actually knows the answer must go first.
    for i, w in enumerate(word_asts, start=1):
        if not _is_possessive(w) or w.get('kapo') is not None:
            continue
        for j in range(i + 1, min(i + 5, len(word_asts) + 1)):
            c = word_asts[j - 1]
            if not isinstance(c, dict):
                continue
            if c.get('punctuation_before'):
                break
            if c.get('vortspeco') == 'adjektivo':
                continue                     # `mia GRANDA domo`
            if _nominal(c):
                w['kapo'], w['rolo'] = c.get('id'), 'nmod'
            break

    # ---- APPOSITION ------------------------------------------------------
    # A second nominal can rename the first one: `Ni, anoj ...`,
    # `lingvo Esperanto`, and `Parizo, la ĉefurbo ...`. These are not
    # genitive modifiers. The signal is structural: the second noun phrase
    # starts after a comma, or an immediately following proper noun renames a
    # nominal. Require case/number agreement when both are available and
    # never cross a coordinator or a preposition.
    for i, w in enumerate(word_asts, start=1):
        if not isinstance(w, dict) or w.get('kapo') is not None:
            continue
        if w.get('vortspeco') not in ('substantivo', 'propra_nomo'):
            continue

        # Find the beginning of the noun phrase headed by w. Articles and
        # agreeing adjectives may precede the head (`la ĉefurbo`).
        start = i
        j = i - 1
        while j >= 1:
            prev = word_asts[j - 1]
            if not isinstance(prev, dict):
                break
            if prev.get('vortspeco') in ('artikolo', 'adjektivo'):
                start = j
                j -= 1
                continue
            break
        phrase_start = word_asts[start - 1]
        comma_signal = bool(phrase_start.get('punctuation_before')
                            and ',' in phrase_start['punctuation_before'])
        prev_nominal = None
        for k in range(start - 1, 0, -1):
            candidate = word_asts[k - 1]
            if not isinstance(candidate, dict):
                continue
            if candidate.get('vortspeco') == 'interpunkcio':
                continue
            if _nominal(candidate):
                prev_nominal = candidate
            break

        # Without punctuation, require a proper-noun rename (`lingvo
        # Esperanto`) so ordinary noun-noun sequences remain untouched.
        adjacent_name_signal = (
            not phrase_start.get('punctuation_before')
            and not comma_signal and w.get('vortspeco') == 'propra_nomo'
            and prev_nominal is not None
            and not any(isinstance(x, dict) and
                        (x.get('radiko') or '').lower() in _COORDINATORS
                        for x in word_asts[start - 1:i - 1]))
        # A comma-delimited apposition is safest when it renames a pronoun
        # (`Ni, anoj`) or starts an explicit noun phrase (`Parizo, la
        # ĉefurbo`). Bare address fragments such as `HOMARO, Chemin 20,
        # Lausanne` are not licensed by this local signal and remain nmod.
        comma_appos_signal = (
            comma_signal and prev_nominal is not None
            and (prev_nominal.get('vortspeco') == 'pronomo'
                 or (start < i and
                     word_asts[start - 1].get('vortspeco') == 'artikolo')))
        if not comma_appos_signal and not adjacent_name_signal:
            continue
        if prev_nominal is None:
            continue
        if any(isinstance(x, dict) and x.get('vortspeco') == 'prepozicio'
               for x in word_asts[start - 1:i - 1]):
            continue
        if (prev_nominal.get('kazo') and w.get('kazo')
                and prev_nominal.get('kazo') != w.get('kazo')):
            continue
        if (not comma_signal and prev_nominal.get('nombro') and w.get('nombro')
                and prev_nominal.get('nombro') != w.get('nombro')):
            continue
        # Guard against creating a cycle: if `prev_nominal`'s existing
        # ancestor chain already leads back to `w`, attaching `w` under
        # `prev_nominal` would close a loop (klareco#927). Walk the chain
        # the same way `syntax_rules.attach()` does before committing.
        ancestor_id = prev_nominal.get('id')
        cycle = False
        seen_ids = set()
        while ancestor_id:
            if ancestor_id == w['id'] or ancestor_id in seen_ids:
                cycle = True
                break
            seen_ids.add(ancestor_id)
            ancestor = word_asts[ancestor_id - 1] if 0 < ancestor_id <= len(word_asts) else None
            ancestor_id = ancestor.get('kapo') if isinstance(ancestor, dict) else None
        if cycle:
            continue
        w['kapo'], w['rolo'] = prev_nominal.get('id'), 'appos'

    # ---- THE COPULA ------------------------------------------------------
    # `Esperanto estas lingvo` — UD makes the PREDICATE (`lingvo`) the ROOT and
    # `estas` a `cop` CHILD of it. We were making `estas` the root, which is not
    # merely a label difference: it drags `root` accuracy down, mis-attaches the
    # subject, and scores 0.0% on `aux`+`cop` (2.7% of LAS).
    #
    # Esperanto has no auxiliary verb class — `esti` is an ordinary verb — so this
    # is a genuine SCHEME difference and we adopt UD's view for comparability,
    # while `MISC` keeps our native analysis.
    predikato_of: dict[int, int] = {}       # clause verb id -> predicate id
    kopulo_rolo: dict[int, str] = {}        # clause verb id -> 'cop' | 'aux'
    for c in clauses:
        vid = _id(c.get('verbo'))
        v = c.get('verbo')
        vk = v.get('kerno', v) if isinstance(v, dict) else None
        if vid is None or not isinstance(vk, dict):
            continue
        if (vk.get('radiko') or '').lower() != 'est':
            continue
        subj_id = _id(c.get('subjekto'))

        # The predicate: a NOMINATIVE nominal or adjective that is not the subject.
        #
        # It may hide in TWO places. `La domo estas granda` — `granda` AGREES with
        # `domo` (both nominative singular), so the agreement pass files it as a
        # priskribo (attributive adjective) of the subject. But it is not
        # attributive, it is PREDICATIVE: it comes AFTER the copula.
        #
        # POSITION is what separates them, and nothing else can:
        #     la GRANDA domo estas bela     `granda` precedes the noun -> attributive
        #     la domo estas GRANDA          `granda` follows the verb  -> predicative
        candidates = list(c.get('aliaj') or [])
        subj_grp = c.get('subjekto')
        if isinstance(subj_grp, dict):
            candidates += [d for d in (subj_grp.get('priskriboj') or [])
                           if isinstance(d, dict) and (d.get('id') or 0) > vid]

        # Agreement has already attached attributive adjectives. Follow that
        # head inside this clause: in `estas granda konstruaĵo`, the predicate
        # is the noun phrase, not `granda`. A PP noun cannot take its place.
        attributive_ids = set()
        for candidate in list(candidates):
            if not isinstance(candidate, dict):
                continue
            if candidate.get('rolo') != 'amod' and not _is_possessive(candidate):
                continue
            if candidate.get('participo_voĉo'):
                continue  # A periphrastic verb retains its participial head.
            head_id = candidate.get('kapo')
            candidate_id = candidate.get('id')
            if not head_id or head_id <= max(vid, candidate_id) or head_id == subj_id:
                continue
            # The legacy segmenter splits coordinated adjectives at `kaj/aŭ`.
            # Permit that phrase continuation, but never cross another nominal,
            # preposition, or predicate to borrow its head.
            between = word_asts[candidate_id:head_id - 1]
            if any(w.get('vortspeco') not in ('adjektivo', 'adverbo', 'artikolo')
                   and (w.get('radiko') or '').lower() not in _COORDINATORS
                   for w in between):
                continue
            head = word_asts[head_id - 1]
            if (head.get('vortspeco') in ('substantivo', 'propra_nomo')
                    and head.get('kazo') == 'nominativo'
                    and not _is_pp_governed(word_asts, head_id - 1)):
                candidates.append(head)
                attributive_ids.add(candidate.get('id'))

        # RANK the candidates; do not take the first one that type-checks.
        #
        # `Ĉiu etna lingvo estas ligita al difinita kulturo.`
        #
        # The old code walked `aliaj` and took the first nominative nominal, which
        # was `kulturo` — THE OBJECT OF THE PREPOSITION `al`. A noun inside a
        # prepositional phrase cannot be a predicate; it is already spoken for.
        # That one mistake made `estas` a `cop` of `kulturo`, put the head of the
        # clause inside a PP, and scored 0.0% on `aux`.
        #
        # Two rules fix it, and both are deterministic:
        #   (a) a PP-governed noun is NEVER the predicate — it has a governor
        #   (b) a PARTICIPLE beats a plain nominal. `estas ligita` is a periphrastic
        #       verb form: the participle carries the predication, `esti` is
        #       auxiliary to it. Esperanto marks this morphologically (-ant-/-int-/
        #       -ont-/-at-/-it-/-ot-), so it is free to detect.
        best = None                          # (rank, id, is_participle)
        for x in candidates:
            if not isinstance(x, dict) or x.get('id') in (None, subj_id):
                continue
            if x['id'] in attributive_ids:
                continue
            if x.get('vortspeco') not in ('substantivo', 'propra_nomo',
                                          'adjektivo'):
                continue
            if x.get('kazo') != 'nominativo':
                continue
            xid = x['id']
            if xid <= vid:                   # a predicate FOLLOWS its copula
                continue
            if _is_pp_governed(word_asts, xid - 1):
                continue                     # (a) already governed by a preposition
            is_part = bool(x.get('participo_voĉo'))
            rank = (0 if is_part else 1, xid)   # (b) participle first, then leftmost
            if best is None or rank < best[0]:
                best = (rank, x, is_part)

        if best is not None:
            _, x, is_part = best
            predikato_of[vid] = x['id']
            # UD splits the label by what the predicate IS: a periphrastic verb
            # form takes `aux`, a nominal/adjectival predicate takes `cop`.
            kopulo_rolo[vid] = 'aux' if is_part else 'cop'
            # it is the PREDICATE, not a modifier of the subject
            x['kapo'], x['rolo'] = None, None

    def _subordinate_rel(c, word_asts) -> str:
        """A subordinate clause is not one relation — it is three.

        UD splits by WHAT KIND of subordinator opens it, and `ke` is the odd one:

            mi scias KE li venis     -> ccomp   a clausal OBJECT (29 in gold)
            mi foriris ĈAR li venis  -> advcl   an adverbial modifier (41)

        We were calling both `advcl` and scoring 0% on ccomp. `ke` is the single
        complementiser in Esperanto — it introduces the content of saying,
        knowing, believing — so this is a one-word distinction, not a lexicon.
        """
        rolo = c.get('rolo')
        if rolo == 'kunordigita':
            return 'conj'
        if rolo == 'rilativa':
            return 'acl'
        if rolo == 'subordigita':
            span = c.get('_span') or []
            if span:
                w = word_asts[span[0]]
                if isinstance(w, dict) and (w.get('radiko') or '').lower() == 'ke':
                    return 'ccomp'
            return 'advcl'
        return 'parataxis'

    # ---- WHERE DOES A SUBORDINATE CLAUSE HANG? ---------------------------
    # A RELATIVE clause modifies a NOUN, not the main verb:
    #
    #     ... el tiuj, kiuj studas fremdan lingvon, ...
    #                  ^^^^^^^^^^^^^^^^^^^^^^^^^^
    #     gold: studas --acl--> tiuj      (the ANTECEDENT)
    #     ours: studas --root-->          (a second sentence root!)
    #
    # The antecedent is the nearest nominal BEFORE the clause opener. That is
    # deterministic and needs no lexical knowledge.
    def _governor(c) -> tuple[int, str] | None:
        span = c.get('_span') or []
        if not span or c.get('rolo') != 'rilativa':
            return None
        start = span[0]                     # position of the `kiu`
        opener = word_asts[start]
        import unicodedata
        def quote(mark):
            return mark in ('\"', "'") or unicodedata.category(mark) in ('Pi', 'Pf')
        if (any(quote(mark) for mark in opener.get('punctuation_before', []))
                and any(quote(mark) for mark in opener.get('punctuation_after', []))):
            return None

        member_ids = {word_asts[i]['id'] for i in span}
        for j in range(start - 1, -1, -1):
            if any(mark in ('.', '!', '?', ';')
                   for mark in word_asts[j + 1].get('punctuation_before', [])):
                break
            w = word_asts[j]
            # A modifier whose head lies inside this clause cannot also be
            # its antecedent: that would make the clause depend on itself.
            ancestor = w.get('kapo')
            visited = set()
            while ancestor and ancestor not in visited and ancestor not in member_ids:
                visited.add(ancestor)
                ancestor = word_asts[ancestor - 1].get('kapo')
            if ancestor in member_ids:
                continue
            if not isinstance(w, dict):
                continue
            # klareco#929: a KI-PREFIX adverbial correlative ('kiel'/'kiam'/
            # 'kie'/'kiom'/'kial') can never be a relative clause's own
            # antecedent — it's the OPENER of a different subordinate
            # clause, not a nominal target. Excluding it here (rather than
            # relying on the ancestor-walk above) matters because that walk
            # only sees a candidate's CURRENT `kapo`: a ki-correlative's own
            # head is often not yet assigned at this point in attach_all, so
            # the walk can't detect that it will later chain back into this
            # very clause and close a cycle (reproduced on live corpus
            # text, 2/3000 sampled sentences — a different, unrelated cause
            # from the apposition-rule cycle #927 fixed). Deliberately NOT
            # excluded: a TI-prefix adverbial correlative ('tiel'/'tiam'/
            # 'tie'/...) — Esperanto's "tiel X, kiel Y" correlative pairing
            # legitimately attaches a kiel-clause's `advcl:relcl` to `tiel`
            # as its antecedent (Prago sentence 68 is gold for exactly
            # this), so only the ki-prefix half of the pair is barred.
            if (w.get('vortspeco') in ('substantivo', 'propra_nomo', 'pronomo',
                                      'korelativo')
                    and not (_adverbial_correlative(w)
                             and w.get('korelativo_prefikso') == 'ki')):
                # Prago labels relative clauses plain `acl`, not `acl:relcl`.
                return (j + 1, 'acl')
        return None

    def clause_parent(c):
        span = c.get('_span') or []
        if span and word_asts[span[0]].get('radiko') == 'ke':
            previous = [w for w in word_asts[:span[0]] if _is_finite_verb(w)]
            if previous and not any(mark in ('.', ';', '!', '?')
                                    for w in word_asts[previous[-1]['id']:span[0] + 1]
                                    for mark in w.get('punctuation_before', [])):
                return predikato_of.get(previous[-1]['id'], previous[-1]['id'])
        if span and c.get('rolo') == 'kunordigita':
            previous = [w for w in word_asts[:span[0]] if _is_finite_verb(w)]
            # Coordination inside a fronted subordinate clause remains there;
            # its containing main predicate has not occurred yet.
            if previous and main_verb and previous[-1]['id'] < main_verb:
                return predikato_of.get(previous[-1]['id'], previous[-1]['id'])
        return predikato_of.get(main_verb, main_verb) or 0

    clause_of: dict[int, int] = {}          # token id -> its clause's verb id
    for c in clauses:
        vid = _id(c.get('verbo'))
        if vid is None:
            continue
        gov = _governor(c)                  # relative clause -> its ANTECEDENT
        pred = predikato_of.get(vid)
        if pred is not None:
            # the PREDICATE heads the clause; `estas` becomes its `cop`.
            if vid == main_verb:
                word_asts[pred - 1]['kapo'], word_asts[pred - 1]['rolo'] = 0, 'root'
            elif gov:
                word_asts[pred - 1]['kapo'], word_asts[pred - 1]['rolo'] = gov
            else:
                word_asts[pred - 1]['kapo'] = clause_parent(c)
                word_asts[pred - 1]['rolo'] = {
                    'kunordigita': 'conj', 'subordigita': 'advcl',
                    'rilativa': 'acl'}.get(c.get('rolo'), 'parataxis')
            _set(c['verbo'], pred, kopulo_rolo.get(vid, 'cop'))
            for slot, rolo in (('subjekto', 'nsubj'), ('objekto', 'obj')):
                if _id(c.get(slot)) is not None:
                    _set(c[slot], pred, rolo)
            for x in (c.get('aliaj') or []):
                if isinstance(x, dict) and x.get('id'):
                    clause_of[x['id']] = pred
            continue

        if vid == main_verb:
            _set(c['verbo'], 0, 'root')
        elif gov:
            _set(c['verbo'], gov[0], gov[1])     # relative -> its ANTECEDENT noun
        else:
            _set(c['verbo'], clause_parent(c),
                 _subordinate_rel(c, word_asts))

        for slot, rolo in (('subjekto', 'nsubj'), ('objekto', 'obj')):
            grp = c.get(slot)
            if not isinstance(grp, dict):
                continue
            nid = _id(grp)
            if nid is not None:
                _set(grp, vid, rolo)
                # the article and adjectives of this noun phrase
                if grp.get('artikolo'):
                    pass                    # handled in pass 2 (the token itself)
                for d in (grp.get('priskriboj') or []):
                    if isinstance(d, dict):
                        d.setdefault('kapo', nid)
                        d.setdefault('rolo',
                                     'det' if d.get('vortspeco') == 'artikolo'
                                     else 'nmod' if _is_possessive(d)
                                     else 'amod')
        for x in (c.get('aliaj') or []):
            if isinstance(x, dict) and x.get('id'):
                clause_of[x['id']] = vid

    # ---- 1b. ELLIPSIS / GAPPING (#829) -----------------------------------
    #
    #     Maria gajnis bronzon, Petro arĝenton, kaj Jane oron.
    #     (Mary won bronze, Peter [won] silver, and Jane [won] gold.)
    #
    # TWO OF THOSE CLAUSES HAVE NO VERB. `segment_clauses` finds one clause, and
    # `Petro`, `arĝenton`, `Jane`, `oron` were left floating as `nmod`.
    #
    # Esperanto tells us the gap is there, and it does so MORPHOLOGICALLY: an
    # ACCUSATIVE needs a verb to govern it. So a NOMINATIVE nominal immediately
    # followed by an ACCUSATIVE one, with NO verb between them, is a clause whose
    # predicate has been elided. English has no such signal — it has to guess.
    #
    # UD's structure (verified against eo_cairo sent_id=9):
    #     Petro    -> conj   of the VERB      the promoted head of the gapped clause
    #     arĝenton -> orphan of Petro         the stranded argument
    #
    # Schuster, Nivre & Manning (2018) found reconstruction works well "when the
    # parser correctly predicts the EXISTENCE of a gap" — detection is the
    # bottleneck. Here the accusative detects it for free.
    n = len(word_asts)
    if main_verb:
        i = 0
        while i < n:
            w = word_asts[i]
            if not (isinstance(w, dict) and w.get('kapo') is None
                    and _nominal(w) and w.get('kazo') == 'nominativo'):
                i += 1
                continue
            j = i + 1
            while (j < n and isinstance(word_asts[j], dict)
                   and word_asts[j].get('vortspeco') in ('artikolo', 'adjektivo')):
                j += 1
            if (j < n and isinstance(word_asts[j], dict)
                    and _nominal(word_asts[j])
                    and word_asts[j].get('kazo') == 'akuzativo'
                    and word_asts[j].get('kapo') is None):
                w['kapo'], w['rolo'] = main_verb, 'conj'
                w['elipsa'] = True              # its predicate is elided
                word_asts[j]['kapo'] = w['id']
                word_asts[j]['rolo'] = 'orphan'
                i = j + 1
                continue
            i += 1

    # ---- 1c. INFINITIVES HEAD CLAUSES TOO --------------------------------
    #
    # `_is_finite_verb` requires a TENSE, and an infinitive has none — so an
    # infinitive could never head a clause and every one of them fell through to
    # the generic pass as `dep`. Gold has 70 of them and we scored 4%.
    #
    # An infinitive is a non-finite CLAUSE, and UD's label depends on WHAT
    # GOVERNS it. All four cases are decidable from the surface, deterministically:
    #
    #     mi volas LERNI            -> xcomp  (complement of a verb)     19 in gold
    #     la taskon LERNI           -> acl    (modifies a NOUN)           9
    #     venis por LERNI           -> advcl  (purpose: preposition+inf)  8
    #     voli kaj POVI             -> conj   (coordinated infinitive)   19
    #
    # The rule reads LEFTWARD to the nearest thing that can govern it. Note `por`
    # + infinitive: the preposition is the giveaway for a purpose clause, and
    # Esperanto marks it overtly.
    _INF_PREPS = {'por', 'anstataŭ', 'krom', 'sen', 'antaŭ', 'post'}

    def _is_infinitive(w) -> bool:
        return (isinstance(w, dict) and w.get('vortspeco') == 'verbo'
                and w.get('modo') == 'infinitivo')

    for i, w in enumerate(word_asts, start=1):
        if not _is_infinitive(w) or w.get('kapo') is not None:
            continue
        verb = clause_of.get(i, main_verb) or 0

        # walk LEFT past the infinitive's own modifiers to whatever governs it
        gov_id, gov_rel = None, None
        for j in range(i - 1, 0, -1):
            x = word_asts[j - 1]
            if not isinstance(x, dict):
                continue
            xr = (x.get('radiko') or '').lower()
            xvs = x.get('vortspeco')

            if xvs == 'prepozicio' and xr in _INF_PREPS:
                # `por lerni` — a PURPOSE clause. The preposition is its `mark`.
                gov_id, gov_rel = verb, 'advcl'
                if x.get('kapo') is None:
                    x['kapo'], x['rolo'] = i, 'mark'
                break
            if xr in _COORDINATORS:
                # `voli kaj povi` — coordinated with the nearest earlier infinitive
                for k in range(j - 1, 0, -1):
                    if _is_infinitive(word_asts[k - 1]):
                        gov_id, gov_rel = k, 'conj'
                        break
                if gov_id:
                    if x.get('kapo') is None:
                        x['kapo'], x['rolo'] = i, 'cc'
                    break
                continue
            if xvs in ('substantivo', 'propra_nomo'):
                gov_id, gov_rel = x.get('id'), 'acl'      # `la taskon lerni`
                break
            if xvs == 'verbo':
                gov_id, gov_rel = x.get('id'), 'xcomp'    # `mi volas lerni`
                break
            if xvs in ('artikolo', 'adjektivo', 'adverbo', 'partiklo'):
                continue                                   # its own modifiers
            break

        w['kapo'] = gov_id if gov_id else verb
        w['rolo'] = gov_rel if gov_rel else 'xcomp'

    # ---- 2. everything else ---------------------------------------------
    for i, w in enumerate(word_asts, start=1):
        if not isinstance(w, dict) or w.get('kapo') is not None:
            continue
        vs = w.get('vortspeco')
        verb = clause_of.get(i, main_verb) or 0

        if vs == 'artikolo':
            # `la` -> DET of the next nominal. It was being ABSORBED and lost.
            for j in range(i + 1, min(i + 5, n + 1)):
                if _nominal(word_asts[j - 1]):
                    w['kapo'], w['rolo'] = j, 'det'
                    break
            else:
                w['kapo'], w['rolo'] = verb, 'det'

        elif vs == 'prepozicio' or w.get('comparison_marker'):
            # A preposition attaches to the HEAD of its noun phrase, not to the
            # first nominal-looking token after it.
            #
            #     al ĈIUJ registaroj      -> `al` marks `registaroj`, not `ĉiuj`
            #
            # `_nominal()` counts correlatives and numerals as nominals — true in
            # isolation, false when they are DETERMINERS of the noun that follows.
            # 22 `case` relations landed on a determiner. Pass 0a has already
            # labelled those `det`/`nummod`, so we simply skip anything already
            # marked as a determiner and walk on to the real noun.
            for j in range(i + 1, min(i + 7, n + 1)):
                c = word_asts[j - 1]
                if not isinstance(c, dict):
                    continue
                if c.get('rolo') in ('det', 'nummod'):
                    continue                 # a determiner of the noun we want
                if c.get('vortspeco') == 'adjektivo':
                    # Possessives can stand alone after a comparative marker:
                    # `pli moda ol via` / `ol la mia`. With no following noun,
                    # the adjective is the PP's nominal complement.
                    if (_is_possessive(c)
                            and not any(_nominal(x) for x in word_asts[j:])):
                        w['kapo'], w['rolo'] = j, _CASE_ROLE
                        break
                    # An inflected adjective can stand substantivally when a
                    # clause marker follows (`de aliaj ke ili ...`).  In that
                    # construction it is the PP's nominal head, not an
                    # adjective modifying a later noun.
                    nxt = word_asts[j] if j < n else None
                    if (isinstance(nxt, dict)
                            and nxt.get('vortspeco') == 'konjunkcio'
                            and (nxt.get('radiko') or '').lower()
                            in _SUBORDINATORS):
                        w['kapo'], w['rolo'] = j, _CASE_ROLE
                        break
                    continue
                if c.get('vortspeco') == 'artikolo':
                    continue
                if _nominal(c):
                    w['kapo'], w['rolo'] = j, _CASE_ROLE
                    break
            else:
                w['kapo'], w['rolo'] = verb, _CASE_ROLE

        elif vs == 'konjunkcio':
            r = (w.get('radiko') or '').lower()
            if r in _SUBORDINATORS:
                # `ke`, `ĉar` -> MARK of the clause they open. But the clause's
                # HEAD is the PREDICATE under a copula — `ĉar li estas granda`
                # heads on `granda`, not on `estas`. Attaching to the verb was
                # wrong wherever the clause was copular.
                # A relative clause may intervene before the predicate opened
                # by this marker (`por ke la personoj, kiuj havas ..., sciu`).
                # Relative predicates are already labelled `acl` by the
                # clause-spine pass; skip them so the marker scopes over the
                # governing finite predicate instead of the first verb seen.
                nxt = next((word_asts[j - 1].get('id')
                            for j in range(i + 1, n + 1)
                            if (_is_finite_verb(word_asts[j - 1])
                                and word_asts[j - 1].get('rolo')
                                not in ('acl', 'relcl'))), verb)
                nxt = predikato_of.get(nxt, nxt)
                w['kapo'], w['rolo'] = nxt or verb, 'mark'
            else:
                # `kaj`, `sed`, `aŭ`, `nek` — real coordination. We used to send
                # the coordinator to the next FINITE VERB, which is right for
                # clause coordination and WRONG for `Zamenhof kaj Ludoviko venis`,
                # where gold attaches `kaj` to `Ludoviko`.
                _attach_coordination(word_asts, i, w, verb)

        elif vs in ('adverbo', 'partiklo') or _adverbial_correlative(w):
            # `tre granda`, `tre rapide` — an adverb modifying an ADJECTIVE or
            # another ADVERB attaches to IT, not to the clause verb. We were
            # sending every adverb to the verb, which is why advmod sat at 18%.
            nxt = word_asts[i] if i < n else None
            prev = word_asts[i - 2] if i >= 2 else None
            clause_id = clause_of.get(i, clause_of.get(verb))

            if (isinstance(nxt, dict)
                    and nxt.get('vortspeco') in ('adjektivo', 'adverbo')):
                w['kapo'], w['rolo'] = nxt['id'], 'advmod'
            # `volas rapide labori` — infinitive complements can be adverb heads
            # and are often the right attachment for the adverb.
            elif (isinstance(nxt, dict)
                    and nxt.get('vortspeco') == 'verbo'
                    and clause_of.get(nxt.get('id'), clause_id) == clause_id):
                w['kapo'], w['rolo'] = nxt['id'], 'advmod'
            elif (isinstance(prev, dict)
                    and prev.get('vortspeco') == 'verbo'
                    and clause_of.get(prev.get('id'), clause_id) == clause_id):
                w['kapo'], w['rolo'] = prev['id'], 'advmod'
            else:
                # …otherwise the NEAREST VERB, which is not always the clause's
                # finite one:
                #
                #     ni deklaras ... ke ni volas FIRMVOLE PLU labori
                #
                # `firmvole` and `plu` modify `labori`, the INFINITIVE — but
                # `clause_of` maps every token to its clause's FINITE verb, so we
                # sent them to `deklaras`, several words away and in another
                # clause. An adverb modifies the verb it stands next to.
                # (28 advmod errors were exactly this shape: right POS, wrong verb.)
                nearest = None
                for j in list(range(i + 1, min(i + 5, n + 1))) + \
                        list(range(i - 1, max(i - 5, 0), -1)):
                    c = word_asts[j - 1]
                    if (isinstance(c, dict) and c.get('vortspeco') == 'verbo'
                            and clause_of.get(c.get('id'), clause_id) == clause_id):
                        ancestor = c.get('id')
                        seen = set()
                        while ancestor and ancestor not in seen and ancestor != i:
                            seen.add(ancestor)
                            ancestor = word_asts[ancestor - 1].get('kapo')
                        if ancestor == i:
                            continue  # A relative clause cannot govern its antecedent.
                        nearest = c.get('id')
                        break
                w['kapo'], w['rolo'] = (nearest or verb), 'advmod'

        elif vs == 'adjektivo':
            # A case-marked adjective before a subordinator can be a
            # substantivized nominal (`de aliaj ke ...`).  Preserve the PP
            # relation instead of forcing it through adjective agreement.
            prev = word_asts[i - 2] if i >= 2 else None
            nxt = word_asts[i] if i < n else None
            if (_is_possessive(w) and isinstance(prev, dict)
                    and (prev.get('vortspeco') == 'prepozicio'
                         or prev.get('comparison_marker'))
                    and not any(_nominal(x) for x in word_asts[i:])):
                _attach_pp(word_asts, w, i, prev, verb)
                continue
            if (isinstance(prev, dict)
                    and (prev.get('vortspeco') == 'prepozicio'
                         or prev.get('comparison_marker'))
                    and isinstance(nxt, dict)
                    and nxt.get('vortspeco') == 'konjunkcio'
                    and (nxt.get('radiko') or '').lower() in _SUBORDINATORS):
                w['kapo'], w['rolo'] = verb, 'obl'
                continue
            # Rule 3: agrees with its head noun. Look right, then left.
            hit = None
            for j in (list(range(i + 1, min(i + 5, n + 1)))
                      + list(range(i - 1, max(i - 5, 0), -1))):
                c2 = word_asts[j - 1]
                if (_nominal(c2) and c2.get('kazo') == w.get('kazo')
                        and c2.get('nombro') == w.get('nombro')):
                    hit = j
                    break
            # A POSSESSIVE (`mia`, `ĝiaj`) is morphologically an adjective and
            # relationally an `nmod` — a pronoun modifying a noun, not a property
            # of it. See _is_possessive.
            rel = 'nmod' if _is_possessive(w) else 'amod'
            w['kapo'], w['rolo'] = (hit, rel) if hit else (verb, 'xcomp')

        elif _nominal(w):
            # A nominal with no role yet is inside a prepositional phrase.
            #
            # ⚠️ WHERE THE PP ATTACHES IS AMBIGUOUS BY GRAMMAR — to the verb
            # (`obl`) or to a preceding noun (`nmod`)? `Mi vidis la viron kun
            # teleskopo` licenses BOTH, and Bick measured this as 1/4-1/3 of all
            # Esperanto attachment errors. We take the verb (the majority
            # baseline) and MARK the decision, so #826 can turn it into an
            # OR-node instead of a guess.
            # Look back PAST determiners and adjectives — `en la granda ĝardeno`
            # is still a prepositional phrase, and the noun's immediate
            # predecessor is `granda`, not `en`.
            gov = None
            for j in range(i - 1, max(i - 5, 0), -1):
                c2 = word_asts[j - 1]
                if not isinstance(c2, dict):
                    break
                if c2.get('vortspeco') in ('artikolo', 'adjektivo') or _is_determiner_like(c2):
                    continue
                if c2.get('vortspeco') == 'prepozicio' or c2.get('comparison_marker'):
                    gov = c2
                break
            _attach_pp(word_asts, w, i, gov, verb)
        else:
            w['kapo'], w['rolo'] = verb, 'dep'

    # ---- 3. `nmod` vs `obl` IS DECIDED BY THE HEAD, NOT BY WHOEVER SET IT ----
    #
    # These two labels are not a free choice — they are DEFINITIONS:
    #
    #     a nominal hanging off a NOUN  is  nmod
    #     a nominal hanging off a VERB  is  obl
    #
    # So the label is a FUNCTION of the head's part of speech, and it can simply
    # be recomputed at the end. Any disagreement is an error by construction.
    #
    # It mattered: in a COPULAR clause the head of the clause is the PREDICATE,
    # which is a NOUN (`Esperanto estas lingvo por ĉiuj`), and `clause_of` maps the
    # clause's tokens to it. `_attach_pp` then attached `por ĉiuj` to that noun —
    # correctly — and stamped it `obl`, because the variable it came from is called
    # `verb`. Right head, impossible label. Ten `por` phrases died that way.
    for w in word_asts:
        if not isinstance(w, dict) or w.get('rolo') not in ('nmod', 'obl'):
            continue
        h = w.get('kapo')
        if not h or h > n:
            continue
        head = word_asts[h - 1]
        if not isinstance(head, dict):
            continue
        w['rolo'] = 'obl' if head.get('vortspeco') == 'verbo' else 'nmod'

    # ---- SAFETY NET: no attachment rule may ship a dependency cycle -------
    # klareco#927/#929: a governor-search rule can pick a candidate whose
    # OWN head is not yet resolved at check time (e.g. a korelativo whose
    # advmod attachment happens in a later pass) — the rule's own cycle
    # guard can't see a chain that doesn't exist yet, so a cycle can still
    # close once every pass has run. Fixing each rule's search heuristic
    # (as #927 and #929 did for the two known causes) is the right
    # long-term answer, but a THIRD as-yet-uncharacterized rule could
    # reproduce the same failure class. This pass is the backstop: it runs
    # the identical walk `syntax_graph.validate_tokens` uses, and instead of
    # raising, deterministically breaks any cycle it finds by detaching the
    # LAST node the walk revisits — the one whose edge actually closed the
    # loop — to the sentence's main verb (or ROOT if there is none) as
    # `parataxis`, a low-confidence fallback already used elsewhere for
    # attachments a rule declines to make. This must never fire on the UD
    # gold fixtures (a fired repair is exactly the "regression-fixture
    # gain" the parser gate wants to see recorded, not silently hidden);
    # log it loudly so a real occurrence is visible.
    registry = {w['id']: w for w in word_asts if isinstance(w, dict) and 'id' in w}
    complete: set[int] = set()
    for w in word_asts:
        if not isinstance(w, dict):
            continue
        seen: list[int] = []
        node = w['id']
        while node and node not in complete:
            if node in seen:
                closer = registry[node]
                fallback = main_verb if (main_verb and main_verb != node) else 0
                logger.warning(
                    "attach_all: repaired a dependency cycle at token %s "
                    "(%s) — reattached to %s as parataxis instead of "
                    "raising (klareco#929 safety net)",
                    node, closer.get('radiko'), fallback or 'ROOT')
                closer['kapo'], closer['rolo'] = fallback, 'parataxis'
                break
            seen.append(node)
            node = registry[node]['kapo']
        complete.update(seen)

# ---------------------------------------------------------------------------
# CLAUSES — the AST becomes an actual TREE.
#
# It was not one. It was a fixed-arity RECORD: one `subjekto`, one `verbo`, one
# `objekto` per SENTENCE, and nothing recursed. Measured on gold, that is a hard
# ceiling, not a bug:
#
#     1.64 gold subjects per sentence
#     35.8% of sentences have 2+ subjects (i.e. more than one clause)
#     -> a single-slot AST can never recover more than 42.5% of subjects
#
# We measured 33.7%. The rules were already at 79% of what the SHAPE allowed.
# No rule improvement can break 42.5%. Only this can.
#
# The fix is small and preserves everything: the predicate-argument frame moves
# from the SENTENCE to the CLAUSE, and there is one frame per finite verb.
#
#     "Zamenhof fondis Esperanton kaj li skribis librojn, ĉar li amis la lingvon."
#      └── propozicio: fondis(Zamenhof, Esperanton)
#      └── propozicio: skribis(li, librojn)          <- was dumped into `aliaj`
#      └── propozicio: amis(li, lingvon)             <- as a flat word list
# ---------------------------------------------------------------------------

# Words that OPEN a new clause. Esperanto marks its clause boundaries lexically,
# which is exactly the kind of thing that makes this language tractable.
_SUBORDINATORS = frozenset({
    'ke', 'ĉar', 'se', 'kvankam', 'dum', 'ĝis', 'apenaŭ', 'kvazaŭ', 'ol',
})
_COORDINATORS = frozenset({'kaj', 'sed', 'aŭ', 'nek', 'tamen'})


def _is_finite_verb(w) -> bool:
    return (isinstance(w, dict) and w.get('vortspeco') == 'verbo'
            and (bool(w.get('tempo'))
                 or w.get('modo') in ('kondicionalo', 'imperativo')))


def _opens_a_clause(w) -> bool:
    if not isinstance(w, dict):
        return False
    if w.get('comparison_marker'):
        return False
    r = (w.get('radiko') or '').lower()
    if r in _SUBORDINATORS or r in _COORDINATORS:
        return True
    # ki- correlatives introduce relative and indirect-interrogative clauses:
    # kiu, kiam, kie, kial, kiel, kion...
    return (w.get('vortspeco') == 'korelativo'
            and w.get('korelativo_prefikso') == 'ki')


def _is_coordinator(w) -> bool:
    """Only a COORDINATOR can join two things that are not clauses.

    This distinction is load-bearing. `segment_clauses` refused to open a new
    clause until the current one had a finite verb — a guard that exists so that

        Zamenhof kaj Ludoviko venis          (a coordinated SUBJECT, ONE clause)

    is not cut in two at `kaj`. That guard is correct for `kaj`/`sed`/`aŭ`, which
    routinely join mere noun phrases.

    It is WRONG for everything else. `ke`, `ĉar`, `se`, `kiu` cannot join two noun
    phrases — they can ONLY open a clause. Applying the verb guard to them meant
    that in

        ... el tiuj, kiuj studas fremdan lingvon, ekmastras ĝin

    no clause opened at `kiuj`, because the antecedent `tiuj` has no verb yet. The
    relative clause was never segmented, `studas` became the sentence ROOT, and
    every token under it was scored wrong. That is where the multi-root sentences
    and the 0% `acl` came from.
    """
    return (isinstance(w, dict)
            and (w.get('radiko') or '').lower() in _COORDINATORS)


def segment_clauses(word_asts: list) -> list[list[int]]:
    """Split a sentence into clause spans — one per finite verb.

    A new clause starts at a subordinator/coordinator/ki-correlative, but ONLY
    once the current clause already has its finite verb. Without that guard,
    `Zamenhof kaj Ludoviko venis` (a coordinated SUBJECT, one clause) would be cut
    in two.
    """
    spans: list[list[int]] = []
    cur: list[int] = []
    has_verb = False

    def _is_nominative_nominal(w) -> bool:
        return (isinstance(w, dict)
                and w.get('vortspeco') in ('substantivo', 'pronomo',
                                           'propra_nomo', 'korelativo')
                and w.get('kazo') == 'nominativo')

    for i, w in enumerate(word_asts):
        # (a) an explicit clause opener.
        #
        #     The verb guard applies ONLY to COORDINATORS. `kaj`/`sed`/`aŭ` can
        #     join two noun phrases, so `Zamenhof kaj Ludoviko venis` must not be
        #     cut in two before the verb arrives.
        #
        #     But `ke`, `ĉar`, `se`, `kiu` CANNOT join noun phrases — they only
        #     ever open a clause. Making them wait for a verb meant a relative
        #     clause whose antecedent had none (`... el tiuj, kiuj studas ...`)
        #     never opened at all: its verb became a second sentence ROOT.
        opens = _opens_a_clause(w) and cur and i > 0
        if opens and (has_verb or not _is_coordinator(w)):
            spans.append(cur)
            cur = []
            has_verb = False

        # (b) A SECOND FINITE VERB with no conjunction between them. Esperanto
        #     writes this with a comma, and the comma is not in our token stream:
        #         "Kvankam Esperanto ne estas perfekta, ĝi funkcias bone."
        #     So the new verb IS the boundary. Its clause starts at the nearest
        #     preceding nominative nominal — its subject.
        elif has_verb and _is_finite_verb(w) and cur:
            # The new clause starts at the nominative nominal that will be its
            # subject — but that search MUST NOT reach back past the verb we
            # already have. In
            #
            #     La homo KIU venis estas mia amiko
            #
            # `kiu` IS the subject of `venis`. Searching the whole of `cur` found
            # it, split at position 0, and thereby swallowed the MAIN clause into
            # the relative one — leaving `venis` as the sentence root. A subject
            # for the NEW verb can only lie AFTER the OLD one.
            last_verb = max((k for k in range(len(cur))
                             if _is_finite_verb(word_asts[cur[k]])), default=-1)
            split = len(cur)
            closes_relative = (_clause_role(word_asts[cur[0]]) == 'rilativa'
                               and ',' in w.get('punctuation_before', []))
            for k in (() if closes_relative else range(len(cur) - 1, last_verb, -1)):
                if (_is_nominative_nominal(word_asts[cur[k]])
                        and not _is_pp_governed(word_asts, cur[k])):
                    split = k
                    break
            if split < len(cur):
                spans.append(cur[:split])
                cur = cur[split:]
            else:
                spans.append(cur)
                cur = []
            has_verb = False

        cur.append(i)
        if _is_finite_verb(w):
            has_verb = True
    if cur:
        spans.append(cur)
    return spans


def _clause_role(marker) -> str:
    """What kind of clause is this, relative to its parent?"""
    if not isinstance(marker, dict):
        return 'ĉefa'                       # main clause
    r = (marker.get('radiko') or '').lower()
    if r in _COORDINATORS:
        return 'kunordigita'                # coordinate
    if marker.get('vortspeco') == 'korelativo' and \
            marker.get('korelativo_prefikso') == 'ki':
        return 'rilativa'                   # relative
    if r in _SUBORDINATORS:
        return 'subordigita'                # subordinate
    return 'ĉefa'


# TRIED AND REJECTED — `_rejoin_interrupted` (2026-07-14).
#
# A relative clause INTERRUPTS its main clause:
#
#     La homo | kiu venis | estas mia amiko
#     ^^^^^^^^              ^^^^^^^^^^^^^^^
#     one clause, cut in half by the relative clause in the middle
#
# Segmentation leaves `La homo` as a VERBLESS span, which build_clauses discards —
# taking the main clause's SUBJECT with it. So `homo` belongs to no clause and
# cannot be `nsubj` of anything. The obvious fix is to splice the front half back
# onto the main clause.
#
# IT WAS IMPLEMENTED, AND IT MADE THINGS WORSE:
#
#     without rejoin   PRAGO  UAS_all 53.5%   LAS_all 46.6%
#     with rejoin      PRAGO  UAS_all 52.4%   LAS_all 45.7%      -0.9 LAS
#
# The generic attachment pass already places that stranded noun BETTER than the
# splice does — merging the spans changes what `parse_clause` sees and it picks a
# worse subject/object frame. The idea is linguistically right and empirically
# wrong, which is the whole point of the merge gate. Recording it so nobody
# (including me) re-implements it in six months because it "obviously should help".


def _frame_head(slot):
    """The head word of a frame slot (a bare word or a vortgrupo), else None."""
    if not isinstance(slot, dict):
        return None
    return slot.get('kerno') if slot.get('tipo') == 'vortgrupo' else slot


def build_clauses(word_asts: list) -> list[dict]:
    """One predicate-argument frame PER CLAUSE. This is the tree."""
    out: list[dict] = []
    spans = segment_clauses(word_asts)
    interrupted_subject = None
    for span_index, span in enumerate(spans):
        words = [word_asts[i] for i in span]
        if not any(_is_finite_verb(w) for w in words):
            # Retain a nominative antecedent before an interrupting relative
            # clause. Do not splice spans: that previously changed all role
            # assignments and regressed LAS. Only the stranded subject is needed.
            if (span_index + 1 < len(spans)
                    and _clause_role(word_asts[spans[span_index + 1][0]]) == 'rilativa'
                    and not any(w.get('vortspeco') == 'prepozicio' for w in words)):
                nominal = next((w for w in words
                                if w.get('vortspeco') in ('substantivo', 'propra_nomo', 'pronomo')
                                and w.get('kazo') == 'nominativo'), None)
                if nominal is not None:
                    interrupted_subject = {'tipo': 'vortgrupo', 'kerno': nominal,
                                           'priskriboj': [w for w in words
                                                         if w.get('vortspeco') == 'adjektivo']}
            continue                        # verbless fragment: no frame to build
        frame = parse_clause(words)
        # `la lando, en KIU mi naskiĝis`: the relative pronoun opens its clause
        # but a preposition governs it, so it is the OBJECT OF THAT PREPOSITION,
        # not the subject — the subject is `mi`. The preposition sits outside
        # the clause span, so parse_clause cannot see it and gives `kiu` the
        # subject slot, which demoted the real subject to an nmod.
        if (len(words) > 1 and _is_ki_correlative(words[0])
                and _is_pp_governed(word_asts, span[0])
                and _frame_head(frame.get('subjekto')) is words[0]):
            pronoun = words[0]
            frame = parse_clause(words[1:])
            frame['aliaj'] = [pronoun] + list(frame.get('aliaj') or [])
        frame['tipo'] = 'propozicio'
        frame['rolo'] = _clause_role(words[0] if words else None)
        if interrupted_subject is not None and frame['rolo'] == 'ĉefa':
            verb_index = next(i for i, w in enumerate(words) if _is_finite_verb(w))
            # An explicit subject before the resumed predicate takes precedence.
            if not any(_nominal(w) and w.get('kazo') == 'nominativo'
                       and not _is_pp_governed(word_asts, span[i])
                       for i, w in enumerate(words[:verb_index])):
                old = frame.get('subjekto')
                if old:
                    frame['aliaj'].append(old.get('kerno', old))
                    frame['aliaj'].extend(old.get('priskriboj', []))
                frame['subjekto'] = interrupted_subject
            interrupted_subject = None
        frame['fonto'] = 'regulo'           # attribution (VISION.md)
        # Where this clause STARTS, in 0-based surface positions. attach_all needs
        # it to find a relative clause's ANTECEDENT — the noun immediately before
        # the `kiu`. Without it, every relative clause hangs off the main verb
        # instead of the noun it modifies.
        frame['_span'] = list(span)
        out.append(frame)
    return out


MAX_SENTENCE_CHARACTERS = 10_000


def parse(text: str) -> dict:
    """Return a private AST snapshot; callers cannot mutate the cached parse."""
    if len(text) > MAX_SENTENCE_CHARACTERS:
        raise ValueError(
            f'Sentence parser input exceeds {MAX_SENTENCE_CHARACTERS} characters; '
            'segment document text into sentences before parsing')
    from . import syntax_graph
    # The switch is part of the cache key: toggling it must not serve a stale parse.
    return deepcopy(_parse_cached(text, syntax_graph.STRUCTURAL_CANDIDATES))


@lru_cache(maxsize=10000)
def _parse_cached(text: str, _structural_candidates: bool = False):
    """
    Parses an Esperanto sentence and returns a structured, morpheme-based AST.

    NOTE: Cached with LRU cache (10K entries) for performance.
    """
    # Preprocess: normalize punctuation
    original_text = text
    text = preprocess_text(text)
    normalized_text = text

    # Simple tokenizer: split by space, remove all punctuation EXCEPT:
    # - Apostrophes for elision (l', hund')
    # - Hyphens connecting words (Esperanto-klubo, hundo-domo)
    # Remove common punctuation marks: . , ! ? : ; " ( ) [ ] { }
    import re
    import string
    import unicodedata
    # First, preserve elision apostrophes by converting "letter'" to a safe form
    # Match: word character followed by apostrophe (straight or curly)
    text = re.sub(r"(\w)([''])", r"\1ZZZELISIONZZZ", text)
    # Preserve compound word hyphens: word-word patterns
    # Match: letter(s) + hyphen + letter(s) (captures compound words)
    # Use ZZZCOMPOUNDZZ (no underscores) because underscore is in string.punctuation
    text = re.sub(r"(\w)-(\w)", r"\1ZZZCOMPOUNDZZ\2", text)
    # A mark BETWEEN DIGITS is not punctuation — it is part of the number.
    # `40,000` is one token, not three; `3.14` is one token, not three. Splitting
    # them produced `40 , 000` and destroyed both the number and the round-trip.
    text = re.sub(r"(\d),(\d)", r"\1ZZZNUMCOMMAZZ\2", text)
    text = re.sub(r"(\d)\.(\d)", r"\1ZZZNUMDOTZZ\2", text)
    # Bug #11 prep: track token indices that have a trailing comma in the
    # original text, BEFORE punctuation stripping. Used downstream to
    # detect `Kiam X Y, Z W`-style temporal subordinate clauses where the
    # sentence-initial ki-correlative is a subordinator, not a question
    # word. The split() here aligns 1:1 with the post-strip `words` list
    # (commas don't change token count, they just sit at token edges).
    _pre_strip_tokens = text.split()
    comma_after_indices = [
        i for i, tok in enumerate(_pre_strip_tokens) if tok.endswith(',')
    ]
    # Remove all punctuation (now hyphens in compounds are protected).
    #
    # ⚠️ `string.punctuation` IS ASCII-ONLY. It does not contain « » „ “ ” ‘ ’ — –
    # … § ° • ‹ › — and Esperanto text, which is European and heavily
    # typographic, is full of them. So
    #
    #     ... estas petata plenigi «Respondaron» kaj sendi ĝin ...
    #
    # tokenised as `«Respondaron»`, with the guillemets welded on. That token
    # matches nothing: not the lexicon, not the gold. It was 10.5% of the gold
    # treebank going unaligned — and because our evaluator aligned with a greedy
    # one-way pointer, ONE such token discarded every remaining token in the
    # sentence (11 of 22, in the example above).
    #
    # Unicode category `P*` is every punctuation mark there is, in any script, so
    # this cannot go stale the next time a new dash shows up. `S*` catches the
    # symbol classes (°, §, €) that behave the same way.
    # ⚠️ KEEP THEM. Punctuation is SYNTAX, not typography — see weave_punctuation.
    #
    # We now SEPARATE the marks into their own tokens rather than deleting them:
    #
    #     «Respondaron»   ->   «  Respondaron  »
    #
    # `surface_tokens` records the full stream (word, is_punct) in order. The
    # PARSER still only ever sees the content words — `words`, below, is unchanged
    # — so the 16 rules, clause segmentation and every attachment pass behave
    # exactly as before. The marks are woven back into `vortoj` at the very end,
    # with heads, once the ids are final.
    text = ''.join(
        f' {ch} ' if unicodedata.category(ch)[0] in ('P', 'S') else ch
        for ch in text)
    # Restore elision apostrophes
    text = text.replace("ZZZELISIONZZZ", "'")
    text = text.replace("ZZZNUMCOMMAZZ", ",").replace("ZZZNUMDOTZZ", ".")
    # Restore compound hyphens
    text = text.replace("ZZZCOMPOUNDZZ", "-")
    raw = text.split()

    # SPLIT THE STREAM. `surface_tokens` keeps everything, in order, so
    # `weave_punctuation` can splice the marks back with heads at the end.
    # `words` is content-only — so every existing rule, the clause segmenter and
    # every attachment pass see EXACTLY what they saw before punctuation existed.
    def _is_mark(t: str) -> bool:
        return bool(t) and all(
            unicodedata.category(c)[0] in ('P', 'S') for c in t)

    surface_tokens = [(t, _is_mark(t)) for t in raw]
    words = [t for t, p in surface_tokens if not p]

    if not words:
        raise ValueError("Ne povis analizi malplenan ĉenon.")

    # Step 1: Morphological analysis of all words
    # Uses Fundamento-first design for better disambiguation
    # Gracefully handle unknown words by categorizing them
    word_asts = []
    for i, w in enumerate(words):
        ast = parse_word(w)
        ast["analizstato"] = "sukceso"  # Mark as successfully parsed Esperanto

        # CRITICAL FIX: Proper noun detection with sentence position awareness
        # Must happen AFTER parse_word, using sentence context
        if w and w[0].isupper() and len(w) > 1:
            # Build skip_words from comprehensive function word set
            # Include both lowercase and capitalized forms
            skip_words = {fw.capitalize() for fw in _ALL_FUNCTION_WORDS}
            skip_words.add('La')  # Ensure article is included

            # For first word: only mark as proper noun if preceded by article
            # "La Fundamento" → proper noun
            # "Fundamento estas..." → ambiguous, might be sentence-initial
            if i == 0:
                # Sentence-initial capitalization disambiguation —
                # purely deterministic, no gazetteer.
                #
                # Capitalization at position 0 is NOT evidence (every
                # sentence starts capitalized). So the decision rests on
                # what the morphology layer found:
                #   - content classification (substantivo, adjektivo,
                #     verbo, ...): trust it — the word decomposed validly
                #     against the root lexicon, so it has a common
                #     reading and position explains the capital.
                #   - 'propra_nomo' already: parse_word/categorize made a
                #     deterministic negative-detection call; keep it.
                #   - 'nekonata': fall back to negative detection — a
                #     root that is not a known Esperanto morpheme is a
                #     proper noun.
                current_vortspeco = ast.get("vortspeco", "")
                if current_vortspeco == 'nekonata':
                    root = ast.get("radiko", "").lower()
                    surface = ast.get("plena_vorto", "")
                    # A known ROOT is not the same thing as a known WORD.
                    # Rules 2-7: a content word must carry a grammatical
                    # ending. `sam` is a Fundamento root, but `Sam` has no
                    # ending, so it is not a word — and the old check, which
                    # asked only whether the ROOT was known, therefore
                    # refused to call it a name.
                    is_known_word = (
                        (root in _FUNDAMENTO_ROOTS or root in DICTIONARY_ROOTS)
                        and _has_grammatical_ending(surface)
                    )
                    is_common_root = (
                        is_known_word or
                        root in _ALL_FUNCTION_WORDS or   # closed ending-less class
                        len(root) <= 2
                    )
                    if not is_common_root:
                        ast["vortspeco"] = "propra_nomo"
                        ast["kategorio"] = "propranomo"
                        # WHICH rule decided this? Attribution is the thesis
                        # (VISION.md): it makes per-rule precision measurable
                        # on gold, and it is where a learned tie-breaker for
                        # the residue would later declare itself.
                        ast["propra_nomo_evidence"] = (
                            "no_valid_ending"
                            if (root in _FUNDAMENTO_ROOTS or root in DICTIONARY_ROOTS)
                            else "root_not_in_lexicon"
                        )
                elif current_vortspeco == 'adverbo':
                    # Bug #5: foreign names ending in -e (Goethe, Crusoe,
                    # Brontë, etc.) get parse_word'd as 'adverbo' because
                    # the -e ending matches adverbial morphology. At
                    # sentence-initial position, if the root is NOT in
                    # the Esperanto lexicon, this is a foreign-name
                    # misclassification — promote to propra_nomo.
                    root = ast.get("radiko", "").lower()
                    is_known_adverb_root = (
                        root in _FUNDAMENTO_ROOTS or
                        root in DICTIONARY_ROOTS or
                        root in _ALL_FUNCTION_WORDS or
                        len(root) <= 2
                    )
                    if not is_known_adverb_root:
                        ast["vortspeco"] = "propra_nomo"
                        ast["kategorio"] = "propranomo"
                        ast["propra_nomo_evidence"] = "foreign_e_ending"
                # else: trust parse_word (content classification or an
                # already-deterministic propra_nomo).
            # For non-initial words: capitalization is a strong signal
            # for proper nouns, BUT we must preserve unambiguous Esperanto
            # adjectives (like "Polaj" / "Hungaraj") so the agreement
            # validation pass can decide whether to keep them based on
            # whether a head noun follows.
            #
            # Rule: don't flip when parse_word returned 'adjektivo' AND
            # the surface form ends in a marked adjectival ending. The
            # agreement validation will revert names like "Maria" /
            # "Mona" with coincidental -a endings.
            elif w not in skip_words:
                current_vortspeco = ast.get("vortspeco", "")
                pv_lower = w.lower()
                is_real_adjective = (
                    current_vortspeco == 'adjektivo'
                    and any(pv_lower.endswith(e)
                            for e in _ADJ_SURFACE_ENDINGS)
                )
                # ALL-CAPS is typographic emphasis (DEMOKRATIO,
                # RAJTOJ), not a name — real proper nouns are
                # Title-Case. If parse_word morphologically resolved
                # an all-caps token to a content word, that is
                # stronger evidence than the capital; do not flip.
                # Narrowed to ALL-CAPS so the Title-Case proper-noun
                # recall tradeoff is untouched (that ambiguity is the
                # learned tie-breaker's job).
                is_allcaps_content = (
                    len(w) > 1 and w.isupper()
                    and current_vortspeco in (
                        'substantivo', 'adjektivo', 'adverbo',
                        'verbo', 'korelativo')
                )
                # Don't promote a substantivo whose root is in the
                # FUNDAMENTO / DICTIONARY lexicon. These are real
                # Esperanto common nouns that just happen to be
                # mid-sentence capitalised (headings, emphasis,
                # `La unua Universitato…`). Promoting them to
                # propra_nomo creates false-positive entity tags
                # that downstream consumers treat as named entities.
                root = (ast.get("radiko") or "").lower()
                is_known_common_substantivo = (
                    current_vortspeco == 'substantivo'
                    and (root in _FUNDAMENTO_ROOTS
                         or root in DICTIONARY_ROOTS)
                )
                if (not is_real_adjective
                        and not is_allcaps_content
                        and not is_known_common_substantivo):
                    # Mid-sentence capitalization is a strong, purely
                    # structural proper-noun signal. Entity type is not
                    # decided here (ontology/learned layer's job).
                    ast["vortspeco"] = "propra_nomo"
                    ast["kategorio"] = "propranomo"
                    ast["propra_nomo_evidence"] = "mid_sentence_capitalization"

            # Special case: "la X" pattern → X is a referenced entity.
            # Same ALL-CAPS exception ("la DEMOKRATIO" = the democracy).
            _allcaps_content = (
                len(w) > 1 and w.isupper()
                and ast.get("vortspeco") in (
                    'substantivo', 'adjektivo', 'adverbo', 'verbo',
                    'korelativo'))
            if (i > 0 and words[i-1].lower() == 'la' and w not in skip_words
                    and ast.get("vortspeco") not in ('adjektivo',)
                    and not _allcaps_content):
                ast["vortspeco"] = "propra_nomo"
                ast["kategorio"] = "propranomo"
                ast["propra_nomo_evidence"] = "preceded_by_la"

        word_asts.append(ast)

    # Preserve punctuation context before syntactic attachment.  The final
    # weaving pass repeats this metadata for the public AST, but attachment
    # rules such as apposition need to see commas while they are deciding
    # heads and relations.
    pending_marks = []
    content_index = 0
    for surface, is_punctuation in surface_tokens:
        if is_punctuation:
            pending_marks.append(surface)
        else:
            word_asts[content_index]['punctuation_before'] = pending_marks
            pending_marks = []
            content_index += 1

    # Validate adjective agreement: an adjective must agree with a head
    # noun. The capitalization-guard exception lets sentence-initial -a
    # words fall through to morphology (e.g., "Hungaraj princoj" works
    # because Hungaraj agrees with princoj). But a sentence-initial -a
    # word with no following agreeing noun (e.g., "Maria parolas" — verb
    # follows) is more likely a real proper noun whose -a ending is
    # coincidental. Revert those to propra_nomo so role assignment can
    # pick them as subject.
    _validate_sentence_initial_adjective_agreement(word_asts)

    # #822 — the adverb-slot and head-noun-apposition signals. Both DEDUCTIVE, so
    # both work where capitalisation is uninformative.
    _apply_syntactic_name_signals(word_asts)

    # USAGE overrides a valid decomposition — the only rule that reaches the
    # residue. `Petro` decomposes cleanly to petr+o ("rock") and lands correctly
    # in a nominal slot, so morphology AND syntax both say "ordinary word". They
    # are not wrong; they are simply blind here. The corpus is not: `petro` is
    # capitalised mid-sentence 98.6% of the time, `hundo` 11.6%.
    #
    # This runs LAST, after morphology and agreement have had their say, so its
    # verdict is attributable and can be ablated. It fires only where the corpus
    # has a strong opinion; on unseen types it is silent and morphology carries on.
    _apply_capitalization_ratio(word_asts)

    # ... and usage also says NO. The weak, capitalisation-driven rules are
    # overruled where the corpus strongly says a type is a COMMON word. This is
    # where the precision was hiding: Prago P 44.3% -> 49.1%, recall unchanged.
    _veto_by_usage(word_asts)

    # Step 2: Syntactic analysis to find sentence structure
    sentence_ast = {
        "tipo": "frazo",
        "subjekto": None,
        "verbo": None,
        "objekto": None,
        "aliaj": [] # Other parts
    }

    # Detect subordinate clause boundaries to avoid assigning their words to main clause.
    # Relative clauses: tracked with precise (start, end) spans via find_relative_clause_spans.
    # Other subordinates (ke/se/ĉar/…): tracked by start position only (old behaviour).
    relative_spans = find_relative_clause_spans(word_asts)
    relative_span_set = {i for start, end in relative_spans for i in range(start, end)}

    # Bug #11: a sentence-initial ki-correlative followed later by a
    # comma opens a comma-delimited subordinate clause, not a question.
    # Example: `Kiam Zamenhof estis junulo, li lernis multajn lingvojn`
    # → Kiam-clause = positions 0..3, main clause = positions 4..7.
    #
    # Discriminator: the pre-comma segment must contain BOTH an
    # independent nominative subject candidate (a substantivo /
    # propra_nomo / pronomo — NOT the leading ki-correlative itself)
    # AND a finite verb. This catches real subordinate clauses
    # (`Kiam X V Y, ...`) and rejects:
    #   - `Kiu, kiun mi vidis hieraŭ, kreis Esperanton` (parenthetical
    #     relative — pre-comma is just `Kiu`, no independent subj+verb)
    #   - `Kio okazis, kiu surprizis ŝin?` (pre-comma `Kio okazis` has
    #     verb but no independent subj — Kio is the subject)
    if (word_asts and _is_ki_correlative(word_asts[0])
            and comma_after_indices
            and comma_after_indices[0] < len(word_asts) - 1):
        sub_end = comma_after_indices[0]  # 0-indexed token before comma
        pre_segment = word_asts[0:sub_end + 1]
        has_independent_subj = any(
            (w.get('vortspeco') in ('substantivo', 'propra_nomo', 'pronomo'))
            and w.get('kazo') == 'nominativo'
            for w in pre_segment[1:]  # skip position 0 (the ki-correlative)
        )
        has_verb = any(w.get('vortspeco') == 'verbo' for w in pre_segment)
        post_segment_size = len(word_asts) - sub_end - 1
        if has_independent_subj and has_verb and post_segment_size >= 2:
            for j in range(0, sub_end + 1):
                relative_span_set.add(j)

    other_subordinate_starts = []
    for i, ast in enumerate(word_asts):
        radiko = ast.get("radiko", "").lower()
        if radiko in SUBORDINATING_CONJUNCTIONS:
            # Position-0 ki-correlatives are question words, not relative pronouns
            if i == 0 and _is_ki_correlative(ast):
                continue
            # Fronted-PP question: `En kiu N V O?`, `Al kiu...?`, `Per kio…?`.
            # The ki-correlative is preceded by a preposition (possibly with
            # intervening articles), with no noun antecedent in between —
            # this is an interrogative pattern, not a subordinate clause.
            if _is_ki_correlative(ast):
                fronted_pp = False
                for j in range(i - 1, -1, -1):
                    vs = word_asts[j].get('vortspeco')
                    if vs in ('substantivo', 'propra_nomo', 'pronomo'):
                        break  # antecedent → real subordinate clause
                    if vs == 'prepozicio':
                        fronted_pp = True
                        break
                if fronted_pp:
                    continue
            # Relative clauses are handled by relative_spans — skip here
            if i in relative_span_set:
                continue
            # #871: DUAL-USE word (post/antaŭ/dum/por/malgraŭ) is BOTH a
            # preposition and a subordinating conjunction. As a PREPOSITION it
            # heads a fronted PP ("Post la milito, homoj revenis") which must NOT
            # be treated as a clause start — doing so marked the whole main clause
            # `in_subordinate` and nulled subjekto+verbo (182k store sentences,
            # ~4% of the corpus, lost their subject). Only a real clause (an
            # explicit subordinator follows, or a finite verb sits before the next
            # comma) is a subordinate start.
            if radiko in _DUAL_USE_PREP_CONJ and _is_fronted_pp_not_clause(word_asts, i):
                continue
            other_subordinate_starts.append(i)

    # Find the main components (verb, subject noun, object noun)
    # Rule 6: Case determines grammatical function (nominative=subject, accusative=object)
    # Pronouns (pronomoj) function exactly like nouns (substantivoj) grammatically
    for i, ast in enumerate(word_asts):
        # Skip words that are inside any subordinate clause
        in_subordinate = (i in relative_span_set or
                          any(i > start for start in other_subordinate_starts))

        # PP-governance check: if the preceding token is a prepozicio,
        # this noun is the complement of that PP, NOT a clause role.
        # Fixes the fronted-PP misattribution class (`En Volterra, li…`
        # would otherwise pick Volterra as subjekto).
        is_pp_governed = _is_pp_governed(word_asts, i)

        if ast["vortspeco"] == "verbo" and not sentence_ast["verbo"] and not in_subordinate:
            sentence_ast["verbo"] = ast
            # Check for negation: `ne` immediately before the verb, OR
            # any neni-prefixed correlative (`neniam`, `nenie`, `nenial`,
            # `neniu`, …) immediately before. Issue #78 + Bug #6.
            # neni-correlatives carry absolute-negation semantics
            # equivalent to `ne` + verb (`Bach neniam aŭdis` = `Bach never heard`).
            if i > 0:
                prev = word_asts[i-1]
                if (prev.get("radiko") == "ne"
                        or (prev.get("vortspeco") == "korelativo"
                            and prev.get("korelativo_prefikso") == "neni")):
                    ast["negita"] = True
        # Object: any noun, pronoun, proper noun, correlative, or unknown word in accusative case (-n)
        elif ast["vortspeco"] in ["substantivo", "pronomo", "propra_nomo", "korelativo", "nekonata"] and ast["kazo"] == "akuzativo" and not sentence_ast["objekto"] and not in_subordinate and not is_pp_governed:
            sentence_ast["objekto"] = {"tipo": "vortgrupo", "kerno": ast, "priskriboj": []}
        # Subject: any noun, pronoun, proper noun, correlative, or unknown word in nominative case (no -n)
        elif ast["vortspeco"] in ["substantivo", "pronomo", "propra_nomo", "korelativo", "nekonata"] and ast["kazo"] == "nominativo" and not sentence_ast["subjekto"] and not in_subordinate and not is_pp_governed \
                and _has_finite_verb(word_asts) \
                and not (_is_determiner_like(ast) and _heads_a_following_noun(word_asts, i)):
            sentence_ast["subjekto"] = {"tipo": "vortgrupo", "kerno": ast, "priskriboj": []}

    # Associate articles and adjectives with their noun groups
    for i, ast in enumerate(word_asts):
        if ast["vortspeco"] == "adjektivo":
            # If it matches the object's case and number, it describes the object
            if sentence_ast["objekto"] and ast["kazo"] == sentence_ast["objekto"]["kerno"]["kazo"] and ast["nombro"] == sentence_ast["objekto"]["kerno"]["nombro"]:
                sentence_ast["objekto"]["priskriboj"].append(ast)
            # If it matches the subject's case and number, it describes the subject
            elif sentence_ast["subjekto"] and ast["kazo"] == sentence_ast["subjekto"]["kerno"]["kazo"] and ast["nombro"] == sentence_ast["subjekto"]["kerno"]["nombro"]:
                sentence_ast["subjekto"]["priskriboj"].append(ast)
            else:
                sentence_ast["aliaj"].append(ast)

        elif ast["vortspeco"] == "artikolo":
            # Find the noun that this article modifies (may have adjectives in between)
            # Example: "la grandan katon" - article "la" applies to "katon" despite "grandan"
            # Look ahead through adjectives to find the noun
            for j in range(i + 1, len(word_asts)):
                next_ast = word_asts[j]
                # Skip adjectives, look for the noun
                if next_ast["vortspeco"] in ["substantivo", "pronomo"]:
                    # Check if this noun is the object or subject
                    if sentence_ast["objekto"] and next_ast == sentence_ast["objekto"]["kerno"]:
                        sentence_ast["objekto"]["artikolo"] = "la"
                        break
                    elif sentence_ast["subjekto"] and next_ast == sentence_ast["subjekto"]["kerno"]:
                        sentence_ast["subjekto"]["artikolo"] = "la"
                        break
                elif next_ast["vortspeco"] != "adjektivo":
                    # If we hit something that's not an adjective or noun, stop
                    break

    # Clean up unassociated words
    placed_words = []
    if sentence_ast["verbo"]:
        placed_words.append(sentence_ast["verbo"])
    if sentence_ast["subjekto"]:
        placed_words.append(sentence_ast["subjekto"]["kerno"])
        placed_words.extend(sentence_ast["subjekto"]["priskriboj"])
    if sentence_ast["objekto"]:
        placed_words.append(sentence_ast["objekto"]["kerno"])
        placed_words.extend(sentence_ast["objekto"]["priskriboj"])

    for ast in word_asts:
        if ast["vortspeco"] != 'artikolo' and ast not in placed_words:
            sentence_ast["aliaj"].append(ast)

    # --- Issue #691: Parse subordinate clauses as nested frazo nodes ---
    # Handle ke-clauses, temporal clauses, etc.
    sentence_ast = parse_subordinate_clauses(sentence_ast, word_asts)
    # Build rilata_subfrazo nodes for relative clauses and attach to antecedents
    if relative_spans:
        sentence_ast = _attach_relative_clauses(sentence_ast, word_asts, relative_spans)

    # --- Issue #87: Sentence type detection ---
    # Determine fraztipo (sentence type): demando, ordono, deklaro
    fraztipo = 'deklaro'  # default: statement
    demandotipo = None

    # Check for question indicators
    is_question = False

    # 1. Check if sentence ends with '?'
    if text.strip().endswith('?'):
        is_question = True

    # 2. Check for ĉu (yes/no question marker)
    for ast in word_asts:
        if ast.get("radiko") == "ĉu":
            is_question = True
            demandotipo = 'ĉu'
            break

    # 3. Check for ki- correlatives that are QUESTION WORDS (not relative pronouns).
    # A ki-correlative inside a relative_span is a relative pronoun, not a question word.
    if not demandotipo:
        for i, ast in enumerate(word_asts):
            if ast.get("vortspeco") == "korelativo":
                prefix = ast.get("korelativo_prefikso", "")
                if prefix == "ki" and i not in relative_span_set:
                    is_question = True
                    demandotipo = 'ki'
                    break

    if is_question:
        fraztipo = 'demando'

    # Check for command (imperative mood)
    if not is_question and sentence_ast["verbo"]:
        if sentence_ast["verbo"].get("modo") == "imperativo":
            fraztipo = 'ordono'

    # Check for conditional sentence (kondiĉa) - Issue #22
    # Conditional sentences typically:
    # 1. Start with "Se" (if) and contain conditional mood verb (-us)
    # 2. Have a main verb in conditional mood (-us)
    if not is_question and fraztipo == 'deklaro':
        has_conditional_verb = False
        starts_with_se = False

        # Check if sentence starts with "Se" (if)
        for ast in word_asts:
            if ast.get("radiko", "").lower() == "se":
                starts_with_se = True
                break

        # Check for conditional mood verbs (-us ending)
        for ast in word_asts:
            if ast.get("modo") == "kondicionalo":
                has_conditional_verb = True
                break

        # Also check main verb
        if sentence_ast["verbo"] and sentence_ast["verbo"].get("modo") == "kondicionalo":
            has_conditional_verb = True

        # Mark as conditional if we have "Se" + conditional verb, or just conditional verb
        if has_conditional_verb and (starts_with_se or (sentence_ast["verbo"] and sentence_ast["verbo"].get("modo") == "kondicionalo")):
            fraztipo = 'kondiĉa'

    sentence_ast["fraztipo"] = fraztipo
    if demandotipo:
        sentence_ast["demandotipo"] = demandotipo

    # Add parse statistics (word-level success metrics) - Pure Esperanto
    #
    # BUG (#805 / #818, fixed 2026-07-13): this counted `analizstato == "sukceso"`
    # alone. But `malsukceso` is set on exactly ONE error path, and the parser
    # reaches `vortspeco: nekonata` and `vortspeco: fremda_vorto` by OTHER paths
    # that still stamp `sukceso`. Result:
    #
    #     parse("Xyzzy plugh frobnicate.")  -> sukcesoprocento 1.0
    #     parse("The quick brown fox.")     -> sukcesoprocento 1.0, neesperantaj_vortoj 0
    #
    # The metric reported 100% success on gibberish and on English, so it was a
    # constant and told us nothing. (Downstream, `sentences.success_rate` is 0.0
    # on all 5.39M rows for a *separate* reason — the store read an English key
    # the parser never emitted. Both bugs made the same column useless.)
    #
    # Success is a property of the CLASSIFICATION OUTCOME, not of a flag that is
    # almost never set to failure. `esperantaj_vortoj` means "Esperanto words" —
    # a `fremda_vorto` is, by definition, not one.
    total_words = len(word_asts)
    successful_words = sum(
        1 for ast in word_asts
        if ast.get("analizstato") == "sukceso"
        and ast.get("vortspeco") not in NON_ESPERANTO_VORTSPECOJ
    )
    failed_words = total_words - successful_words

    # Categorize the failed words
    categories = {}
    for ast in word_asts:
        if ast.get("analizstato") == "malsukceso":
            category = ast.get("kategorio", "nekonata")
            categories[category] = categories.get(category, 0) + 1

    sentence_ast["parse_statistics"] = {
        "tutaj_vortoj": total_words,
        "esperantaj_vortoj": successful_words,
        "neesperantaj_vortoj": failed_words,
        "sukcesoprocento": successful_words / total_words if total_words > 0 else 0.0,
        "analizkategorioj": categories
    }

    # Add sentence-level negation flag (Issue #78)
    # Check for explicit 'ne' or negative correlatives (neni- words)
    # Note: correlatives may be parsed as 'korelativo' or 'nomo' depending on context
    has_ne = any(ast.get("radiko", "").lower() == "ne" for ast in word_asts)
    has_negative_correlative = any(
        ast.get("radiko", "").lower().startswith("neni")
        for ast in word_asts
    )
    sentence_ast["negita"] = has_ne or has_negative_correlative

    # AST-context reanalysis: catches sentence-initial misclassifications
    # the word-level guard can't (e.g. "Aktuale en 2008 Minesoto estis...").
    _reanalyze_sentence_initial_misclassifications(sentence_ast)

    # Annotate multi-token entity groups (consecutive propra_nomo runs).
    _annotate_multi_token_entities(sentence_ast, word_asts)

    # ---- THE TREE -------------------------------------------------------
    # One predicate-argument frame PER CLAUSE, instead of one per SENTENCE.
    #
    # The flat record could hold exactly one subject, and 35.8% of real sentences
    # have two or more — a hard recall ceiling of 42.5% that no rule could break.
    # `propozicioj` breaks it. The legacy top-level `subjekto`/`verbo`/`objekto`
    # stay put and still describe the MAIN clause, so every existing consumer
    # (DuckDBRetriever, the rerankers, the shredded columns) keeps working
    # unchanged while new consumers can walk the tree.
    pending_marks = []
    content_index = 0
    for surface, is_punctuation in surface_tokens:
        if is_punctuation:
            pending_marks.append(surface)
            if content_index:
                word_asts[content_index - 1].setdefault('punctuation_after', []).append(surface)
        else:
            word_asts[content_index]['punctuation_before'] = pending_marks
            pending_marks = []
            content_index += 1

    for i, word in enumerate(word_asts):
        is_kiel = (word.get('vortspeco') == 'korelativo'
                   and word.get('korelativo_prefikso') == 'ki'
                   and word.get('korelativo_sufikso') == 'el')
        is_ol = ((word.get('radiko') or '').lower() == 'ol'
                 and word.get('vortspeco') == 'prepozicio')
        if not (is_kiel or is_ol):
            continue
        # A comparison without a finite predicate is a phrase, not a new
        # finite clause: kiel ĉiu lingvo, ... / ol via patro.  A finite
        # predicate remains a subordinate comparative clause (ol mi venis).
        tail = []
        for following in word_asts[i + 1:]:
            if any(m in (',', ';', '.', '!', '?')
                   for m in following.get('punctuation_before', [])):
                break
            tail.append(following)
        if (tail and not any(_is_finite_verb(w) for w in tail)
                and any(_nominal(w) or _is_possessive(w) for w in tail)):
            word['comparison_marker'] = True

    sentence_ast["propozicioj"] = build_clauses(word_asts)

    # Every token now gets a HEAD and a ROLE. `aliaj` stops being a junk drawer,
    # and `la` stops vanishing. The AST becomes a real dependency tree.
    attach_all(word_asts, sentence_ast["propozicioj"])

    # PUNCTUATION LAST. Everything above ran on the content-word stream, exactly as
    # it did before punctuation was captured. Now the marks are spliced back into
    # `vortoj` — renumbered, with every `kapo` remapped, and each mark attached
    # (UD: `punct`). The clause frames in `propozicioj` still point at the same
    # token DICTS (shared references), so their ids follow the renumbering for
    # free.
    sentence_ast["vortoj"] = weave_punctuation(word_asts, surface_tokens)

    from .syntax_rules import refine_dependencies
    sentence_ast["attachment_trace"] = refine_dependencies(sentence_ast["vortoj"])
    _record_verb_chain(sentence_ast)
    from .syntax_graph import project
    return project(sentence_ast, original_text, normalized_text)


def _record_verb_chain(sentence_ast: dict) -> None:
    """Name the lexical verb when the frame's `verbo` is only the finite one (R1).

    The legacy frame takes the FIRST main-clause verb as `verbo`, so

        La libro estis verkita de Zamenhof.   -> verbo = est   (auxiliary)
        Zamenhof povis krei novan lingvon.    -> verbo = pov   (krei is in no slot)

    `verbo` stays as it is: it carries tense and negation, the deparser reads
    it, and `Kio estas X?` is recognised by it. Two ADDITIVE fields record what
    the dependency tree already decided, so consumers can opt in:

      leksika_verbo — the participle that `verbo` is `aux` of. The tree makes
                      the participle the predicate (a periphrastic verb form,
                      marked by -ant-/-int-/-ont-/-at-/-it-/-ot-); no list.
      infinitivo    — the infinitive complement (`xcomp`) of `verbo`. Recorded,
                      not promoted: `ĉesi fumi` and `voli lerni` show the
                      infinitive is not always the lexical predicate.

    Both are shared references to `vortoj` tokens, as `verbo` is.
    """
    verb = sentence_ast.get("verbo")
    if not isinstance(verb, dict) or verb.get("id") is None:
        return
    tokens = [w for w in sentence_ast.get("vortoj", []) if isinstance(w, dict)]
    by_id = {w.get("id"): w for w in tokens}
    if verb.get("rolo") == "aux":
        head = by_id.get(verb.get("kapo"))
        if isinstance(head, dict) and head.get("participo_voĉo"):
            sentence_ast["leksika_verbo"] = head
    for w in tokens:
        if (w.get("kapo") == verb["id"] and w.get("rolo") == "xcomp"
                and w.get("modo") == "infinitivo"):
            sentence_ast["infinitivo"] = w
            break


parse.cache_clear = _parse_cached.cache_clear
parse.cache_info = _parse_cached.cache_info


# ---------------------------------------------------------------------------
# PUNCTUATION IS NOT TYPOGRAPHY. IT IS SYNTAX.
#
# We threw every mark away at tokenization, and it cost us three different things:
#
#   1. STRUCTURE. A comma predicts a clause boundary 73% of the time (measured on
#      Prago). We spent a day fixing clause segmentation while discarding the most
#      reliable clause-boundary signal in the text. The parser even KNEW —
#      `comma_after_indices` is computed before stripping and used for exactly one
#      narrow rule.
#   2. SCOPE. `«La neĝoj de Kilimanĝaro»` is a WORK TITLE, and the quotes are what
#      say so. Without them the AST cannot see the title as a unit — and the
#      reranker that wins on title questions wins by matching the quoted span.
#   3. FIDELITY. deparse(ast) == original only 93.3% of the time. The gap is
#      punctuation. An AST that cannot reproduce its own sentence is lossy.
#
#   …and UD gold agrees: 454 of its 3,166 tokens (14.3%) are PUNCT, and EVERY ONE
#   HAS A HEAD. Gold treats punctuation as syntax. We deleted it.
#
# HOW THIS IS DONE SAFELY.
#
# Adding tokens RENUMBERS every `id`, which shifts every `kapo` — a large blast
# radius across 16 rules, clause segmentation, and every attachment pass. So
# punctuation is kept OUT of all of that and WOVEN IN AT THE END: the parser sees
# exactly the content-word stream it sees today, and only afterwards do we splice
# the marks back into `vortoj`, renumber, and remap every head.
# ---------------------------------------------------------------------------

_SENTENCE_FINAL = frozenset({'.', '!', '?', '…'})
_OPENING = frozenset({'«', '"', '„', '(', '[', '‹', '“', '‘'})
_CLOSING = frozenset({'»', '"', '”', ')', ']', '›', '’'})


def weave_punctuation(word_asts: list, surface: list) -> list:
    """Splice punctuation back into the token stream, with heads.

    `surface` is the ORIGINAL token sequence — content words and marks, in order.
    `word_asts` is what the parser produced (content words only, already attached).

    Returns the full token list, renumbered 1..N, with every `kapo` remapped and
    every mark carrying a `kapo`/`rolo` of its own (UD: `punct`).
    """
    # 1. interleave, in surface order
    merged: list = []
    wi = 0
    for tok, is_punct in surface:
        if is_punct:
            merged.append({'tipo': 'interpunkcio', 'vortspeco': 'interpunkcio',
                           'plena_vorto': tok, 'radiko': tok,
                           'analizstato': 'interpunkcio'})
        else:
            if wi < len(word_asts):
                merged.append(word_asts[wi])
                wi += 1

    # 2. renumber. old id -> new id, so heads can be remapped.
    remap: dict[int, int] = {}
    for new_id, w in enumerate(merged, start=1):
        if w.get('vortspeco') != 'interpunkcio' and w.get('id'):
            remap[w['id']] = new_id
    for new_id, w in enumerate(merged, start=1):
        w['id'] = new_id
    for w in merged:
        if w.get('vortspeco') == 'interpunkcio':
            continue
        k = w.get('kapo')
        if k:                                   # 0 == ROOT, leave it
            w['kapo'] = remap[k]
        for option in w.get('alligo_opcioj', []):
            if option['kapo']:
                option['kapo'] = remap[option['kapo']]

    # 3. attach the marks. UD: punctuation hangs off the head of the clause or
    #    phrase it sits inside, and never has children.
    root = next((w['id'] for w in merged
                 if w.get('vortspeco') != 'interpunkcio' and w.get('kapo') == 0), 0)
    heads = [w['id'] for w in merged
             if w.get('vortspeco') == 'verbo' or w.get('kapo') == 0]

    for i, w in enumerate(merged):
        if w.get('vortspeco') != 'interpunkcio':
            continue
        mark = w['plena_vorto']

        if mark in _SENTENCE_FINAL:
            # terminal punctuation belongs to the sentence — i.e. to the ROOT.
            w['kapo'], w['rolo'] = root, 'punct'
            continue

        if mark in _OPENING:
            # an opening mark belongs to the span it OPENS: look right.
            nxt = next((x['id'] for x in merged[i + 1:]
                        if x.get('vortspeco') != 'interpunkcio'), root)
            w['kapo'], w['rolo'] = nxt, 'punct'
            continue

        if mark in _CLOSING:
            # a closing mark belongs to the span it CLOSES: look left.
            prv = next((x['id'] for x in reversed(merged[:i])
                        if x.get('vortspeco') != 'interpunkcio'), root)
            w['kapo'], w['rolo'] = prv, 'punct'
            continue

        # a comma (and the rest) delimits a clause. It belongs to the head of the
        # clause it introduces — look RIGHT for the next verb, then LEFT.
        nxt = next((h for h in heads if h > w['id']), None)
        prv = next((h for h in reversed(heads) if h < w['id']), None)
        w['kapo'], w['rolo'] = (nxt or prv or root), 'punct'

    return merged


def _validate_sentence_initial_adjective_agreement(word_asts: list) -> None:
    """Revert capitalized words classified as adjektivo via the
    capitalization-guard exception when no agreeing head noun follows.

    Esperanto adjectives MUST agree with a noun in case + number. The -a
    capitalization exception (for "Hungaraj princoj") relies on this
    invariant: a real adjective will have an agreeing noun nearby. A
    word like "Maria" (singular nominative -a) might LOOK like an
    adjective but if the next non-article word is a verb (no nominal
    agreement target), Maria is a proper name with a coincidental -a.

    Run at every position (not just sentence-initial). The same logic
    applies to "Mona Lisa" where Lisa is at index 1.

    Fundamento-skip override: a word whose radiko is in Fundamento is
    normally a rock-solid adjective ("Granda" → grand). But when followed
    by another capitalized propra-noun-like token, the multi-token-name
    reading can dominate ("Mona Lisa" — both halves are names even though
    'mon' is in Fundamento). In that case, run the validation: if no
    real (lowercase) head noun follows, revert.

    Lookahead rules (search up to 5 tokens ahead):
      - Articles (la, l')                     TRANSPARENT
      - Adjektivos / adverbs / correlatives   TRANSPARENT
      - Conjunctions                          TRANSPARENT iff followed by
                                              [adj-surface ... noun-surface];
                                              otherwise BREAK
      - Verbs / prepositions                  BREAK
      - SUBSTANTIVO (lowercase common noun)   real agreement target —
                                              kazo+nombro match → keep adj
      - propra_nomo (capitalized) with adj-   skip; not a reliable target
        like surface or default morphology    (its kazo/nombro defaults
                                              are unreliable)
      - propra_nomo with noun-like surface    treat as agreement target
        (-o/-oj/-on/-ojn)
    """
    if not word_asts:
        return

    def _is_konj_with_coordinated_adj_noun(j: int) -> bool:
        """True if word[j] is a conjunction followed by an adj-surface
        token, then any number of adj-surface / function-word tokens,
        then a real (lowercase substantivo) head noun. Catches
        "kaj Polaj princoj" but rejects "kaj Pieter Bruegel pentris" and
        "kaj Maria pentris"."""
        if j + 2 >= len(word_asts):
            return False
        adj_candidate = word_asts[j + 1]
        if not isinstance(adj_candidate, dict):
            return False
        adj_pv = (adj_candidate.get('plena_vorto') or '').lower()
        if not _surface_looks_adj(adj_pv):
            return False
        for k in range(j + 2, min(j + 6, len(word_asts))):
            nxt = word_asts[k]
            if not isinstance(nxt, dict):
                return False
            nxt_vs = nxt.get('vortspeco')
            if nxt_vs in ('verbo', 'prepozicio'):
                return False
            if nxt_vs == 'substantivo':
                return True
            # adjective / article / function-word / propra_nomo with
            # adj-surface — keep scanning for a real head noun
        return False

    def _next_is_capitalized_propra_like(i: int) -> bool:
        """True if word[i+1] starts uppercase and is propra-noun-like
        (vortspeco propra_nomo / nekonata, or content classification —
        we treat any capitalized non-function word as propra-like)."""
        if i + 1 >= len(word_asts):
            return False
        nxt = word_asts[i + 1]
        if not isinstance(nxt, dict):
            return False
        nxt_pv = nxt.get('plena_vorto') or ''
        if not nxt_pv or not nxt_pv[0].isupper():
            return False
        nxt_vs = nxt.get('vortspeco')
        return nxt_vs in (
            'propra_nomo', 'nekonata', 'adjektivo', 'substantivo', 'adverbo'
        )

    for i, ast in enumerate(word_asts):
        if not isinstance(ast, dict):
            continue
        if ast.get('vortspeco') != 'adjektivo':
            continue
        pv = ast.get('plena_vorto') or ''
        if not pv or not pv[0].isupper():
            continue

        rad = (ast.get('radiko') or '').lower()
        radiko_in_fund = rad in _FUNDAMENTO_ROOTS or rad in PROTECTED_ROOTS
        # Skip Fundamento-rooted adjectives only when the next token is
        # NOT a capitalized propra-noun-like word. With a capitalized
        # neighbor the multi-token-name reading is plausible — validate.
        if radiko_in_fund and not _next_is_capitalized_propra_like(i):
            continue

        target_kazo = ast.get('kazo', 'nominativo')
        target_nombro = ast.get('nombro', 'singularo')
        has_agreement = False
        for j in range(i + 1, min(i + 6, len(word_asts))):
            nxt = word_asts[j]
            if not isinstance(nxt, dict):
                continue
            nxt_vs = nxt.get('vortspeco')
            nxt_pv = (nxt.get('plena_vorto') or '')
            nxt_pv_lower = nxt_pv.lower()

            if nxt_vs == 'artikolo':
                continue
            if nxt_vs in ('verbo', 'prepozicio'):
                break
            if nxt_vs == 'konjunkcio':
                if _is_konj_with_coordinated_adj_noun(j):
                    continue
                break
            if nxt_vs == 'substantivo':
                if (nxt.get('kazo') == target_kazo
                        and nxt.get('nombro') == target_nombro):
                    has_agreement = True
                break
            if nxt_vs == 'propra_nomo':
                # Capitalized propra_nomo with adj-like surface: not a
                # reliable head — its default kazo/nombro just happens to
                # match singular nominative -a. Keep looking past it.
                if (nxt_pv and nxt_pv[0].isupper()
                        and _surface_looks_adj(nxt_pv_lower)):
                    continue
                # Noun-surface propra_nomo (-o/-oj/-on/-ojn) is a real
                # head — check kazo+nombro.
                if _surface_looks_noun(nxt_pv_lower):
                    if (nxt.get('kazo') == target_kazo
                            and nxt.get('nombro') == target_nombro):
                        has_agreement = True
                    break
                # Other propra_nomo surface (foreign name like 'Bach'):
                # treat as a real head; trust kazo+nombro.
                if (nxt.get('kazo') == target_kazo
                        and nxt.get('nombro') == target_nombro):
                    has_agreement = True
                break
            # adjektivo / adverbo / pronomo / korelativo: transparent.

        if not has_agreement:
            ast['vortspeco'] = 'propra_nomo'
            ast['kategorio'] = 'propranomo'
            ast['propra_nomo_evidence'] = 'adjective_unlicensed'
            ast['radiko'] = pv
            ast['_reverted_from_adjektivo'] = True


# Connector tokens permitted INSIDE a multi-token entity run (e.g.
# "Lost in Space", "Mona de la Casa", "Tower of London"). A connector
# does not start or end a run — it's only kept if a propra_nomo follows
# within the lookahead window. Coordinating words (kaj/aŭ/sed/and/or/but)
# are deliberately excluded — they separate distinct entities.
_MULTI_TOKEN_CONNECTORS = frozenset({
    # Esperanto prepositions / articles / common joiners (lowercase form)
    'de', 'da', 'en', 'al', 'kun', 'sen', 'por', 'pri', 'pro',
    'ĉe', 'sur', 'sub', 'super', 'inter', 'tra', 'trans', 'apud',
    'kontraŭ', 'la', "l'",
    # English / Romance / Germanic connectors that survive in titles
    # carried into Esperanto text (e.g. "Lost in Space", "Tower of London",
    # "Friends of the Earth", "von Neumann", "del Monte").
    'in', 'of', 'the', 'on', 'at', 'to', 'for', 'a', 'an',
    'le', 'les', 'des', 'du', 'di', 'del', 'dei', 'della',
    'der', 'die', 'das', 'von', 'van', 'el',
})


def _annotate_multi_token_entities(sentence_ast: dict, word_asts: list) -> None:
    """Mark runs of 2+ propra_nomo tokens (with optional connector words
    between them) as multi-token entities.

    Real-world examples:
      - "Bill Gates"             → 2 contiguous propra_nomo tokens
      - "Mona Lisa"              → 2 contiguous propra_nomo tokens
      - "Lost in Space"          → 2 propra + 1 connector ('in')
      - "Tower of London"        → 2 propra + 1 connector ('of')
      - "Joan of Arc"            → 2 propra + 1 connector ('of')
      - "Ludwig van Beethoven"   → 2 propra + 1 connector ('van')

    A run accumulates tokens if either:
      - vortspeco is 'propra_nomo', OR
      - vortspeco is 'nekonata' AND plena_vorto starts with uppercase

    Lowercase connector words from `_MULTI_TOKEN_CONNECTORS` are allowed
    BETWEEN propra tokens. A connector never starts or ends a run; if
    after a connector no propra token appears within 2 positions, the
    run terminates without including the connector.

    Coordinating conjunctions (kaj, aŭ, and, or, but, sed, …), verbs,
    and any other non-connector function word BREAK the run.

    Output (when at least one run has ≥2 propra tokens):
      sentence_ast['multi_token_entities'] = [
        {
          'positions':  [i, j, ...],   # indices of CAPITALIZED propra tokens
          'tokens':     [pv_i, pv_j],  # surface forms of those propra tokens
          'span':       [i, k, j, ...],# indices of ALL tokens in the span
                                       # (propra + connectors)
          'span_tokens':[pv_i, in, pv_j, ...],  # surface forms of the span
        },
        ...
      ]
    The legacy `positions` / `tokens` fields preserve the prior contract
    (propra-only). The new `span` / `span_tokens` carry the full surface.
    """

    def is_propra_token(w_ast: dict) -> bool:
        if not isinstance(w_ast, dict):
            return False
        vs = w_ast.get('vortspeco')
        pv = w_ast.get('plena_vorto') or ''
        if vs == 'propra_nomo':
            return True
        if vs == 'nekonata' and pv and pv[0].isupper():
            return True
        return False

    def is_connector_token(w_ast: dict) -> bool:
        if not isinstance(w_ast, dict):
            return False
        pv = (w_ast.get('plena_vorto') or '').lower().strip("'")
        if not pv:
            return False
        # Use surface form, not radiko/vortspeco. Connectors are matched
        # by their surface text: lowercase Esperanto prepositions or
        # foreign function words like 'in', 'of', 'the'.
        return pv in _MULTI_TOKEN_CONNECTORS or (pv + "'") in _MULTI_TOKEN_CONNECTORS

    groups = []
    n = len(word_asts)
    i = 0
    while i < n:
        if not is_propra_token(word_asts[i]):
            i += 1
            continue
        # Start of a run.
        propra_positions = [i]
        span_positions = [i]
        j = i + 1
        while j < n:
            if is_propra_token(word_asts[j]):
                propra_positions.append(j)
                span_positions.append(j)
                j += 1
                continue
            if is_connector_token(word_asts[j]):
                # Lookahead: is there a propra_token within next 2 positions
                # (allowing one more connector in between)?
                lookahead = False
                k = j + 1
                steps = 0
                while k < n and steps < 2:
                    if is_propra_token(word_asts[k]):
                        lookahead = True
                        break
                    if is_connector_token(word_asts[k]):
                        k += 1
                        steps += 1
                        continue
                    break
                if lookahead:
                    span_positions.append(j)
                    j += 1
                    continue
                # No propra ahead — terminate run here, don't include connector.
                break
            # Non-propra, non-connector — terminate run.
            break

        if len(propra_positions) >= 2:
            groups.append({
                'positions':   list(propra_positions),
                'tokens':      [word_asts[k].get('plena_vorto')
                                for k in propra_positions],
                'span':        list(span_positions),
                'span_tokens': [word_asts[k].get('plena_vorto')
                                for k in span_positions],
            })
        i = j
    if groups:
        sentence_ast['multi_token_entities'] = groups


# Vortspecos we'll reclassify into via piece 2 (sentence-initial adverb
# misclassification). We DELIBERATELY restrict to 'adverbo' only:
#
# - 'substantivo' / 'adjektivo' are handled at the word level by piece 1
#   (extended capitalization guard accepts -o/-oj/-on/-ojn and -a/-aj/-an/-ajn).
# - 'verbo' would catch Einstein/Lincoln-style misclassifications by
#   parse_word (which sometimes treats foreign names as neologism verbs)
#   — but THOSE are real propra_nomos we want to keep, so excluded.
# - Function-word vortspecos (korelativo, pronomo, …) are now handled at
#   the word level by the extended correlative-suffix logic; piece 2 doesn't
#   need to repeat them.
#
# Adverbs are uniquely the case where the parser's word-level heuristic
# can't disambiguate (Esperanto adverb vs foreign name with incidental -e
# ending), so the case-marking-of-alt-subject test is the right discriminator.
_RECLASSIFIABLE_VORTSPECOS = frozenset({'adverbo'})


def _vortgrupo_kerno_or_self(node):
    if not isinstance(node, dict):
        return None
    if node.get('tipo') == 'vortgrupo':
        return node.get('kerno')
    return node


def _reanalyze_sentence_initial_misclassifications(frazo: dict) -> None:
    """Second-pass disambiguation using full Frazo AST context.

    Targets the failure mode where a sentence-initial word is tagged
    propra_nomo only because of capitalization, not because it's actually
    a name. The discriminator uses two AST signals together:

      1. The kerno's lowercase form parses cleanly as a non-propra
         Esperanto vortspeco (adverbo / substantivo / adjektivo / etc.).
         This excludes Bach/Shakespeare/Goethe whose lowercase forms
         either fail morphology (nekonata) or aren't found in DICTIONARY.

      2. There is an alternative nominative-case subject candidate
         elsewhere in the Frazo's `aliaj` (a substantivo or propra_nomo
         in nominative case). This is the case-marking discriminator:
         "Aktuale en 2008 Minesoto estis…" has Minesoto in nominative,
         so the adverb interpretation is plausible. "Shakespeare verkis
         dramojn" has only Shakespeare in nominative, so it stays
         propra_nomo.

    When both conditions hold, we relabel the kerno's vortspeco/radiko
    to match the lowercase parse. We do NOT restructure the AST (move
    the alt subject into subjekto position) because that would require
    invasive surgery on Vortgrupo / aliaj edges that downstream consumers
    rely on. The relabel alone is enough to stop the rerank from
    treating these as candidate answers.
    """
    if not isinstance(frazo, dict):
        return
    if frazo.get('tipo') != 'frazo':
        return

    subjekto = frazo.get('subjekto')
    kerno = _vortgrupo_kerno_or_self(subjekto)
    if not isinstance(kerno, dict):
        return
    if kerno.get('vortspeco') != 'propra_nomo':
        return

    pv = kerno.get('plena_vorto') or ''
    if not pv:
        return

    # Step 1: does the lowercase form parse cleanly as a non-propra word?
    lower_ast = parse_word(pv.lower())
    new_vs = lower_ast.get('vortspeco')
    if new_vs not in _RECLASSIFIABLE_VORTSPECOS:
        return

    # Bug #5 extra guards: skip demotion when the lowercase form is
    # already flagged as foreign-origin by the morphology layer.
    #
    # Signal 1 — surface orthography: `goethe` has the `th` digraph,
    # `brontë` has `ë`. Pure Esperanto adverbs never have these.
    #
    # Signal 2 — neologism / fremda_vorto kategorio: parser already
    # flagged the lowercase form as foreign-origin (Crusoe → kategorio
    # 'neologismo'). Real adverbs (`aktuale`, `krome`) have kategorio
    # None.
    #
    # If EITHER fires, this is a real propra_nomo with incidental -e
    # ending — don't demote. (`aktuale` / `krome` pass both checks
    # and remain eligible for legitimate adverb-misclassification
    # demotion when the alt-subject signal fires.)
    if _has_foreign_orthography(pv):
        return
    if lower_ast.get('kategorio') in ('neologismo', 'fremda_vorto'):
        return
    # Reanalysis-eligibility gate. The original code restricted to
    # kategorio='propranomo' to be Shakespeare-safe — but Shakespeare-style
    # cases are already excluded by Step 1 (its lowercase parses to
    # propra_nomo via foreign-letter fast-path, not adverbo). The
    # propranomo_konata-only filter was over-cautious: it blocked
    # legitimate adverbs like "Aktuale" / "Krome" when the v3 Wikipedia-
    # extended dict happened to know an Esperanto magazine of the same
    # name. We now allow propranomo_konata too, IFF Step 1 already passed
    # — Step 2 (alt-subject case-marking) is the real discriminator.
    cur_kat = kerno.get('kategorio')
    if cur_kat not in ('propranomo', 'propranomo_konata'):
        # 'propranomo_esperantigita' or other categories — don't touch.
        return

    # Step 2: is there an alternative subject candidate in `aliaj`?
    # Subject candidates are substantivo / propra_nomo / pronomo in
    # nominative case. Pronouns count because "Krome li parolis" or
    # "Anstataŭ ili venis" are pronoun-subject sentences where the
    # sentence-initial adverb is the misclassification.
    #
    # Bug #5 exception: if aliaj contains a coordinator (kaj / aŭ / sed),
    # the "alt subject" candidate is most likely a COORDINATED subject,
    # not an alternative. `Goethe kaj Schiller verkis multajn dramojn`
    # → Schiller looks like an alt subject by case-marking, but `kaj`
    # before it signals coordination. Both Goethe and Schiller should
    # remain propra_nomo subjects; don't demote Goethe to adverbo.
    aliaj = frazo.get('aliaj') or []
    has_coordinator = any(
        isinstance(item, dict)
        and item.get('vortspeco') == 'konjunkcio'
        and (item.get('radiko') or '').lower() in ('kaj', 'aŭ', 'sed', 'kvankam')
        for item in aliaj
    )
    if has_coordinator:
        return  # coordination, not alternation — keep propra_nomo

    has_alt_subject = False
    for item in aliaj:
        target = _vortgrupo_kerno_or_self(item)
        if not isinstance(target, dict):
            continue
        vs = target.get('vortspeco')
        if vs in ('substantivo', 'propra_nomo', 'pronomo'):
            # Subject candidates are nominative; pronouns by themselves
            # imply subject role when they appear bare.
            if target.get('kazo') == 'nominativo':
                has_alt_subject = True
                break

    if not has_alt_subject:
        return  # no alternative, keep propra_nomo (Shakespeare-safe)

    # Both conditions met — relabel the kerno.
    new_radiko = lower_ast.get('radiko') or kerno.get('radiko')
    kerno['vortspeco'] = new_vs
    if new_radiko:
        kerno['radiko'] = new_radiko
    kerno['kategorio'] = lower_ast.get('kategorio')
    # Mark for downstream debugging / metrics.
    kerno['_reanalyzed_from'] = 'propra_nomo'

if __name__ == '__main__':
    # Example Usage
    import json

    def pretty_print(data):
        print(json.dumps(data, indent=2, ensure_ascii=False))

    sentence = "malgrandaj hundoj vidas grandan katon"
    print(f"--- Analizante frazon: '{sentence}' ---")
    ast = parse(sentence)
    pretty_print(ast)

    print("\n--- Analizante vorton: 'resanigos' ---")
    word_ast = parse_word("resanigos")
    pretty_print(word_ast)
