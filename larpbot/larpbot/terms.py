"""Word-level matching between the posting and the candidate's own files.

Both the critique and the fabrication guard ask the same question: does the
candidate ever mention this word? A 4B model will happily copy "Postgres" or
"healthcare" from the posting into a claim about the candidate, so code checks
every such word against what the candidate actually gave us.

Matching is loose on endings ("deploy" = "deployed" = "deployment",
"classifier" = "classification") and knows a few short forms ("ML" = "machine
learning"), so true experience isn't flagged.
"""

import re

# Words that say nothing about a specific skill. A requirement like "Hands-on
# experience with X" should be judged on X, not on "hands-on" or "experience".
STOPWORDS = set("""
a an and or the of to in on for with by at from as into onto via per our your
their its this that these those is are be been being was were will would can
could should may might must you we they it he she i me us them who what which
when where how why all any some each every other more most such than then also
not no nor only own same so too very just about over under within without
across up out off again further once here there both few many much new etc
experience experienced years year ability able strong solid good great excellent
knowledge understanding familiarity familiar comfort comfortable proficiency
proficient skills skill work working worked hands-on hands bonus plus nice
similar related relevant including include includes like using use used
least minimum preferred required requirement requirements responsibilities
team teams role job candidate ideal looking join you'll we're you're help
build building built make making
""".split())

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.'\-]*[a-z0-9+#]|[a-z0-9]")


def words(text: str) -> list[str]:
    """Content words of `text`, lowercased. Slashes split ("precision/recall"),
    hyphens don't ("scikit-learn", "no-shows")."""
    found = []
    for token in _TOKEN.findall(text.lower().replace("/", " ")):
        token = token.strip(".'-")
        if len(token) < 2 or token in STOPWORDS or not re.search(r"[a-z]", token):
            continue
        found.append(token)
    return found


# Short forms a posting uses for words a resume spells out (and the reverse).
ABBREVIATIONS = {
    "ml": "machine learning", "ai": "artificial intelligence", "nlp": "natural language processing",
    "aws": "amazon web services", "gcp": "google cloud", "ci": "continuous integration",
    "etl": "extract transform load", "bi": "business intelligence", "llm": "large language model",
}


def vocabulary(texts) -> set[str]:
    vocab = set()
    for text in texts:
        if not text:
            continue
        vocab.update(words(text))
        lowered = " ".join(text.lower().split())
        for short, long in ABBREVIATIONS.items():
            if long in lowered:
                vocab.add(short)
            elif short in vocab:
                vocab.update(long.split())
    return vocab


# Endings that don't change what a word is about: "deploy" / "deployed" /
# "deployment", "classifier" / "classification". "health" vs "healthcare" is
# not an ending, so those stay different words.
SUFFIXES = {
    "", "s", "es", "ed", "d", "ing", "er", "ers", "or", "ors", "ion", "ions", "ation", "ations",
    "cation", "ment", "ments", "al", "ally", "ly", "ity", "ies", "y", "e", "ic", "ical", "ics",
    "ist", "ists", "ive", "ql",
}


def same_word(a: str, b: str) -> bool:
    """Equal, or the same stem (5+ letters) with a different ending."""
    if a == b:
        return True
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    if common < 5:
        return False
    return a[common:] in SUFFIXES and b[common:] in SUFFIXES


def has_word(vocab: set[str], word: str) -> bool:
    return word in vocab or any(same_word(word, v) for v in vocab)


def missing_words(term: str, vocab: set[str]) -> list[str]:
    """The content words of `term` that never appear in `vocab`."""
    return [w for w in words(term) if not has_word(vocab, w)]


def mentions(text: str, word: str) -> bool:
    return any(same_word(word, w) for w in words(text))
