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
build building built make making results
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


# What a posting asks for -> words in the candidate's files that show it.
# One way only: "A/B testing" shows experiment design, but a resume that says
# "experiment design" hasn't shown A/B testing. Keep entries concrete: a loose
# pair ("monitor" <- "dashboard") would let a requirement pass that wasn't met.
# Keys match on word endings like everything else ("evaluation" = "evaluate").
# Phrases match whole words, plus a plural/verb ending ("kpi" finds "KPIs").
RELATED = {
    "experiment design": ["a/b test", "ab test", "split test", "controlled experiment",
                          "randomized trial", "hypothesis test"],
    "experimentation": ["a/b test", "ab test", "split test", "controlled experiment"],
    "metrics": ["kpi", "okr"],
    "evaluation": ["accuracy", "precision", "recall", "f1", "auc", "roc", "cross-validation",
                   "rmse", "mae", "holdout"],
    "train": ["regression", "classifier", "random forest", "gradient boosting", "xgboost",
              "neural network", "fine-tune", "fine-tuning", "forecasting model"],
    "pipelines": ["airflow", "etl", "elt", "dagster", "prefect", "luigi", "dbt", "kafka", "spark"],
    "deploy": ["shipped", "launched", "in production"],
    "monitor": ["alerting", "observability", "drift detection", "grafana", "datadog", "prometheus"],
    "explain": ["presented", "presentation"],
    "stakeholders": ["managers", "vp", "executive", "leadership", "director", "clients"],
    "non-technical": ["managers", "vp", "executive", "leadership", "director", "clients"],
    "cloud": ["aws", "gcp", "azure", "amazon web services", "google cloud", "ec2", "s3", "cloud run"],
    "docker": ["container", "kubernetes", "k8s"],
    "ml library": ["scikit-learn", "pytorch", "tensorflow", "keras", "xgboost", "lightgbm"],
    "sql": ["postgres", "postgresql", "mysql", "sqlite", "bigquery", "snowflake", "redshift"],
    "python": ["pandas", "numpy", "scikit-learn", "pytorch", "tensorflow"],
    "healthcare": ["hospital", "clinic", "clinical", "patient", "medical", "ehr"],
}

_RELATED_PATTERNS = {
    concept: [re.compile(r"(?<![a-z0-9])" + re.escape(p) + r"(?:s|es|d|ed|ing)?(?![a-z0-9])")
              for p in phrases]
    for concept, phrases in RELATED.items()
}


class Vocabulary(set):
    """The words of some texts, plus `shown`: each RELATED concept the texts
    show, mapped to the words that show it ({"metrics": ["kpis"]})."""

    def __init__(self, *args):
        super().__init__(*args)
        self.shown: dict[str, list[str]] = {}


def vocabulary(texts) -> Vocabulary:
    vocab = Vocabulary()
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
        for concept, patterns in _RELATED_PATTERNS.items():
            for pattern in patterns:
                for m in pattern.finditer(lowered):
                    found = vocab.shown.setdefault(concept, [])
                    if m.group() not in found:
                        found.append(m.group())
    return vocab


def _concept_spans(term_words: list[str], concept: str) -> list[range]:
    """Where `concept`'s words appear, in order, among `term_words`."""
    cw = words(concept)
    return [range(i, i + len(cw)) for i in range(len(term_words) - len(cw) + 1)
            if all(same_word(a, b) for a, b in zip(term_words[i:i + len(cw)], cw))]


def related_shown(term: str, vocab: set[str]) -> dict[str, list[str]]:
    """The RELATED concepts in `term` that `vocab`'s texts show, with the words
    that show them: "experiment design" -> {"experiment design": ["a/b testing"]}."""
    shown = getattr(vocab, "shown", {})
    term_words = words(term)
    return {c: found for c, found in shown.items() if _concept_spans(term_words, c)}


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
    """The content words of `term` that never appear in `vocab`, and aren't
    part of a RELATED concept the vocabulary's texts show."""
    term_words = words(term)
    covered = {i for c in getattr(vocab, "shown", {}) for span in _concept_spans(term_words, c) for i in span}
    return [w for i, w in enumerate(term_words) if i not in covered and not has_word(vocab, w)]


def mentions(text: str, word: str) -> bool:
    return any(same_word(word, w) for w in words(text))
