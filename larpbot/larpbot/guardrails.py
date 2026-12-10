import re
def find_unsupported_numbers(output: str, sources: list[str]) -> list[str]:
    """Return numbers in `output` that don't appear as standalone numbers in any source."""
    unsupported = set(re.findall(r'\b\d+\b', output))
    for source in sources:
        source_numbers = set(re.findall(r'\b\d+\b', source))
        unsupported -= source_numbers
    return sorted(list(unsupported))

def find_unsupported_urls(output: str, sources: list[str]) -> list[str]:
    """Return URLs in `output` that don't appear in any source."""
    url_pattern = r'https?://[^\s]+'
    source_text = [source.lower() for source in sources]
    unsupported = set()

    for url in re.findall(url_pattern, output, flags=re.IGNORECASE):
        cleaned = re.sub(r'[.,;:!?)]*$', '', url)
        normalized = cleaned
        normalized = re.sub(r'^https?://', '', normalized, flags=re.IGNORECASE)
        normalized = re.sub(r'^www\.', '', normalized, flags=re.IGNORECASE)
        normalized = normalized.rstrip('/').lower()
        if normalized and not any(normalized in source for source in source_text):
            unsupported.add(cleaned)

    return sorted(unsupported)

def find_missing_entries(output: str, titles: list[str], threshold: float = 0.5) -> list[str]:
    """Return the titles whose capitalized words mostly don't appear in `output`."""
    missing = []
    output_words = set(re.findall(r'\b\w+\b', output.lower()))
    for title in titles:
        capitalized_words = re.findall(r'\b[A-Z]\w*\b', title) #finds all capitalized words first in title
        title_words = [word.lower() for word in capitalized_words] #lowercases all words in title tooutput match
        if not title_words:
            continue
        match_count = sum(1 for word in title_words if word in output_words) #adds matches between title and output
        if match_count / len(title_words) < threshold: 
            missing.append(title)
    return missing

def over_limit(text: str, limit: int, unit: str = "words") -> int:
    """How far `text` is over `limit`: 0 if within it. `unit` is "words" or "chars"."""
    if unit == "words":
        count = len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", text))
    elif unit == "chars":
        count = len(text)
    else:
        raise ValueError("unit must be 'words' or 'chars'")
    return max(0, count - limit)