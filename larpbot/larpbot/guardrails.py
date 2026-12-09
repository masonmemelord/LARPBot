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

