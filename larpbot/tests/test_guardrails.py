from larpbot.guardrails import find_unsupported_numbers, find_unsupported_urls, find_missing_entries, over_limit
def test_flags_percentage_missing_from_sources():
    assert find_unsupported_numbers("The match rate was 92%.", ["No match rate listed."]) == ["92"]

def test_does_not_flag_number_present_in_sources():
    assert find_unsupported_numbers("Experience: 100+ projects", ["Completed 100+ projects."]) == []

def test_ignores_number_embedded_in_word():
    assert find_unsupported_numbers("Used YOLOv8 for detection.", []) == []

def test_standalone_number_is_not_matched_inside_a_word():
    assert find_unsupported_numbers("Used 3 tools.", ["Experience with 3proxy."]) == ["3"]

def test_output_without_numbers_returns_empty_list():
    assert find_unsupported_numbers("No numeric details provided.", ["Also no numbers."]) == []

def test_number_in_posting_source_is_supported():
    sources = ["Resume: managed a team.", "Posting: requires 2024 certification."]
    assert find_unsupported_numbers("I meet the 2024 certification requirement.", sources) == []
    
def test_unsupported_urls():
    output = "Check out https://example.com and http://test.org for more info."
    sources = ["Visit https://example.com for details.", "No links here."]
    assert find_unsupported_urls(output, sources) == ["http://test.org"]

def test_bare_domain_in_source_supports_full_url():
    assert find_unsupported_urls("See https://masonmitchell.dev.", ["masonmitchell.dev"]) == []

def test_unsupported_url_in_parentheses_strips_trailing_punctuation():
    assert find_unsupported_urls("See (https://example.com/path).", []) == ["https://example.com/path"]

def test_unsupported_numbers_are_sorted():
    assert find_unsupported_numbers("92 and 47", []) == ["47", "92"]

def test_output_without_urls():
    assert find_unsupported_urls("No links here.", ["Also no links."]) == []

def test_reformatted_titles():
    output = "The quick brown fox jumps over the lazy dog."
    titles = ["Quick Brown Fox", "Lazy Dog", "Missing Title"]
    assert find_missing_entries(output, titles) == ["Missing Title"]

def test_empty_titles():
    output = "Some content here."
    titles = ["", "   "]
    assert find_missing_entries(output, titles) == []

def test_title_with_description_only_needs_its_name():
    output = "**TrailMix**\n- Built a content-based app"
    titles = ["TrailMix - hiking trail recommender"]
    assert find_missing_entries(output, titles) == []


def test_degree_change():
    output = "Bachelor of Science in Computer Science"
    titles = ["B.S. Statistics, University of Texas at Austin (2023)"]
    assert find_missing_entries(output, titles) == ["B.S. Statistics, University of Texas at Austin (2023)"]

def test_location_change():
    output = "I have experience in New York and Los Angeles."
    titles = ["New York", "Los Angeles", "Chicago"]
    assert find_missing_entries(output, titles) == ["Chicago"]

def test_missing_titles():
    output = "This is a sample output."
    titles = ["Sample Output", "Another Title"]
    assert find_missing_entries(output, titles) == ["Another Title"]

def test_two_missing_titles():
    output = "This is a sample output."
    titles = ["Sample Output", "Another Title", "Yet Another Title"]
    assert find_missing_entries(output, titles) == ["Another Title", "Yet Another Title"]

def test_at_limit():
    text = "This is a test."
    assert over_limit(text, 4) == 0  # 4 words, at limit

def test_under_limit():
    text = "This is a test."
    assert over_limit(text, 5) == 0  # 4 words, under limit of 5

def test_over_limit():
    text = "Hello world!"
    assert over_limit(text, 0) == 2  # 2 words over limit of 0

def test_chars_over_limit():
    text = "abcdef"
    assert over_limit(text, 4, unit="chars") == 2 

def test_special_chars():
    text = "don't use scikit-learn"
    assert over_limit(text, 4) == 0  # 4 words, at limit

def test_bad_unit():
    text = "test"
    try:
        over_limit(text, 4, unit="lines")
    except ValueError as e:
        assert str(e) == "unit must be 'words' or 'chars'"
    else:
        assert False, "Expected ValueError for invalid unit"
