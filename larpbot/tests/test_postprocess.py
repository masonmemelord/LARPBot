from larpbot.postprocess import (
    clean, entry_titles, format_warnings, length_warnings, split_parts, strip_evidence_ids,
    warnings, with_header,
)


def test_strips_evidence_ids_leaked_into_prose():
    text = "I partnered with researchers (evidence E3) and shipped tools [E1, E4]."
    assert strip_evidence_ids(text) == "I partnered with researchers and shipped tools."


def test_critique_keeps_its_citations():
    assert clean("critique", "Strong Python [E2].") == "Strong Python [E2]."
    assert clean("cover_letter", "Strong Python [E2].") == "Strong Python."


def test_fills_name_placeholder():
    assert clean("cover_letter", "Sincerely,\n[Your Name]", "Jordan Rivera") == "Sincerely,\nJordan Rivera"


def test_leaves_placeholder_when_no_name_given():
    assert clean("cover_letter", "Sincerely,\n[Your Name]", "") == "Sincerely,\n[Your Name]"


def test_flags_invented_metric_but_not_list_numbering():
    text = "1. Built a pipeline\n2. Reached 92% accuracy"
    found = warnings(text, ["Built a pipeline."])
    assert len(found) == 1 and "92" in found[0]


def test_flags_unsupported_link_and_leftover_placeholder():
    text = "Hi [Hiring Manager], see https://made-up.example/course and [my site](https://jr.dev)."
    found = warnings(text, ["jr.dev"])
    assert any("made-up.example" in w for w in found)
    assert any("[Hiring Manager]" in w for w in found)
    assert not any("jr.dev" in w for w in found)
    assert not any("[my site]" in w for w in found)  # a Markdown link isn't a placeholder


def test_citations_are_not_placeholders():
    assert warnings("Strong Python [E2].", ["Python"]) == []


def test_strips_intro_and_markdown_fence():
    raw = "Here's a concise, targeted resume:\n\n```markdown\n# Jordan Rivera\n- Built X\n```\nHope this helps!"
    assert clean("resume", raw) == "# Jordan Rivera\n- Built X"


def test_strips_intro_line_before_first_heading():
    assert clean("resume", "Sure! Here it is.\n\n# Jordan Rivera\nAustin") == "# Jordan Rivera\nAustin"


def test_keeps_text_that_starts_without_a_heading():
    text = "Dear Hiring Team,\nI built a forecaster.\n\n## Why this company?\nBecause."
    assert clean("cover_letter", text) == text


def test_entry_titles_come_from_entry_sections_only():
    resume = (
        "Jordan Rivera\nAustin, TX\n\nSUMMARY\nAnalyst.\n\n"
        "EXPERIENCE\nData Analyst, Northwind (2023)\n- Built a forecaster.\n\n"
        "PROJECTS\nTrailMix | Python, Gradio\n- Recommender.\n\n"
        "SKILLS\nPython, SQL"
    )
    assert entry_titles(resume, 500) == ["Data Analyst, Northwind (2023)", "TrailMix"]


def test_flags_dropped_entry_in_resume():
    found = warnings("# Jordan\n**TrailMix**", ["anything"], ["Data Analyst, Northwind (2023)", "TrailMix"])
    assert len(found) == 1 and "Northwind" in found[0]


def test_keeps_only_text_between_rules():
    raw = "Here's the tailored resume:\n\n---\n\n## Summary\nAnalyst.\n\n---\n\n### Key notes:\n1. No invented facts."
    assert clean("resume", raw) == "## Summary\nAnalyst."


def test_cuts_rationale_after_a_single_rule():
    raw = "## Skills\nPython\n\n---\n\n### Key Rationale for Alignment\n- 100% compliance."
    assert clean("resume", raw) == "## Skills\nPython"


def test_keeps_resume_content_after_a_single_rule():
    raw = "## Experience\nAnalyst\n\n---\n\n## Education\nB.S. Statistics"
    assert clean("resume", raw) == raw


def test_real_header_replaces_whatever_the_model_wrote():
    resume = "Jordan Rivera\nAustin, TX | jr@example.com\n\nSUMMARY\nAnalyst."
    text = clean("resume", "# John Doe\njohn@email.com\n\n## Summary\nAnalyst.")
    assert with_header(text, resume) == "Jordan Rivera  \nAustin, TX | jr@example.com\n\n## Summary\nAnalyst."


def test_fills_bare_name_placeholder():
    assert clean("cover_letter", "Best,\n[Name]", "Jordan Rivera") == "Best,\nJordan Rivera"


def test_splits_cover_letter_without_its_heading():
    text = "Dear team,\nI build things.\n\nWhy this company?\nMission.\n\nTell us about a challenge you overcame:\nSTAR."
    assert split_parts(text, ["cover letter", "why this company", "challenge"]) == {
        "cover letter": "Dear team,\nI build things.",
        "why this company": "Mission.",
        "challenge": "STAR.",
    }


def test_body_line_starting_with_a_part_name_is_not_a_heading():
    text = "## Email to the hiring manager\nEmail: jr@example.com\nHi there."
    assert split_parts(text, ["linkedin", "email", "follow-up"]) == {
        "email": "Email: jr@example.com\nHi there."
    }


def test_flags_linkedin_note_over_300_chars():
    text = ("## LinkedIn connection note\n" + "x" * 313 + "\n\n## Email to the hiring manager\nShort."
            "\n\n## Follow-up (one week after applying)\nShort.")
    found = length_warnings("outreach", text)
    assert len(found) == 1 and "13 chars" in found[0]


def test_only_limited_parts_are_measured():
    long = " ".join(["word"] * 400)
    text = f"Dear team, short.\n\nWhy this company?\n{long}\n\n## Tell us about a challenge you overcame\nSTAR."
    assert length_warnings("cover_letter", text) == []


def test_missing_part_is_reported_instead_of_miscounted():
    # No follow-up heading: its text would be counted as part of the email.
    text = "## LinkedIn connection note\nHi.\n\n## Email to the hiring manager\n" + "word " * 200
    assert length_warnings("outreach", text) == [
        "Couldn't find the follow-up part(s): check that every part is there."
    ]


def test_strips_self_reported_counts():
    raw = "### LinkedIn Note (210 characters)\nHi.\n\n### Email (~98 words)\nHello."
    assert clean("outreach", raw) == "### LinkedIn Note\nHi.\n\n### Email\nHello."


def test_sections_without_limits_are_skipped():
    assert length_warnings("resume", "## Summary\nAnalyst.") == []
    assert length_warnings("critique", "## Strengths\nPython [E2].") == []


def test_clean_output_has_no_warning_block():
    assert format_warnings([]) == ""


def test_drops_leaked_verified_matches_section():
    from larpbot.postprocess import clean
    text = "## Skills\nPython\n\n## Verified Matches\n- SQL -> \"SQL\"\n\n## Education\nB.S."
    out = clean("resume", text)
    assert "Verified" not in out and "## Education" in out and "Python" in out


def test_drops_leaked_matches_without_a_heading():
    text = "## Skills\nPython\n\n---\n*VERIFIED MATCHES*\n- SQL: \"SQL\""
    assert clean("resume", text) == "## Skills\nPython"


def test_header_repeated_at_the_bottom_is_removed():
    from larpbot.postprocess import with_header
    out = with_header("## Skills\nPython\n\nJo Doe\njo@example.com", "Jo Doe\njo@example.com\n\nSKILLS\nPython")
    assert out.count("Jo Doe") == 1 and out.count("jo@example.com") == 1
