"""PDF-cleanup tests. The input mimics what pypdf extracts from a real
one-column resume: glyph bullets, hard line wraps, no blank lines."""

from larpbot.ingest import clean_text

PDF_LIKE = "\n".join(
    [
        "EXPERIENCE",
        "Acme Labs Springfield, IL",
        "Research Assistant Jan 2025 - Present",
        "\x7f Built an image pipeline in Python to standardize data and support model training and",
        "evaluation.",
        "\x7f Worked with lab staff to turn research needs into reproducible software and",
        "machine-learning workflows.",
        "Widget Co Shelbyville, IL",
        "Intern Jun 2024 - Aug 2024",
        "• Shipped a dashboard used by 3 teams, combining SQL views,",
        "Tableau extracts, and Python scripts.",
        "PROJECTS",
        " Short bullet.",
    ]
)


def test_bullet_glyphs_become_dashes():
    lines = clean_text(PDF_LIKE).splitlines()
    bullets = [l for l in lines if l.startswith("- ")]
    assert len(bullets) == 4
    assert not any(g in clean_text(PDF_LIKE) for g in "\x7f•")


def test_wrapped_bullets_are_rejoined():
    lines = clean_text(PDF_LIKE).splitlines()
    assert "- Built an image pipeline in Python to standardize data and support model training and evaluation." in lines
    # continuation that starts with a capital letter, after a comma
    assert "- Shipped a dashboard used by 3 teams, combining SQL views, Tableau extracts, and Python scripts." in lines


def test_titles_and_headings_are_not_joined():
    lines = clean_text(PDF_LIKE).splitlines()
    assert "Widget Co Shelbyville, IL" in lines  # title after a finished bullet
    assert "Intern Jun 2024 - Aug 2024" in lines  # title after a title
    assert "PROJECTS" in lines  # heading after a bullet ending in "."


def test_unwrap_off_only_fixes_bullets():
    out = clean_text("• one\ntwo", unwrap=False)
    assert out == "- one\ntwo"
