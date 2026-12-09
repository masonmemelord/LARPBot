"""Split a resume (or any experience doc) into chunks for retrieval.

>>> YOUR FILE. Implement chunk_text(). Run `uv run pytest tests/test_chunking.py`.

Why this matters: retrieval can only ever return whole chunks. If a chunk
mixes two unrelated jobs, a match on one drags the other along with it.
If a chunk is a lone bullet with no context, the LLM won't know which job
it belongs to. Chunking decides what "a unit of evidence" means.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str          # the content that gets embedded and shown to the LLM
    section: str = ""  # the heading it fell under, e.g. "Experience", "Projects"

def is_heading(line: str) -> bool:
    # Checks if heading is all uppercase and not empty
    return line.isupper() and line.strip() != ""

def split_long_line(line: str, max_chars: int) -> list[str]:
    """Break one line that's longer than max_chars into pieces that each fit.

    Same packing idea as chunk_text, one level down the ladder:
    blank lines -> lines -> words -> (last resort) raw characters.
    """
    pieces = []
    current = ""
    for word in line.split():
        # Last resort: a single word longer than the limit (e.g. a huge URL)
        # gets hard-cut into max_chars slices.
        while len(word) > max_chars: #edge case
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]

        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:  # +1 for the space
            current += " " + word
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = 500) -> list[Chunk]:
    """Split `text` into Chunks.

    Contract (the tests check these):
      1. Every chunk's text is non-empty and at most `max_chars` long.
      2. Nothing is lost: every word in `text` appears in some chunk's
         text or section.
      3. Each chunk's `section` is the resume heading it sits under
         (e.g. text under "PROJECTS" gets a section containing "projects",
         case-insensitive). Text before any heading gets section "".

    Everything else (where to cut, whether to overlap, how to spot a
    heading) is your design decision.
    """

    if not text:
        return []
    else:
        # Split the text into lines and initialize variables
        lines = text.splitlines()
        chunks = []
        current_section = ""
        current_chunk = ""
        prev_was_bullet = False  # was the previous non-blank line a "- " bullet?

        for line in lines:
            stripped_line = line.strip()

            if not stripped_line: #if line is empty
                if current_chunk: #save the current chunk (since it'd be the end of it)
                    chunks.append(Chunk(text=current_chunk.strip(), section=current_section))
                    current_chunk = ""
                prev_was_bullet = False
                continue  # Skip empty lines

            # Check if the line is a heading
            if is_heading(stripped_line):
                # If there's an existing chunk, save it before changing section
                if current_chunk:
                    chunks.append(Chunk(text=current_chunk.strip(), section=current_section))
                    current_chunk = ""
                current_section = stripped_line.lower()  # Store section in lowercase
                prev_was_bullet = False
            else:
                # Entry boundary: a non-bullet line right after a bullet line
                # starts a new job/project (PDF text has no blank lines between
                # entries). Save the finished entry, then fall through and add
                # this line as the start of the next one.
                is_bullet = stripped_line.startswith("- ")
                if prev_was_bullet and not is_bullet and current_chunk:
                    chunks.append(Chunk(text=current_chunk.strip(), section=current_section))
                    current_chunk = ""
                prev_was_bullet = is_bullet

                # Add the line to the current chunk if it fits
                if len(current_chunk) + len(stripped_line) + 1 <= max_chars:
                    current_chunk += stripped_line + "\n"
                else:
                    # Chunk is full: always save it first, so nothing is lost
                    if current_chunk:
                        chunks.append(Chunk(text=current_chunk.strip(), section=current_section))

                    if len(stripped_line) <= max_chars:
                        # The line fits on its own: it starts the next chunk
                        current_chunk = stripped_line + "\n"
                    else:
                        # The line is too long by itself: cut it into word-packed pieces.
                        # Save every piece but the last; the last one starts the next chunk
                        # so following lines can still join it.
                        pieces = split_long_line(stripped_line, max_chars)
                        for piece in pieces[:-1]:
                            chunks.append(Chunk(text=piece, section=current_section))
                        current_chunk = pieces[-1] + "\n"

        # Add any remaining chunk after the loop
        if current_chunk:
            chunks.append(Chunk(text=current_chunk.strip(), section=current_section))

        return chunks