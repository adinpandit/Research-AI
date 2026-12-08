import re

MAX_SOURCE_CONTENT_CHARS = 100_000

def clean_extracted_content(content: str | None) -> str:

    if not content:
        return ""

    # Remove null characters
    content = content.replace("\x00", "")

    # Normalize Windows and Mac line endings
    content = content.replace("\r\n", "\n")
    content = content.replace("\r", "\n")

    # Remove trailing spaces from each line
    lines = [
        line.strip()
        for line in content.splitlines()
    ]

    content = "\n".join(lines)

    # Replace excessive blank lines with at most two
    content = re.sub(
        r"\n{3,}",
        "\n\n",
        content,
    )

    # Remove excessive spaces
    content = re.sub(
        r"[ \t]{2,}",
        " ",
        content,
    )

    return content.strip()


def truncate_content(
    content: str,
    max_chars: int = MAX_SOURCE_CONTENT_CHARS,
) -> tuple[str, bool]:

    if len(content) <= max_chars:
        return content, False

    return content[:max_chars], True


def count_words(content: str) -> int:

    return len(
        re.findall(r"\b[\w'-]+\b", content)
    )


def process_extracted_content(
    content: str | None,
) -> dict:

    cleaned_content = clean_extracted_content(content)

    truncated_content, was_truncated = truncate_content(
        cleaned_content
    )

    return {
        "content": truncated_content,
        "word_count": count_words(truncated_content),
        "character_count": len(truncated_content),
        "was_truncated": was_truncated,
    }