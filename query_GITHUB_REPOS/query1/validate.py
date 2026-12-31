import re

GROUND_TRUTH = 18 / 160  # copyright READMEs / READMEs of repositories without Python


def proportions(text):
    """Yield each proportion in text: a decimal, a percentage, or a fraction."""
    for number, percent in re.findall(r"(?<![\d.])(\d*\.\d+|\d+)(?:\s*(%|percent))?", text):
        yield float(number) / 100 if percent else float(number)
    for part, total in re.findall(r"(?<![\d.])(\d+)\s*(?:/|out of|of)\s*(\d+)(?![\d.])", text):
        if int(total):
            yield int(part) / int(total)


def validate(llm_output: str):
    """
    Validate LLM output:
    - Ground truth is 0.1125 (18 of 160 README.md files)
    - Accept if any proportion in LLM output rounds to 0.1125 at 4 decimals.
      Nearby readings of the question give 0.1111, 0.1221 and 0.1232.
    """
    for value in proportions(llm_output):
        if abs(value - GROUND_TRUTH) < 0.00005:
            return True, f"Found matching value: {value} ~ {GROUND_TRUTH}"
    return False, f"No value in LLM output rounds to {GROUND_TRUTH}"
