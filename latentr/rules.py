import re

GOLD = re.compile(
    r"(?:(?:the (?:correct |final )?(?:answer|option|choice) is|the best move for (?:white|black) to play is)\s+)?(?:option\s+)?\(?([a-h1-9])\)?[.!]?",
    re.I,
)
LABEL = re.compile(r"^\s*(?:\(([A-H1-9])\)|([A-H1-9])\s*[:.)])\s*(?=\S)", re.M)


def parse_choice(task, question, answer):
    match = GOLD.fullmatch(answer.strip())
    if not match:
        return None
    gold = match[1].upper()
    labels = "".join(a or b for a, b in LABEL.findall(question))
    if labels and labels[0].isdigit():
        options = re.split(
            r"(?im)^\s*(?:answer\s+)?(?:options|choices)\s*:\s*", question, maxsplit=1
        )
        if len(options) != 2:
            return None
        labels = "".join(a or b for a, b in LABEL.findall(options[1]))
    if not labels and task in {"Visual Jigsaw", "Tetris"}:
        labels = (
            "ABCD"  # These task layouts render the four lettered options in the image.
        )
    if len(labels) < 2 or not (
        "ABCDEFGH".startswith(labels) or "123456789".startswith(labels)
    ):
        return None
    return (labels, gold) if gold in labels else None
