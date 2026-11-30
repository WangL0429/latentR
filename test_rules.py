from latentr.rules import parse_choice


def test():
    assert parse_choice(
        "Chess", "Pick\nA: x\nB: y\nC: z\nD: w", "The best move for White to play is B."
    ) == ("ABCD", "B")
    assert parse_choice(
        "Maze", "Pick\n(A) x\n(B) y\n(C) z\n(D) w\n(E) p", "The correct option is E."
    ) == ("ABCDE", "E")
    assert parse_choice("Visual Jigsaw", "Choose the correct set", "D") == ("ABCD", "D")
    assert parse_choice("Other", "How many dots?", "3") is None
    assert parse_choice("Maze", "(A) x\n(C) z", "C") is None
    assert parse_choice("Other", "(A) x\n(B) y", "A or B") is None
    assert parse_choice("Tetris", "Pick one", "E") is None
    assert parse_choice(
        "Other", "Options:\n1) x\n2) y\n3) z", "The answer is option 2"
    ) == ("123", "2")
    assert (
        parse_choice(
            "Multi-Hop Objects Counting",
            "Apply these steps:\n1. remove red\n2. add blue\nHow many?",
            "1",
        )
        is None
    )


if __name__ == "__main__":
    test()
