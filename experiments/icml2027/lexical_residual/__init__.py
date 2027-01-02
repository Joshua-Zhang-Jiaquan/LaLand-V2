"""A frozen lexical reader with a six-coefficient adjustment on existing postings."""

ARMS = ("aligned", "rotated", "control")
FOLDS = {"L_even": tuple(range(0, 192, 2)), "L_odd": tuple(range(1, 192, 2))}


def opposite(row):
    """Only the lexical offsets depend on continuation labels upstream."""
    if type(row) is not int or not 0 <= row < 240:
        raise ValueError("invalid training partition")
    if row >= 192:
        return "L"
    return "L_even" if row % 2 else "L_odd"
