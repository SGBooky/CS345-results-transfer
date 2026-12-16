"""Amazon Health & Personal Care review sentiment classification."""

__version__ = "0.1.0"

# Binary labels: 3-star (neutral) reviews are discarded in preprocess.
LABEL_NAMES: dict[int, str] = {
    0: "negative",
    1: "positive",
}

STAR_TO_LABEL: dict[int, int] = {
    1: 0,
    2: 0,
    # 3-star omitted on purpose (course mandate: binary)
    4: 1,
    5: 1,
}
