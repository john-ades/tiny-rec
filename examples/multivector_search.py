"""Two query rows can match different passage rows. Use real token matrices in an app."""

from examples.hybrid_search import search


def tokens(rows):
    return {
        "name": "passage",
        "type": "multivector",
        "space_id": "demo-tokens-v1",
        "vectors": rows,
    }


if __name__ == "__main__":
    search(
        {
            "both": [tokens([[0, 1], [1, 0], [-1, 0]])],
            "one": [tokens([[1, 0]])],
            "neither": [tokens([[-1, 0], [0, -1]])],
        },
        [tokens([[1, 0], [0, 1]])],
    )
