"""Only the host knows the term vocabulary and computes the weights."""

from examples.hybrid_search import search


def terms(weights):
    return {
        "name": "terms",
        "type": "sparse",
        "space_id": "catalog-tfidf-v1",
        "indices": list(weights),
        "values": list(weights.values()),
    }


if __name__ == "__main__":
    search(
        {
            "adapter": [terms({32: 0.5, 900000001: 2.5})],
            "plug": [terms({32: 0.7})],
            "cord": [terms({147: 2.0})],
        },
        [terms({900000001: 1.0})],
    )
