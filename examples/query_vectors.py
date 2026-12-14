"""Use an uploaded photo as a temporary query. Only the catalog items are published."""

from examples.hybrid_search import search

if __name__ == "__main__":
    space = "photos-v1"
    search(
        {
            "sunset": [{"name": "cover", "space_id": space, "vector": [1, 0]}],
            "forest": [{"name": "cover", "space_id": space, "vector": [0, 1]}],
        },
        [{"space_id": space, "vector": [0.95, 0.05]}],
    )
