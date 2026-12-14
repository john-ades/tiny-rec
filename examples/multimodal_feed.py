"""The same item can have image, audio and text parts from different models."""

from examples.hybrid_search import search


def feature(name, row):
    return {"name": name, "type": "dense", "space_id": name + "-v1", "vector": row}


if __name__ == "__main__":
    picture = feature("image", [0, 1])
    music = feature("audio", [1, 0, 0])
    caption = feature("text", [0, 1, 0, 1])
    search(
        {
            "clip": [picture, music, caption],
            "photo": [picture, feature("text", [1, 0, 0, 0])],
            "recording": [feature("audio", [0, 0, 1])],
        },
        [picture, music, caption],
        space_weights={"image-v1": 2, "audio-v1": 2, "text-v1": 1},
    )
