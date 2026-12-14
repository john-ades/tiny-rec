"""Optional host-side IBM Granite example. Install the granite group."""

import numpy as np

GRANITE = "ibm-granite/granite-embedding-97m-multilingual-r2"
REVISION = "d0638e6c9b1f30388df3fd3187951b547c422883"


class GraniteEncoder:
    dimensions = 384
    space_id = f"{GRANITE}@{REVISION}/cls-l2-512"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from tokenizers import Tokenizer

        def artifact(name):
            # A pinned local model must remain usable with no network.
            try:
                return hf_hub_download(
                    GRANITE, name, revision=REVISION, local_files_only=True
                )
            except LocalEntryNotFoundError:
                return hf_hub_download(GRANITE, name, revision=REVISION)

        self.tokenizer = Tokenizer.from_file(artifact("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            artifact("onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts) -> np.ndarray:
        result = []
        for start in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch(texts[start : start + 8])
            feed = {
                "input_ids": np.asarray([x.ids for x in batch], dtype=np.int64),
                "attention_mask": np.asarray(
                    [x.attention_mask for x in batch], dtype=np.int64
                ),
            }
            hidden = np.asarray(self.session.run(["last_hidden_state"], feed)[0])
            cls = hidden[:, 0, :]
            result.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return (
            np.concatenate(result) if result else np.empty((0, 384), dtype=np.float32)
        )


if __name__ == "__main__":
    import json

    encoder = GraniteEncoder()
    print(
        json.dumps(
            {
                "revision": 1,
                "parts": [
                    {
                        "type": "dense",
                        "name": "title",
                        "space_id": encoder.space_id,
                        "vector": encoder.encode(["Growing tomatoes"])[0].tolist(),
                    }
                ],
            }
        )
    )
