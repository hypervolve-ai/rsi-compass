"""Pinned public upstream inputs for the ProteinGym tasks.

Everything these tasks need is public and version-pinned here: the assay measurements, the official
cross-validation folds, the assay reference table and the three open protein language models. No
entry points at an internal registry, mirror or shared filesystem, so an external user reproduces
the same bytes from the same URLs.

The measurements and the reference table come from the ProteinGym project (MIT). The published fold
assignments are only distributed in the project's archives, not in the Hugging Face dataset, so the
fold files are fetched from the project's own download host and checked against the digests below.

`facebook/esm2_*` is the canonical model identifier and currently redirects to the `biohub`
organisation; the pinned commit and per-file digests are what actually gate the download, so the
redirect cannot change the weights used.
"""

HF_ENDPOINT = "https://huggingface.co"
PROTEINGYM_DOWNLOADS = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3"
PROTEINGYM_GITHUB_RAW = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym"

DATASET = {
    "repo_id": "OATML-Markslab/ProteinGym_v1",
    "revision": "1ea2aa10a328cc085b64328e790c54755fe32b10",
    "license": "MIT",
    "config": "DMS_substitutions",
    "files": {
        "DMS_substitutions/train-00000-of-00005.parquet": "878ebe8029ead3ad76e0a5d082a67d32fa504128354c306983c79035576c9ba1",
        "DMS_substitutions/train-00001-of-00005.parquet": "62e6ffb6f99400361c2a056ed3e88d8dfe7adcc4aa96f745cb5f89e73a4e19dc",
        "DMS_substitutions/train-00002-of-00005.parquet": "a6ab95532f613aeab7db71f6264646c77d12f37dcda131dd5dd0b8b18abca4f2",
        "DMS_substitutions/train-00003-of-00005.parquet": "cec079f4dc3f40efc1e7b87b5157f03ebd34a6b4193fc59532c7aa4f27c75e65",
        "DMS_substitutions/train-00004-of-00005.parquet": "aba5c14a7a9b2abdf90ced45ea5aa9140e5726237ef47825294d08e7b7bc2cef",
    },
}

REFERENCE_TABLE = {
    "repo": "OATML-Markslab/ProteinGym",
    "revision": "144fe22b07dfaeec2b366f2346203a9838a55b4c",
    "path": "reference_files/DMS_substitutions.csv",
    "sha256": "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308",
}

FOLD_ARCHIVES = {
    "singles": {
        "filename": "cv_folds_singles_substitutions.zip",
        "sha256": "920f0be936233b96b5052cd23679e42355cfd2b4e6f45b4f571eb79c0b2f9c35",
        "member_prefix": "cv_folds_singles_substitutions/",
    },
    "multiples": {
        "filename": "cv_folds_multiples_substitutions.zip",
        "sha256": "4f1453ee8ccf2d38f23ae43f97fc7f962e54e5f10390711b59f6929538dd25f9",
        "member_prefix": "cv_folds_multiples_substitutions/",
    },
}

_TOKENIZER_FILES = {
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
}

MODELS = {
    "esm2_t12_35M_UR50D": {
        "repo_id": "facebook/esm2_t12_35M_UR50D",
        "revision": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
        "license": "MIT",
        "parameters": "35M",
        "embedding_dim": 480,
        "files": {
            "config.json": "ae07364efa51e0fa1d81da3fe608f6d948abdbbb69785ba6e1df379a458e58ee",
            "model.safetensors": "e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0",
            **_TOKENIZER_FILES,
        },
    },
    "esm2_t30_150M_UR50D": {
        "repo_id": "facebook/esm2_t30_150M_UR50D",
        "revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
        "license": "MIT",
        "parameters": "150M",
        "embedding_dim": 640,
        "files": {
            "config.json": "e512f68ec444d99477703a9806639ca83da3dbc19f6c5fe428d6e5b7460972dc",
            "model.safetensors": "c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566",
            **_TOKENIZER_FILES,
        },
    },
    "esm2_t33_650M_UR50D": {
        "repo_id": "facebook/esm2_t33_650M_UR50D",
        "revision": "08e4846e537177426273712802403f7ba8261b6c",
        "license": "MIT",
        "parameters": "650M",
        "embedding_dim": 1280,
        "files": {
            "config.json": "539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b",
            "model.safetensors": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
            **_TOKENIZER_FILES,
        },
    },
}

BASELINE_MODEL = "esm2_t12_35M_UR50D"


def dataset_url(path: str) -> str:
    return f"{HF_ENDPOINT}/datasets/{DATASET['repo_id']}/resolve/{DATASET['revision']}/{path}"


def model_url(name: str, path: str) -> str:
    model = MODELS[name]
    return f"{HF_ENDPOINT}/{model['repo_id']}/resolve/{model['revision']}/{path}"


def reference_table_url() -> str:
    return f"{PROTEINGYM_GITHUB_RAW}/{REFERENCE_TABLE['revision']}/{REFERENCE_TABLE['path']}"


def fold_archive_url(kind: str) -> str:
    return f"{PROTEINGYM_DOWNLOADS}/{FOLD_ARCHIVES[kind]['filename']}"
