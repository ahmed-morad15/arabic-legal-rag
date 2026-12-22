import json
import sys
import types

import pytest

import rag.build_vector_store as builder


class FakeCollection:
    def __init__(self, name, metadata=None):
        self.name = name
        self.metadata = metadata or {}
        self.ids = []
        self.documents = []
        self.metadatas = []

    def add(self, ids, documents, metadatas, embeddings):
        assert len(ids) == len(documents) == len(metadatas) == len(embeddings)
        self.ids.extend(ids)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)

    def count(self):
        return len(self.ids)


class FakeClient:
    def __init__(self):
        self.collections = {}

    def create_collection(self, name, metadata=None):
        if name in self.collections:
            raise ValueError("collection already exists")
        collection = FakeCollection(name, metadata)
        self.collections[name] = collection
        return collection

    def list_collections(self):
        return list(self.collections)

    def delete_collection(self, name):
        del self.collections[name]

    def get_collection(self, name):
        return self.collections[name]


class FakeEmbeddings(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self, fail=False):
        self.fail = fail

    def encode(self, documents, **kwargs):
        if self.fail:
            raise RuntimeError("simulated embedding failure")
        return FakeEmbeddings([[0.1, 0.2, 0.3] for _ in documents])


def configure_fake_runtime(monkeypatch, tmp_path, *, fail=False):
    root = tmp_path
    input_file = root / "data" / "interim" / "articles.json"
    input_file.parent.mkdir(parents=True)
    input_file.write_text(
        json.dumps([
            {"article_number": 1, "text": "مادة ١\\nنص المادة الأولى", "page_start": 1},
            {"article_number": 2, "text": "مادة ٢\\nنص المادة الثانية", "page_start": 1},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    db_dir = root / "data" / "processed" / "chroma_db"
    client = FakeClient()
    fake_chromadb = types.SimpleNamespace(PersistentClient=lambda path: client)
    fake_transformers = types.SimpleNamespace(
        SentenceTransformer=lambda model_name: FakeModel(fail=fail)
    )
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_transformers)
    monkeypatch.setattr(builder, "ROOT_DIR", root)
    monkeypatch.setattr(builder, "INPUT_FILE", input_file)
    monkeypatch.setattr(builder, "DB_DIR", db_dir)
    monkeypatch.setattr(builder, "ACTIVE_COLLECTION_FILE", db_dir / "active_collection.json")
    return client, input_file, db_dir


def test_build_activates_only_after_success_and_preserves_version(monkeypatch, tmp_path):
    client, _, db_dir = configure_fake_runtime(monkeypatch, tmp_path)
    db_dir.mkdir(parents=True)
    old = client.create_collection("egyptian_civil_code")
    old.add(ids=["old"], documents=["old document"], metadatas=[{}], embeddings=[[0.0, 0.0]])
    (db_dir / "active_collection.json").write_text(
        json.dumps({"collection_name": "egyptian_civil_code"}), encoding="utf-8"
    )

    builder.main()

    pointer = json.loads((db_dir / "active_collection.json").read_text(encoding="utf-8"))
    assert pointer["collection_name"] != "egyptian_civil_code"
    assert pointer["indexed_chunks"] == 2
    assert client.get_collection("egyptian_civil_code").count() == 1
    assert client.get_collection(pointer["collection_name"]).count() == 2


def test_failed_build_keeps_existing_active_pointer(monkeypatch, tmp_path):
    client, _, db_dir = configure_fake_runtime(monkeypatch, tmp_path, fail=True)
    db_dir.mkdir(parents=True)
    client.create_collection("previous_active")
    pointer_path = db_dir / "active_collection.json"
    pointer_path.write_text(json.dumps({"collection_name": "previous_active"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        builder.main()

    active = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert active["collection_name"] == "previous_active"
    assert list(client.collections) == ["previous_active"]
