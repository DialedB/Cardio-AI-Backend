"""Neon Object Storage client and PDF loading behavior, tested without network access."""

from pathlib import Path

import boto3
import object_storage
import pytest
from langchain_core.documents import Document

ENDPOINT = "https://br-test.storage.c-2.us-east-2.aws.neon.tech"


def configure_storage(monkeypatch, *, endpoint=ENDPOINT, bucket="filebucket"):
    monkeypatch.setattr(object_storage, "NEON_STORAGE_ENDPOINT", endpoint)
    monkeypatch.setattr(object_storage, "NEON_STORAGE_REGION", "us-east-2")
    monkeypatch.setattr(object_storage, "NEON_STORAGE_ACCESS_KEY_ID", "nak_test")
    monkeypatch.setattr(object_storage, "NEON_STORAGE_SECRET_ACCESS_KEY", "nsk_test")
    monkeypatch.setattr(object_storage, "NEON_STORAGE_BUCKET", bucket)


def test_create_storage_client_uses_neon_endpoint_and_path_style(monkeypatch):
    configure_storage(monkeypatch)
    captured = {}

    def fake_client(service_name, **kwargs):
        captured["service_name"] = service_name
        captured.update(kwargs)
        return "fake-s3-client"

    monkeypatch.setattr(boto3, "client", fake_client)

    client = object_storage.create_storage_client()

    assert client == "fake-s3-client"
    assert captured["service_name"] == "s3"
    assert captured["endpoint_url"] == ENDPOINT
    assert captured["region_name"] == "us-east-2"
    assert captured["aws_access_key_id"] == "nak_test"
    assert captured["aws_secret_access_key"] == "nsk_test"
    assert captured["config"].s3 == {"addressing_style": "path"}


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://br-test.storage.c-2.us-east-2.aws.neon.tech",
        "https://s3.amazonaws.com",
        "https://not-neon.example.com",
    ],
)
def test_create_storage_client_rejects_non_neon_or_insecure_endpoints(monkeypatch, endpoint):
    configure_storage(monkeypatch, endpoint=endpoint)

    with pytest.raises(RuntimeError, match="HTTPS endpoint for a Neon Object Storage branch"):
        object_storage.create_storage_client()


@pytest.mark.parametrize(
    ("setting", "missing_name"),
    [
        ("NEON_STORAGE_ENDPOINT", "AWS_ENDPOINT_URL_S3"),
        ("NEON_STORAGE_REGION", "AWS_REGION"),
        ("NEON_STORAGE_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"),
        ("NEON_STORAGE_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"),
        ("NEON_STORAGE_BUCKET", "NEON_STORAGE_BUCKET"),
    ],
)
def test_create_storage_client_reports_missing_neon_configuration(
    monkeypatch, setting, missing_name
):
    configure_storage(monkeypatch)
    monkeypatch.setattr(object_storage, setting, "")

    with pytest.raises(RuntimeError, match=missing_name):
        object_storage.create_storage_client()


class FakeBody:
    def __init__(self, payload):
        self.payload = payload
        self.closed = False

    def iter_chunks(self, chunk_size):
        assert chunk_size == 1024 * 1024
        yield self.payload[:3]
        yield self.payload[3:]

    def close(self):
        self.closed = True


class FakePaginator:
    def __init__(self, contents):
        self.contents = contents
        self.bucket_args = []

    def paginate(self, *, Bucket):
        self.bucket_args.append(Bucket)
        return [{"Contents": self.contents}]


class FakeStorageClient:
    def __init__(self, contents):
        self.paginator = FakePaginator(contents)
        self.bodies = {}
        self.downloads = []

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self.paginator

    def get_object(self, *, Bucket, Key):
        self.downloads.append((Bucket, Key))
        body = FakeBody(f"PDF bytes for {Key}".encode())
        self.bodies[Key] = body
        return {"Body": body, "Metadata": {"uploaded-by": "clinician"}}


def test_load_storage_documents_sorts_keys_and_preserves_object_metadata(monkeypatch):
    client = FakeStorageClient(
        [
            {"Key": "folder/z.pdf"},
            {"Key": "notes.txt"},
            {"Key": "folder/a.PDF"},
        ]
    )
    loaded_paths = []

    class FakePDFLoader:
        def __init__(self, path):
            self.path = Path(path)
            loaded_paths.append(self.path)

        def load(self):
            return [
                Document(
                    page_content=self.path.read_bytes().decode("utf-8"),
                    metadata={"page": 0},
                )
            ]

    monkeypatch.setattr(object_storage, "PyPDFLoader", FakePDFLoader)

    documents = object_storage.load_storage_documents(client=client, bucket="filebucket")

    assert [key for _bucket, key in client.downloads] == ["folder/a.PDF", "folder/z.pdf"]
    assert client.paginator.bucket_args == ["filebucket"]
    assert [document.metadata["source_key"] for document in documents] == [
        "folder/a.PDF",
        "folder/z.pdf",
    ]
    assert all(document.metadata["uploaded_by"] == "clinician" for document in documents)
    assert all(body.closed for body in client.bodies.values())
    assert all(not path.exists() for path in loaded_paths)


def test_load_storage_documents_fails_when_bucket_has_no_pdfs():
    client = FakeStorageClient([{"Key": "readme.txt"}])

    with pytest.raises(FileNotFoundError, match="Neon Object Storage bucket 'filebucket'"):
        object_storage.load_storage_documents(client=client, bucket="filebucket")

    assert client.downloads == []
