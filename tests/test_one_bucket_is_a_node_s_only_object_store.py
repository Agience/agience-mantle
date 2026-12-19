"""A node whose one object store is an S3-compatible bucket, with no MinIO in front of it.

The edge settings name the bucket, and the durable setting is empty or names that same bucket at
the same endpoint. Uploads and downloads go by presigned links on the bucket itself, and nothing
is copied, hydrated or deleted twice, since there is no second store."""

import io
from types import SimpleNamespace

import pytest

from mantle.services import content_service as content

ENDPOINT = "https://s3.bucket.example"
BUCKET = "node-content"


class Bucket:
    """One bucket's objects, reached through any number of clients."""

    def __init__(self):
        self.objects = {}
        self.calls = []


class Client:
    """An S3 client on `ENDPOINT`; every client made over one `Bucket` sees the same objects."""

    def __init__(self, bucket: Bucket, endpoint: str = ENDPOINT):
        self.bucket = bucket
        self.meta = SimpleNamespace(endpoint_url=endpoint)

    def _call(self, name, Bucket):
        assert Bucket == BUCKET
        self.bucket.calls.append(name)

    def head_bucket(self, Bucket):
        self._call("head_bucket", Bucket)
        return {}

    def put_bucket_cors(self, Bucket, CORSConfiguration):
        self._call("put_bucket_cors", Bucket)
        return {}

    def head_object(self, Bucket, Key):
        self._call("head_object", Bucket)
        if Key not in self.bucket.objects:
            raise Exception("missing")
        return {"ContentLength": len(self.bucket.objects[Key])}

    def get_object(self, Bucket, Key):
        self._call("get_object", Bucket)
        return {"Body": io.BytesIO(self.bucket.objects[Key])}

    def put_object(self, Bucket, Key, Body, ContentType=None, CacheControl=None):
        self._call("put_object", Bucket)
        self.bucket.objects[Key] = Body.read() if hasattr(Body, "read") else Body
        return {"ETag": "etag"}

    def delete_object(self, Bucket, Key):
        self._call("delete_object", Bucket)
        self.bucket.objects.pop(Key, None)
        return {}

    def generate_presigned_url(self, operation_name, Params, ExpiresIn):
        return f"{self.meta.endpoint_url}/{Params['Bucket']}/{Params['Key']}?op={operation_name}"


@pytest.fixture
def one_bucket(monkeypatch):
    """The edge clients and the durable client are separate clients on the same bucket, as a node
    configured with the bucket in both settings builds them."""
    bucket = Bucket()
    content.forget_edge_presence()
    for name in ("_s3_edge_internal", "_s3_edge_public", "_s3_durable"):
        monkeypatch.setattr(content, name, Client(bucket))
    monkeypatch.setattr(content, "_s3_edge_server", None)
    monkeypatch.setattr(content, "_EDGE_BUCKET", BUCKET)
    monkeypatch.setattr(content, "_DURABLE_BUCKET", BUCKET)
    monkeypatch.setattr(content, "_EVICT_EDGE_AFTER_DURABLE_SYNC", True)
    monkeypatch.setattr(content, "_BUCKET_CHECKED", False)
    monkeypatch.setattr(content, "_CORS_APPLIED", False)
    monkeypatch.setattr(content, "_CORS_UNSUPPORTED", False)
    for name in ("CLOUDFRONT_KEY_ID", "CLOUDFRONT_PRIVATE_KEY", "CLOUDFRONT_PRIVATE_KEY_PATH"):
        monkeypatch.delenv(name, raising=False)
    yield bucket
    content.forget_edge_presence()


def test_an_upload_and_its_download_go_by_presigned_links_on_the_bucket(one_bucket):
    put = content.presign_put_or_multipart("u/1/report.pdf", "application/pdf", 10)
    assert put == {"mode": "put", "url": f"{ENDPOINT}/{BUCKET}/u/1/report.pdf?op=put_object"}
    assert "put_bucket_cors" in one_bucket.calls     # browsers PUT to the bucket itself

    one_bucket.objects["u/1/report.pdf"] = b"%PDF"   # the browser's PUT on that link

    assert content.persist_object_to_durable("u/1/report.pdf") is False
    assert one_bucket.objects == {"u/1/report.pdf": b"%PDF"}  # kept, not evicted after a copy
    assert "put_object" not in one_bucket.calls

    url = content.generate_signed_url("u/1/report.pdf", filename="report.pdf",
                                      content_type="application/pdf", as_attachment=True)
    assert url == f"{ENDPOINT}/{BUCKET}/u/1/report.pdf?op=get_object"
    assert "get_object" not in one_bucket.calls      # no hydration from a second store


def test_the_bucket_is_one_store_with_the_durable_setting_empty_or_naming_it(one_bucket, monkeypatch):
    assert content.get_content_storage_mode() == "minio-only"
    monkeypatch.setattr(content, "_DURABLE_BUCKET", "")
    assert content.get_content_storage_mode() == "minio-only"


def test_a_delete_reaches_the_bucket_once(one_bucket):
    one_bucket.objects["u/1/a"] = b"a"
    assert content.delete_object("u/1/a") is True
    assert one_bucket.calls.count("delete_object") == 1
    assert one_bucket.objects == {}


def test_a_durable_bucket_elsewhere_is_still_a_second_store(one_bucket, monkeypatch):
    other = Bucket()
    monkeypatch.setattr(content, "_s3_durable", Client(other, endpoint="https://durable.example"))
    assert content._durable_store_enabled() is True
    assert content.get_content_storage_mode() == "minio-s3-backed"
