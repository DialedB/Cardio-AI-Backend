"""Live smoke test for the configured MinIO bucket.

Run with:
    python -m pytest tests/ai/test_minio_object_storage_connection.py -q

The test requires MINIO_* variables and a MinIO key with bucket-list access.
"""

import os

import pytest
from object_storage import create_storage_client, storage_bucket

REQUIRED_STORAGE_SETTINGS = (
    "MINIO_ENDPOINT",
    "MINIO_ACCESS_KEY",
    "MINIO_SECRET_KEY",
)
MISSING_STORAGE_SETTINGS = [
    name for name in REQUIRED_STORAGE_SETTINGS if not os.getenv(name)
]


@pytest.mark.skipif(
    MISSING_STORAGE_SETTINGS,
    reason=(
        "MinIO credentials are not configured: "
        + ", ".join(MISSING_STORAGE_SETTINGS)
    ),
)
def test_minio_object_storage_connection():
    """List objects to confirm endpoint, credentials, and bucket access work."""
    client = create_storage_client()
    response = client.list_objects_v2(Bucket=storage_bucket(), MaxKeys=1)

    assert response["ResponseMetadata"]["HTTPStatusCode"] == 200
