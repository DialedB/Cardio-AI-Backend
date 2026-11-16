"""Load PDF sources from a MinIO bucket through its S3-compatible API."""

import os
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from settings import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET,
    MINIO_ENDPOINT,
    MINIO_REGION,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)


def create_storage_client():
    """Create a boto3 S3 client configured for MinIO."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise RuntimeError("MinIO PDF storage requires boto3 from ai/requirements.txt.") from error

    missing = [
        name
        for name, value in (
            ("MINIO_ACCESS_KEY", MINIO_ACCESS_KEY),
            ("MINIO_SECRET_KEY", MINIO_SECRET_KEY),
        )
        if not value
    ]
    if missing:
        raise RuntimeError("MinIO is not configured. Missing: " + ", ".join(missing))

    endpoint = MINIO_ENDPOINT.rstrip("/")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"{'https' if MINIO_SECURE else 'http'}://{endpoint}"

    return boto3.client(
        "s3",
        region_name=MINIO_REGION,
        endpoint_url=endpoint,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY,
        config=Config(s3={"addressing_style": "path"}),
    )


def storage_bucket():
    """Return the configured MinIO bucket name."""
    return os.getenv("MINIO_BUCKET", MINIO_BUCKET)


def load_storage_documents(client=None, bucket=None):
    """Download bucket PDFs temporarily and return one LangChain document per page."""
    client = client or create_storage_client()
    bucket = bucket or storage_bucket()
    paginator = client.get_paginator("list_objects_v2")
    keys = sorted(
        item["Key"]
        for page in paginator.paginate(Bucket=bucket)
        for item in page.get("Contents", [])
        if item["Key"].lower().endswith(".pdf")
    )
    if not keys:
        raise FileNotFoundError(f"No PDF files found in MinIO bucket '{bucket}'.")

    documents = []
    with tempfile.TemporaryDirectory(prefix="cardio-minio-pdfs-") as temp_dir:
        for index, key in enumerate(keys):
            response = client.get_object(Bucket=bucket, Key=key)
            pdf_path = Path(temp_dir) / f"source-{index}.pdf"
            body = response["Body"]
            try:
                with pdf_path.open("wb") as pdf_file:
                    for chunk in body.iter_chunks(chunk_size=1024 * 1024):
                        pdf_file.write(chunk)
            finally:
                body.close()

            pages = PyPDFLoader(str(pdf_path)).load()
            for page in pages:
                page.metadata["source"] = key
                page.metadata["source_key"] = key
                uploaded_by = response.get("Metadata", {}).get("uploaded-by")
                if uploaded_by:
                    page.metadata["uploaded_by"] = uploaded_by
            documents.extend(pages)

    print(f"Loaded {len(documents)} pages from {len(keys)} PDFs in MinIO bucket '{bucket}'.")
    return documents
