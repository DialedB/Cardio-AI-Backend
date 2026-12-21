"""Load PDF sources from Neon Object Storage through its S3-compatible API."""

import tempfile
from pathlib import Path
from urllib.parse import urlparse

from langchain_community.document_loaders import PyPDFLoader
from settings import (
    NEON_STORAGE_ACCESS_KEY_ID,
    NEON_STORAGE_BUCKET,
    NEON_STORAGE_ENDPOINT,
    NEON_STORAGE_REGION,
    NEON_STORAGE_SECRET_ACCESS_KEY,
)


def create_storage_client():
    """Create a boto3 S3 client restricted to a Neon Object Storage endpoint."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise RuntimeError(
            "Neon Object Storage requires boto3 from ai/requirements.txt."
        ) from error

    missing = [
        name
        for name, value in (
            ("AWS_ENDPOINT_URL_S3", NEON_STORAGE_ENDPOINT),
            ("AWS_REGION", NEON_STORAGE_REGION),
            ("AWS_ACCESS_KEY_ID", NEON_STORAGE_ACCESS_KEY_ID),
            ("AWS_SECRET_ACCESS_KEY", NEON_STORAGE_SECRET_ACCESS_KEY),
            ("NEON_STORAGE_BUCKET", NEON_STORAGE_BUCKET),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Neon Object Storage is not configured. Missing: " + ", ".join(missing)
        )

    endpoint = urlparse(NEON_STORAGE_ENDPOINT)
    hostname = (endpoint.hostname or "").lower()
    if (
        endpoint.scheme != "https"
        or not hostname.endswith(".aws.neon.tech")
        or ".storage." not in hostname
        or endpoint.path not in ("", "/")
        or endpoint.query
        or endpoint.fragment
    ):
        raise RuntimeError(
            "AWS_ENDPOINT_URL_S3 must be the HTTPS endpoint for a Neon Object Storage branch."
        )

    return boto3.client(
        "s3",
        region_name=NEON_STORAGE_REGION,
        endpoint_url=NEON_STORAGE_ENDPOINT.rstrip("/"),
        aws_access_key_id=NEON_STORAGE_ACCESS_KEY_ID,
        aws_secret_access_key=NEON_STORAGE_SECRET_ACCESS_KEY,
        config=Config(s3={"addressing_style": "path"}),
    )


def storage_bucket():
    """Return the configured Neon Object Storage bucket name."""
    return NEON_STORAGE_BUCKET


def load_storage_documents(client=None, bucket=None):
    """Download Neon bucket PDFs temporarily and return one LangChain document per page."""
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
        raise FileNotFoundError(f"No PDF files found in Neon Object Storage bucket '{bucket}'.")

    documents = []
    with tempfile.TemporaryDirectory(prefix="cardio-neon-pdfs-") as temp_dir:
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

    print(f"Loaded {len(documents)} pages from {len(keys)} PDFs in Neon bucket '{bucket}'.")
    return documents
