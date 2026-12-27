from __future__ import annotations

from dataclasses import dataclass
import hashlib, json
from datetime import datetime, timedelta, timezone
import os, shutil, subprocess
from pathlib import Path
from io import BytesIO

import pandas as pd

ID_COLUMNS=("station_id","site_id","station_name")
V2_URI="gs://ce-kmitl-capstone-project-data-bucket/air4thai-v2-fourier/dataset/all_stations_daily.csv"

def _storage_client():
    """Create a read-only-use client from .env credentials or an existing gcloud login."""
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    credential_path=os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if credential_path:
        path=Path(credential_path).expanduser()
        if not path.is_absolute(): path=Path(__file__).resolve().parents[1]/path
        if path.is_file():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"]=str(path)
            from google.cloud import storage
            return storage.Client()
        # A stale .env pointer must not mask valid gcloud user credentials.
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS",None)
    gcloud=shutil.which("gcloud")
    if not gcloud:
        from google.cloud import storage
        return storage.Client()
    import google.auth.credentials
    class GcloudCredentials(google.auth.credentials.Credentials):
        def __init__(self):
            super().__init__(); self.expiry=None
        def refresh(self, request):
            result=subprocess.run([gcloud,"auth","print-access-token"],check=True,capture_output=True,text=True)
            self.token=result.stdout.strip()
            if not self.token: raise RuntimeError("gcloud returned an empty access token")
            self.expiry=(datetime.now(timezone.utc)+timedelta(minutes=50)).replace(tzinfo=None)
    from google.cloud import storage
    return storage.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCLOUD_PROJECT"),credentials=GcloudCredentials())

@dataclass
class LoadedSource:
    frame: pd.DataFrame | None
    manifest: dict | None
    status: str
    reason: str
    fingerprint: str | None
    data_uri: str
    metadata: dict | None = None

def _local(uri: str) -> Path:
    return Path(uri.removeprefix("file://")).expanduser()

def read_manifest(uri: str) -> dict:
    if uri.startswith("gs://"):
        bucket_name, _, key=uri[5:].partition("/")
        blob=_storage_client().bucket(bucket_name).blob(key)
        return json.loads(blob.download_as_text())
    return json.loads(_local(uri).read_text(encoding="utf-8"))

def _find_checksum(value):
    wanted={"csv_sha256","dataset_sha256","data_sha256","file_sha256","sha256"}
    if isinstance(value,dict):
        for key,item in value.items():
            if str(key).lower() in wanted and isinstance(item,str) and len(item)==64: return item.lower()
            found=_find_checksum(item)
            if found: return found
    elif isinstance(value,list):
        for item in value:
            found=_find_checksum(item)
            if found: return found
    return None

class PublicationError(ValueError):
    """The F9 publication evidence is missing or inconsistent."""


def _generation(marker, keys, current, label, *, required=True):
    values = [str(marker[k]) for k in keys if k in marker]
    if not values and required:
        raise PublicationError(f"Marker is missing the {label} generation")
    if any(value != str(current) for value in values):
        raise PublicationError(f"Marker {label} generation differs from GCS")
    return bool(values)


def _digest(document, keys):
    import re
    values = {str(document[k]).lower() for k in keys if k in document}
    if not values:
        return None
    if len(values) != 1 or not re.fullmatch(r"[0-9a-f]{64}", next(iter(values))):
        raise PublicationError(f"Invalid or conflicting SHA-256 in {keys[0]}")
    return values.pop()


def _publication(client, data_uri, manifest_uri, success_uri, manifest_generation, meta):
    def current(uri):
        if not uri or not uri.startswith("gs://"):
            raise PublicationError("GCS source requires CSV, manifest and marker URIs")
        bucket, _, key = uri[5:].partition("/")
        blob = client.bucket(bucket).get_blob(key)
        if blob is None or not blob.size:
            raise PublicationError(f"Missing or empty F9 object: {uri}")
        return blob

    marker_blob = current(success_uri)
    csv_blob = current(data_uri)
    man_blob = current(manifest_uri)
    meta["generations"] = {"csv": str(csv_blob.generation), "manifest": str(man_blob.generation),
                           "marker": str(marker_blob.generation)}
    marker = json.loads(marker_blob.download_as_bytes(if_generation_match=marker_blob.generation))
    if not isinstance(marker, dict):
        raise PublicationError("F9 marker must be a JSON object")
    _generation(marker, ("destination_generation", "destination_dataset_generation",
                         "dataset_generation", "csv_generation"), csv_blob.generation, "CSV")
    pinned = manifest_generation is not None
    if pinned and str(manifest_generation) != str(man_blob.generation):
        raise PublicationError("Current manifest generation differs from configuration pin")
    explicit = _generation(marker, ("manifest_generation", "destination_manifest_generation"),
                           man_blob.generation, "manifest", required=not pinned)
    expected_manifest = _digest(marker, ("manifest_fingerprint", "manifest_sha256"))
    expected_csv = _digest(marker, ("dataset_fingerprint", "destination_dataset_fingerprint",
                                    "dataset_sha256", "csv_sha256", "data_sha256"))
    if not explicit and not (expected_manifest and expected_csv):
        raise PublicationError("A pinned manifest requires both SHA-256 fingerprints in the F9 marker")
    raw = man_blob.download_as_bytes(if_generation_match=man_blob.generation)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    if expected_manifest and expected_manifest != manifest_sha:
        raise PublicationError("Manifest SHA-256 differs from F9 marker")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise PublicationError("F9 manifest must be a JSON object")
    if manifest.get("destination_dataset_uri", data_uri) != data_uri:
        raise PublicationError("Manifest refers to a different CSV URI")
    if str(manifest.get("destination_dataset_generation", csv_blob.generation)) != str(csv_blob.generation):
        raise PublicationError("Manifest refers to a different CSV generation")
    declared = _digest(manifest, ("destination_dataset_fingerprint", "dataset_sha256", "csv_sha256"))
    if expected_csv and declared and expected_csv != declared:
        raise PublicationError("CSV SHA-256 differs between F9 marker and manifest")
    meta.update(csv_size=csv_blob.size, manifest_size=man_blob.size,
                manifest_generation_source="marker" if explicit else "config_pin_and_marker_sha256",
                manifest_sha256=manifest_sha, expected_csv_sha256=expected_csv or declared,
                dataset_version=manifest.get("dataset_version"), configuration_hash=manifest.get("configuration_hash"),
                status="VERIFIED_METADATA_ONLY", reason="F9 publication metadata matches. CSV bytes pending verification.")
    return manifest, csv_blob


def _read_verified_csv(client, blob, meta, *, retain):
    digest = hashlib.sha256()
    size = 0
    buffer = BytesIO() if retain else None
    with blob.open("rb", chunk_size=16 * 1024**2, if_generation_match=blob.generation, timeout=90) as stream:
        while chunk := stream.read(4 * 1024**2):
            size += len(chunk)
            digest.update(chunk)
            if retain:
                buffer.write(chunk)
    expected = meta["expected_csv_sha256"]
    if size != blob.size or (expected and expected != digest.hexdigest()):
        raise PublicationError("CSV size or SHA-256 does not match the verified F9 publication")
    # A generation-specific GET can still succeed for a superseded version.
    for role, uri in (("csv", meta["data"]), ("manifest", meta["manifest"]), ("marker", meta["success_marker"])):
        bucket, _, key = uri[5:].partition("/")
        current = client.bucket(bucket).get_blob(key)
        if current is None or str(current.generation) != meta["generations"][role]:
            raise PublicationError(f"F9 {role} changed during verification")
    meta.update(status="VERIFIED_SOURCE", sha256=digest.hexdigest(),
                reason="F9 metadata and generation-pinned CSV verified")
    return buffer.getvalue() if retain else None


def _cache_paths(folder, meta):
    # Only a previously verified and holdout-masked analysis view can be reused.
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode() + Path(__file__).read_bytes()).hexdigest()
    path = Path(folder) / (key + ".parquet")
    return path, path.with_suffix(".sha256")


def _cached_view(folder, meta):
    path, checksum = _cache_paths(folder, meta)
    try:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum.read_text().strip():
                return None
            stream.seek(0)
            return pd.read_parquet(stream)
    except (OSError, ValueError):
        return None


def _store_view(folder, meta, view):
    import tempfile
    path, checksum = _cache_paths(folder, meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name
        view.to_parquet(temp, index=False)
        with temp.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        temp.replace(path)
        checksum.write_text(value, encoding="ascii")


def _gcs_source(data_uri, manifest_uri, success_uri, manifest_generation, *, download=False, verify_checksum=False, cache_dir=None):
    from google.api_core.exceptions import NotFound, PreconditionFailed
    meta = {"data": data_uri, "manifest": manifest_uri, "success_marker": success_uri,
            "manifest_generation_pin": manifest_generation}
    try:
        client = _storage_client()
        manifest, blob = _publication(client, data_uri, manifest_uri, success_uri, manifest_generation, meta)
        if download and cache_dir and meta["expected_csv_sha256"]:
            meta["cache_identity"] = dict(meta)
            cached = _cached_view(cache_dir, meta["cache_identity"])
            if cached is not None:
                meta.update(status="VERIFIED_SOURCE", sha256=meta["expected_csv_sha256"],
                            cache="hit", reason="Current F9 metadata matches the checksum-verified local analysis view")
                return meta, manifest, cached
            meta["cache"]="miss"
        payload = None
        if download or verify_checksum:
            payload = _read_verified_csv(client, blob, meta, retain=download)
        return meta, manifest, payload
    except (PublicationError, json.JSONDecodeError, UnicodeDecodeError, NotFound, PreconditionFailed) as exc:
        meta.update(status="BLOCKED_UNVERIFIED_SOURCE", reason=str(exc))
    except Exception as exc:
        meta.update(status="BLOCKED_DATA_ACCESS", reason=f"Read-only GCS check failed: {type(exc).__name__}: {exc}")
    return meta, None, None


def source_metadata(data_uri: str, manifest_uri: str, success_uri: str | None=None,
                    manifest_generation=None, *, verify_checksum=False) -> dict:
    """Verify publication evidence and optionally stream the GCS CSV for hashing."""
    if data_uri.startswith("gs://"):
        return _gcs_source(data_uri, manifest_uri, success_uri, manifest_generation,
                           verify_checksum=verify_checksum)[0]
    data_path, manifest_path=_local(data_uri),_local(manifest_uri)
    if not data_path.is_file() or not manifest_path.is_file():
        return {"status":"BLOCKED_DATA_ACCESS","reason":f"Local v2 CSV/manifest not found: {data_path} ; {manifest_path}"}
    digest=hashlib.sha256(data_path.read_bytes()).hexdigest()
    manifest=read_manifest(manifest_uri)
    marker_path=_local(success_uri) if success_uri and not success_uri.startswith("gs://") else None
    if marker_path and marker_path.is_file():
        try: marker=json.loads(marker_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError: marker=marker_path.read_text(encoding="utf-8").strip()
        expected=_find_checksum(marker) or _find_checksum(manifest)
        if expected and expected==digest:
            return {"status":"VERIFIED_LOCAL_SOURCE","reason":"local marker checksum matches the immutable source CSV","sha256":digest,"size":data_path.stat().st_size,"marker":marker,"manifest_fingerprint":manifest.get("source_fingerprint") or manifest.get("fingerprint")}
        return {"status":"BLOCKED_UNVERIFIED_SOURCE","reason":"local marker exists but no matching CSV SHA-256 evidence was found","sha256":digest}
    return {"status":"LOCAL_SOURCE_UNVERIFIED","reason":"local files found; provenance evidence must be provided in manifest/marker before treating as real verified data","sha256":digest,"size":data_path.stat().st_size,"manifest_fingerprint":manifest.get("source_fingerprint") or manifest.get("fingerprint")}

def _read_input(source, uri):
    if uri.lower().endswith((".parquet", ".pq")):
        return pd.read_parquet(source)
    # Bound parser memory on the wide F9 CSV and discard holdout origins per chunk.
    with pd.read_csv(source, dtype={c:"string" for c in ID_COLUMNS}, chunksize=8192) as chunks:
        return pd.concat((chunk.loc[pd.to_datetime(chunk.date).dt.year.le(2024)]
                          for chunk in chunks), ignore_index=True)


def load_analysis_view(data_uri: str, manifest_uri: str, success_uri: str | None=None,
                       manifest_generation=None, *, cache_dir=None) -> LoadedSource:
    cache_identity=None
    if data_uri.startswith("gs://"):
        meta, manifest, payload = _gcs_source(data_uri, manifest_uri, success_uri, manifest_generation, download=True, cache_dir=cache_dir)
        cache_identity=meta.pop("cache_identity",None)
        if payload is None:
            return LoadedSource(None, None, meta["status"], meta["reason"], None, data_uri, meta)
        digest = meta["sha256"]
        frame = payload if isinstance(payload,pd.DataFrame) else _read_input(BytesIO(payload), data_uri)
        del payload
        final_status="VERIFIED_SOURCE"
        fingerprint=digest
    else:
        meta = source_metadata(data_uri, manifest_uri, success_uri)
        if meta["status"] not in {"LOCAL_SOURCE_UNVERIFIED", "VERIFIED_LOCAL_SOURCE"}:
            return LoadedSource(None, None, meta["status"], meta["reason"], meta.get("sha256"), data_uri, meta)
        manifest = read_manifest(manifest_uri)
        path=_local(data_uri)
        frame = _read_input(path, data_uri)
        final_status=meta["status"]
        fingerprint=meta.get("sha256")
    if "date" not in frame: raise ValueError("Input dataset has no date column")
    dates=pd.to_datetime(frame.date,errors="raise")
    # Remove all holdout-origin rows before handing data to any analysis code.
    keep=dates.dt.year.le(2024)
    view=frame if keep.all() else frame.loc[keep].copy()
    view["date"]=dates.loc[keep].dt.strftime("%Y-%m-%d")
    for h in range(1,8):
        label=f"target_pm25_t{h}"; avail=f"{label}_available"
        if label in view:
            target_date=pd.to_datetime(view.date)+pd.to_timedelta(h,unit="D")
            crosses=target_date.dt.year.ge(2025)
            view.loc[crosses,label]=float("nan")
            if avail in view: view.loc[crosses,avail]=False
    if cache_identity and meta["cache"]=="miss":
        _store_view(cache_dir, cache_identity, view)
    return LoadedSource(view,manifest,final_status,meta["reason"],fingerprint,data_uri,meta)
