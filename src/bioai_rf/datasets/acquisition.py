"""Retrieve immutable Zenodo files and record hashes locally."""

import json
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bioai_rf.artifacts import atomic_path, exclusive, file_hashes, timestamp, write_json


@dataclass(frozen=True)
class Release:
    record: int
    version: str
    filename: str
    md5: str
    license: str = "CC BY 4.0"

    @property
    def url(self) -> str:
        return f"https://zenodo.org/api/records/{self.record}/files/{self.filename}/content"


CLEAN = Release(10519652, "3.0", "pneumoniamnist_224.npz", "d6a3c71de1b945ea11211b03746c1fe1")
CORRUPTED = Release(11471504, "0.1.0", "pneumoniamnist.zip", "c499a47a64a000b579b23920bf80a95a")


class ZenodoRedirects(HTTPRedirectHandler):
    host = "zenodo.org"

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc != self.host:
            raise ValueError(f"Download redirected outside {self.host}: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def provenance(release: Release, root: Path) -> dict:
    path = root / release.filename
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run 'data download' with the same configuration.")
    hashes = file_hashes(path, official_md5=True)
    if hashes["md5"] != release.md5:
        raise ValueError(f"Official MD5 mismatch for {path}. Run 'data download' to repair it.")
    sidecar = path.with_suffix(path.suffix + ".json")
    acquired = None
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        if saved.get("sha256") == hashes["sha256"]:
            acquired = saved.get("downloaded_at")
    return {
        "record": release.record,
        "version": release.version,
        "license": release.license,
        "filename": release.filename,
        "url": release.url,
        "bytes": path.stat().st_size,
        "downloaded_at": acquired,
        **hashes,
    }


def acquire(release: Release, root: Path) -> dict:
    path = root / release.filename
    sidecar = path.with_suffix(path.suffix + ".json")
    with exclusive(path.with_suffix(path.suffix + ".lock")):
        if path.is_file() and file_hashes(path, official_md5=True)["md5"] == release.md5:
            record = provenance(release, root)
            write_json(sidecar, record)
            return record
        print(f"Downloading {release.filename} from Zenodo record {release.record}", flush=True)
        try:
            with atomic_path(path) as temporary:
                request = Request(release.url, headers={"User-Agent": "BioAI-RF/0.1"})
                opener = build_opener(ZenodoRedirects())
                with opener.open(request, timeout=90) as response, temporary.open("wb") as stream:
                    expected = response.headers.get("Content-Length")
                    received = 0
                    while block := response.read(1024 * 1024):
                        stream.write(block)
                        received += len(block)
                        if received // (128 * 1024**2) > (received - len(block)) // (128 * 1024**2):
                            print(f"  {received / 1024**2:.0f} MiB received", flush=True)
                    if expected is not None and received != int(expected):
                        raise ValueError(f"Download incomplete for {release.filename}")
                if file_hashes(temporary, official_md5=True)["md5"] != release.md5:
                    raise ValueError(f"Downloaded {release.filename} failed the official MD5 check")
        except (OSError, URLError, HTTPException) as exc:
            raise ValueError(
                f"Cannot download {release.url}: {exc}. Check connectivity and retry."
            ) from exc
        record = provenance(release, root)
        record["downloaded_at"] = timestamp()
        write_json(sidecar, record)
        return record
