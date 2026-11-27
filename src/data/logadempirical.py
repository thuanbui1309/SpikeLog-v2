"""Download the published parsed logs, extracting only the selected dataset."""

import hashlib
import http.client
import time
import urllib.error
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/8115559/files/preprocessed.zip?download=1"
MD5 = "0473f28dc5e87a8699771be47b128191"
ARCHIVE_BYTES = 671284710
NAMES = {"bgl": "BGL", "hdfs": "HDFS", "spirit": "Spirit", "thunderbird": "Thunderbird"}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def required_members(dataset):
    name = NAMES[dataset]
    members = [f"{name}/{name}.log_structured.csv", f"{name}/{name}.log_templates.csv"]
    if dataset == "hdfs":
        members.append("HDFS/anomaly_label.csv")
    return members


def _download(archive):
    partial = archive.with_suffix(".zip.part")
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == ARCHIVE_BYTES:
            break
        request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as source:
                resumed = source.status == 206
                if resumed and not source.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected download Content-Range")
                with partial.open("ab" if resumed else "wb") as dest:
                    shutil.copyfileobj(source, dest, length=1024 * 1024)
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            print(f"[Download] Attempt {attempt + 1}: {error}; partial file retained", flush=True)
        if partial.exists() and partial.stat().st_size == ARCHIVE_BYTES:
            break
        if attempt < 2:
            time.sleep(2)
    if not partial.exists() or partial.stat().st_size != ARCHIVE_BYTES:
        raise OSError(f"Incomplete download: {partial}; rerun setup to resume")
    if digest(partial, "md5") != MD5:
        raise ValueError(f"LogADEmpirical checksum mismatch: {partial}; remove the corrupt partial file")
    partial.replace(archive)


def extraction_plan(target, infos):
    pending = [info for info in infos if not ((target / info.filename).is_file()
               and (target / info.filename).stat().st_size == info.file_size)]
    needed = 0
    for info in pending:
        partial = Path(str(target / info.filename) + ".part")
        needed += max(0, info.file_size - (partial.stat().st_size if partial.exists() else 0))
    return pending, needed


def ensure_logadempirical(ds_cfg, project_root):
    target = Path(project_root) / ds_cfg["logadempirical_dir"]
    members = required_members(ds_cfg["name"])
    if all((target / name).is_file() and (target / name).stat().st_size for name in members):
        return target
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "preprocessed.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        retained = partial.stat().st_size if partial.exists() else 0
        needed = max(0, ARCHIVE_BYTES - retained) + 128 * 1024**2
        if shutil.disk_usage(target).free < needed:
            raise OSError(f"Need {needed / 1024**2:.0f} MiB free to finish the download")
        print(f"[Download] LogADEmpirical preprocessed.zip (~671 MB): {URL}", flush=True)
        _download(archive)
    elif digest(archive, "md5") != MD5:
        raise ValueError(f"LogADEmpirical checksum mismatch: {archive}; replace the corrupt archive")

    with zipfile.ZipFile(archive) as zf:
        # Explicit names prevent path traversal and exclude unrelated embeddings/raw logs.
        infos = [zf.getinfo(name) for name in members]
        infos, needed = extraction_plan(target, infos)
        if shutil.disk_usage(target).free < needed + 256 * 1024**2:
            raise OSError(f"Need {needed / 1024**3:.2f} GiB plus 256 MiB to extract {ds_cfg['name']}")
        for info in infos:
            dest = target / info.filename
            if dest.is_file() and dest.stat().st_size == info.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix + ".part")
            with zf.open(info) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.replace(dest)
            print(f"[Extract] {info.filename} ({info.file_size / 1024**3:.2f} GiB)")
    return target
