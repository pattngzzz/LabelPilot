import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
import zipfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

from .store import Problem
from .augmentation import MAX_COPIES, OCR_PRESETS, PRESETS, augmentation_image


CACHE_VERSION = 1
CACHE_LIMIT = 10 * 1024 ** 3
ENTRY_LIMIT = 128 * 1024 ** 2
MAX_CACHE_VARIANTS = MAX_COPIES * max(len(PRESETS), len(OCR_PRESETS))


def export_workers(value=0):
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2, 4, 8):
        raise Problem("导出并行数请选择自动、1、2、4 或 8", 422)
    return value or max(1, min(4, (os.cpu_count() or 2) - 1))


def cache_key(project_id, source_id, image_sha256, document, settings):
    request = {"version": CACHE_VERSION, "project": project_id, "source": source_id,
               "image_sha256": image_sha256, "document": document, "settings": settings}
    return hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


class AugmentationCache:
    def __init__(self, root, max_bytes=CACHE_LIMIT):
        self.root = root
        self.max_bytes = max_bytes
        self.lock = threading.RLock()
        self.entries = OrderedDict()
        self.total_bytes = 0
        self.hits = self.misses = self.errors = 0
        try:
            if root.is_symlink():
                raise OSError("cache directory is a symbolic link")
            root.mkdir(parents=True, exist_ok=True)
            for path in root.glob("*.cache"):
                if re.fullmatch(r"[0-9a-f]{64}", path.stem) and path.is_file() and not path.is_symlink():
                    info = path.stat()
                    self.entries[path.name] = (info.st_size, info.st_mtime)
            self.entries = OrderedDict(sorted(self.entries.items(), key=lambda entry: entry[1][1]))
            self.total_bytes = sum(size for size, _ in self.entries.values())
            self.trim(0)
        except OSError:
            self.root = None
            self.errors += 1

    def trim(self, incoming):
        for attempt in range(len(self.entries)):
            if self.total_bytes + incoming <= self.max_bytes:
                break
            name = next(iter(self.entries))
            try:
                (self.root / name).unlink(missing_ok=True)
            except OSError:
                self.entries.move_to_end(name)
                continue
            self.total_bytes -= self.entries.pop(name)[0]

    def discard(self, key):
        if self.root is None:
            return
        with self.lock:
            self.errors += 1
            try:
                (self.root / f"{key}.cache").unlink(missing_ok=True)
                previous = self.entries.pop(f"{key}.cache", None)
                if previous:
                    self.total_bytes -= previous[0]
            except OSError:
                pass

    def load(self, key):
        if self.root is None:
            return None
        path = self.root / f"{key}.cache"
        try:
            if not path.is_file():
                return None
            if path.is_symlink() or path.stat().st_size > ENTRY_LIMIT:
                raise ValueError("invalid cache entry")
            with zipfile.ZipFile(path) as archive:
                members = archive.infolist()
                if (len(members) > MAX_CACHE_VARIANTS + 1 or sum(member.file_size for member in members) > ENTRY_LIMIT
                        or any(member.compress_type != zipfile.ZIP_STORED for member in members)):
                    raise ValueError("invalid cache size")
                metadata = json.loads(archive.read("manifest.json"))
                records = metadata["variants"]
                names = ["manifest.json", *[f"{index}.jpg" for index in range(len(records))]]
                if metadata["key"] != key or archive.namelist() != names:
                    raise ValueError("invalid cache manifest")
                variants = [(record[0], archive.read(f"{index}.jpg"), record[1], record[2])
                            for index, record in enumerate(records)]
            with self.lock:
                os.utime(path, None)
                size = path.stat().st_size
                previous = self.entries.get(path.name, (0, 0))
                self.total_bytes += size - previous[0]
                self.entries[path.name] = (size, time.time())
                self.entries.move_to_end(path.name)
            return variants
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError,
                zipfile.BadZipFile):
            self.discard(key)
            return None

    def save(self, key, variants):
        if self.root is None:
            return
        temporary = self.root / f".{key}.{uuid.uuid4().hex}.tmp"
        try:
            metadata = {"key": key, "variants": [[index, document, provenance]
                                                 for _, index, _, document, provenance, _ in variants]}
            with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False))
                for index, (_, _, contents, _, _, _) in enumerate(variants):
                    archive.writestr(f"{index}.jpg", contents)
            size = temporary.stat().st_size
            if size <= min(ENTRY_LIMIT, self.max_bytes):
                with self.lock:
                    destination = self.root / f"{key}.cache"
                    previous = self.entries.get(destination.name, (0, 0))
                    if destination.name in self.entries:
                        self.entries.move_to_end(destination.name)
                    self.trim(max(0, size - previous[0]))
                    previous = self.entries.get(destination.name, (0, 0))
                    if self.total_bytes - previous[0] + size <= self.max_bytes:
                        temporary.replace(destination)
                        self.total_bytes += size - previous[0]
                        self.entries[destination.name] = (size, time.time())
                        self.entries.move_to_end(destination.name)
        except (OSError, ValueError, zipfile.BadZipFile):
            with self.lock:
                self.errors += 1
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                with self.lock:
                    self.errors += 1

    def record(self, hit, count):
        with self.lock:
            if hit:
                self.hits += count
            else:
                self.misses += count

    def stats(self):
        with self.lock:
            return {"cache_hits": self.hits, "cache_misses": self.misses, "cache_errors": self.errors}


class DecodedSourceCache:
    def __init__(self, max_bytes=256 * 1024 ** 2):
        self.max_bytes = max_bytes
        self.total_bytes = 0
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def image(self, source):
        path = source["path"]
        state = path.stat()
        identity = (state.st_size, state.st_mtime_ns, state.st_ctime_ns, state.st_dev, state.st_ino)
        size = (source["document"]["imageWidth"], source["document"]["imageHeight"])
        key = (path, identity, source["sha256"], size)
        with self.lock:
            cached = self.entries.get(key)
            if cached is not None:
                self.entries.move_to_end(key)
                image = cached.copy()
            else:
                image = None
        if image is None:
            contents = path.read_bytes()
            if hashlib.sha256(contents).hexdigest() != source["sha256"]:
                raise Problem("合成增强来源图片已改变，请重新审核和预检", 409)
            image = augmentation_image(io.BytesIO(contents))
        current = path.stat()
        if (image.size != size or identity != (current.st_size, current.st_mtime_ns, current.st_ctime_ns,
                                               current.st_dev, current.st_ino)):
            image.close()
            raise Problem("合成增强来源图片在读取期间发生变化，已中止导出", 409)
        image_bytes = image.width * image.height * 4
        if cached is None and image_bytes <= self.max_bytes:
            with self.lock:
                if key not in self.entries:
                    while self.entries and self.total_bytes + image_bytes > self.max_bytes:
                        cached_key, previous = self.entries.popitem(last=False)
                        self.total_bytes -= previous.width * previous.height * 4
                        previous.close()
                    self.entries[key] = image.copy()
                    self.total_bytes += image_bytes
        return image

    def close(self):
        with self.lock:
            for image in self.entries.values():
                image.close()
            self.entries.clear()
            self.total_bytes = 0


class ExportAcceleration:
    def __init__(self, workers=1, cache=None, checkpoint=None):
        self.workers = workers
        self.cache = cache
        self.external_checkpoint = checkpoint
        self.stop = threading.Event()
        self.pool = None
        self.reused_export_images = 0
        self.stats_lock = threading.Lock()
        self.sources = DecodedSourceCache()

    def __enter__(self):
        if self.workers > 1:
            self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="labelpilot-export-image")
        return self

    def __exit__(self, *exception):
        self.stop.set()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.sources.close()

    def checkpoint(self):
        if self.external_checkpoint:
            self.external_checkpoint()
        if self.stop.is_set():
            raise Problem("导出准备已停止", 409)

    def record_reuse(self, count):
        with self.stats_lock:
            self.reused_export_images += count

    def stats(self):
        with self.stats_lock:
            return {"reused_export_images": self.reused_export_images,
                    **(self.cache.stats() if self.cache else {})}

    def map(self, function, values):
        if self.pool is None:
            for value in values:
                self.checkpoint()
                yield function(value)
            return
        pending = deque()
        iterator = iter(values)
        for _ in range(self.workers):
            self.checkpoint()
            try:
                value = next(iterator)
            except StopIteration:
                break
            pending.append(self.pool.submit(function, value))
        while pending:
            self.checkpoint()
            result = pending.popleft().result()
            self.checkpoint()
            try:
                value = next(iterator)
            except StopIteration:
                pass
            else:
                pending.append(self.pool.submit(function, value))
            yield result
