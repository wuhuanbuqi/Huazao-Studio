"""Trigger conventions shared by training exports and the generation library."""
import json
import os
import re
from tempfile import NamedTemporaryFile
from functools import lru_cache


TOKEN = re.compile(r"(?:[A-Z]{2,12}\d{2,}|w3dg3ev)", re.IGNORECASE | re.ASCII)


def dataset_trigger(images):
    candidates = [re.split(r"[,，\r\n]", (image.get("caption") or "").strip(), maxsplit=1)[0].strip()
                  for image in images]
    if not candidates or len({item.casefold() for item in candidates}) != 1:
        return ""
    token = candidates[0]
    # Arbitrary shared descriptions (especially edit instructions) are not triggers.
    return token if TOKEN.fullmatch(token) or re.fullmatch(r"[A-Za-z0-9]+[_-][A-Za-z0-9_-]{1,48}", token) else ""


def sidecar(path):
    return path.with_suffix(".lora.json")


def save_trigger(path, trigger):
    if not isinstance(trigger, str) or len(trigger.strip()) > 100 or any(c in trigger for c in "\r\n\x00"):
        raise ValueError("触发词最多 100 个字符，不能换行")
    target = sidecar(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as file:
        tmp = file.name
        json.dump({"trigger": trigger.strip()}, file, ensure_ascii=False)
    try:
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return trigger.strip()


@lru_cache(maxsize=1024)
def _embedded_trigger(path, stat):
    try:
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if not 0 < length <= min(8_000_000, stat.st_size - 8):
                return ""
            metadata = json.loads(file.read(length)).get("__metadata__", {})
        for key in ("ss_trigger_word", "trigger_word"):
            value = metadata.get(key)
            if isinstance(value, str) and 0 < len(value.strip()) <= 100:
                return value.strip()
        tags = json.loads(metadata.get("ss_tag_frequency", "{}"))
        if len(tags) == 1:
            group, words = next(iter(tags.items()))
            if isinstance(words, dict) and len(words) == 1:
                word = next(iter(words))
                if group == "1_" + word and 0 < len(word) <= 100:
                    return word
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        pass
    return ""


def library_trigger(path):
    try:
        with sidecar(path).open(encoding="utf-8") as file:
            trigger = json.loads(file.read(8192)).get("trigger")
        if isinstance(trigger, str) and len(trigger) <= 100:
            return trigger.strip()
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        pass
    try:
        trigger = _embedded_trigger(path, path.stat())
        if trigger:
            return trigger
    except OSError:
        pass
    prefix = re.split(r"[-_\s]", path.stem, maxsplit=1)[0]
    return prefix if TOKEN.fullmatch(prefix) else ""
