"""Read and write tags stored inside JPEG files, the way Windows Explorer shows them.

Where tags go
  * XMP packet (APP1 "http://ns.adobe.com/xap/1.0/"): dc:subject and
    MicrosoftPhoto:LastKeywordXMP. This is what Explorer's "Tags" column reads.
  * EXIF XPKeywords (0x9C9E) is updated only when the file already has it, by
    editing that one entry in place. The rest of the EXIF block is never rebuilt.

Safety
  * The compressed image data (from the SOS marker to the end of the file) is
    copied byte for byte and checked again after writing, so picture quality is
    never touched.
  * The new file is written to a temp file next to the original, verified, and
    only then swapped in with os.replace(). The original modification time is kept.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

JPEG_EXTS = {".jpg", ".jpeg", ".jpe"}
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
EXIF_HEADER = b"Exif\x00\x00"
MAX_SEGMENT = 65533  # payload bytes allowed after the 2-byte length

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "MicrosoftPhoto": "http://ns.microsoft.com/photo/1.0/",
}
RDF = "{%s}" % NS["rdf"]
DC_SUBJECT = "{%s}subject" % NS["dc"]
MS_KEYWORDS = "{%s}LastKeywordXMP" % NS["MicrosoftPhoto"]
XP_KEYWORDS = 0x9C9E


class FileTagError(Exception):
    """Raised when tags could not be written safely. The original file is unchanged."""


def supports(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in JPEG_EXTS


# --------------------------------------------------------------------------- JPEG segments
def split_jpeg(data: bytes) -> tuple[list[tuple[int, bytes]], bytes]:
    """Split JPEG bytes into header segments [(marker, payload)] and the rest (from SOS on)."""
    if data[:2] != b"\xff\xd8":
        raise FileTagError("JPEG 파일이 아닙니다")
    pos = 2
    segments: list[tuple[int, bytes]] = []
    n = len(data)
    while pos < n:
        if data[pos] != 0xFF:
            raise FileTagError("JPEG 구조를 읽을 수 없습니다")
        while pos < n and data[pos] == 0xFF:  # fill bytes
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xDA:  # start of scan: everything from here is image data
            return segments, data[pos - 2:]
        if marker in (0x01,) or 0xD0 <= marker <= 0xD7:
            segments.append((marker, b""))
            continue
        if pos + 2 > n:
            break
        (length,) = struct.unpack(">H", data[pos:pos + 2])
        if length < 2 or pos + length > n:
            raise FileTagError("JPEG 구조를 읽을 수 없습니다")
        segments.append((marker, data[pos + 2:pos + length]))
        pos += length
    raise FileTagError("JPEG 이미지 데이터를 찾지 못했습니다")


def join_jpeg(segments: list[tuple[int, bytes]], rest: bytes) -> bytes:
    out = bytearray(b"\xff\xd8")
    for marker, payload in segments:
        out += bytes((0xFF, marker))
        if marker in (0x01,) or 0xD0 <= marker <= 0xD7:
            continue
        if len(payload) > MAX_SEGMENT:
            raise FileTagError("메타데이터가 너무 큽니다")
        out += struct.pack(">H", len(payload) + 2) + payload
    out += rest
    return bytes(out)


def image_data(data: bytes) -> bytes:
    return split_jpeg(data)[1]


# --------------------------------------------------------------------------- XMP
def _xmp_payload(segments) -> Optional[bytes]:
    for marker, payload in segments:
        if marker == 0xE1 and payload.startswith(XMP_HEADER):
            return payload[len(XMP_HEADER):]
    return None


def _register_namespaces(xml_text: str) -> None:
    for prefix, uri in re.findall(r'xmlns:([A-Za-z_][\w.-]*)="([^"]+)"', xml_text):
        try:
            ET.register_namespace(prefix, uri)
        except ValueError:
            pass
    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)


def _xml_body(packet: bytes) -> str:
    text = packet.decode("utf-8", "ignore")
    start = text.find("<x:xmpmeta")
    if start < 0:
        start = text.find("<rdf:RDF")
    end_tag = "</x:xmpmeta>" if "<x:xmpmeta" in text else "</rdf:RDF>"
    end = text.find(end_tag)
    if start < 0 or end < 0:
        raise FileTagError("XMP를 읽을 수 없습니다")
    return text[start:end + len(end_tag)]


def _bag_items(desc: ET.Element, tag: str) -> list[str]:
    el = desc.find(tag)
    if el is None:
        value = desc.get(tag)
        return [v.strip() for v in value.split(";")] if value else []
    return [(li.text or "").strip() for li in el.iter(RDF + "li") if (li.text or "").strip()]


def tags_from_xmp(packet: bytes) -> list[str]:
    root = ET.fromstring(_xml_body(packet))
    subject, ms = [], []
    for desc in root.iter(RDF + "Description"):
        subject += _bag_items(desc, DC_SUBJECT)
        ms += _bag_items(desc, MS_KEYWORDS)
    return _dedupe(subject or ms)


def _set_bag(desc: ET.Element, tag: str, values: list[str]) -> None:
    if values:
        el = ET.SubElement(desc, tag)
        bag = ET.SubElement(el, RDF + "Bag")
        for v in values:
            ET.SubElement(bag, RDF + "li").text = v


def build_xmp(existing: Optional[bytes], tags: list[str]) -> bytes:
    """Return a new XMP packet with the given tags, keeping every other property."""
    if existing:
        body = _xml_body(existing)
        _register_namespaces(body)
        root = ET.fromstring(body)
    else:
        _register_namespaces("")
        root = ET.Element("{adobe:ns:meta/}xmpmeta")
        ET.SubElement(root, RDF + "RDF")
    rdf = root if root.tag == RDF + "RDF" else root.find(RDF + "RDF")
    if rdf is None:
        raise FileTagError("XMP 구조를 읽을 수 없습니다")
    descs = list(rdf.findall(RDF + "Description"))
    for desc in descs:
        for t in (DC_SUBJECT, MS_KEYWORDS):
            for el in desc.findall(t):
                desc.remove(el)
            if t in desc.attrib:
                del desc.attrib[t]
    if descs:
        target = descs[0]
    else:
        target = ET.SubElement(rdf, RDF + "Description", {RDF + "about": ""})
    _set_bag(target, DC_SUBJECT, tags)
    _set_bag(target, MS_KEYWORDS, tags)
    xml = ET.tostring(root, encoding="unicode")
    packet = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        + xml
        + "\n" + " " * 512 + '\n<?xpacket end="w"?>'
    )
    return packet.encode("utf-8")


# --------------------------------------------------------------------------- EXIF XPKeywords
def _exif_payload_index(segments) -> Optional[int]:
    for i, (marker, payload) in enumerate(segments):
        if marker == 0xE1 and payload.startswith(EXIF_HEADER):
            return i
    return None


def _xp_entry(tiff: bytes) -> Optional[tuple[str, int, int, int]]:
    """Find XPKeywords in IFD0. Returns (byte order, entry offset, count, value offset)."""
    if len(tiff) < 8:
        return None
    order = "<" if tiff[:2] == b"II" else ">" if tiff[:2] == b"MM" else None
    if order is None:
        return None
    (ifd0,) = struct.unpack(order + "I", tiff[4:8])
    if ifd0 + 2 > len(tiff):
        return None
    (count,) = struct.unpack(order + "H", tiff[ifd0:ifd0 + 2])
    for i in range(count):
        e = ifd0 + 2 + 12 * i
        if e + 12 > len(tiff):
            return None
        tag, typ, n = struct.unpack(order + "HHI", tiff[e:e + 8])
        if tag == XP_KEYWORDS:
            if typ != 1:
                return None
            if n <= 4:
                value_at = e + 8
            else:
                (value_at,) = struct.unpack(order + "I", tiff[e + 8:e + 12])
            return order, e, n, value_at
    return None


def tags_from_exif(payload: bytes) -> list[str]:
    tiff = payload[len(EXIF_HEADER):]
    found = _xp_entry(tiff)
    if not found:
        return []
    _, _, n, at = found
    raw = tiff[at:at + n]
    text = raw.decode("utf-16-le", "ignore").split("\x00", 1)[0]
    return _dedupe(t.strip() for t in text.split(";"))


def update_exif_keywords(payload: bytes, tags: list[str]) -> bytes:
    """Rewrite only the XPKeywords value. Returns payload unchanged if the entry is absent."""
    tiff = bytearray(payload[len(EXIF_HEADER):])
    found = _xp_entry(bytes(tiff))
    if not found:
        return payload
    order, entry, n, at = found
    value = ";".join(tags).encode("utf-16-le") + b"\x00\x00"
    if len(value) <= n:
        tiff[at:at + n] = value + b"\x00" * (n - len(value))
    else:
        if len(tiff) % 2:
            tiff += b"\x00"
        new_at = len(tiff)
        tiff += value
        tiff[entry + 4:entry + 12] = struct.pack(order + "II", len(value), new_at)
    return EXIF_HEADER + bytes(tiff)


# --------------------------------------------------------------------------- public API
def _dedupe(items: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for t in items:
        t = (t or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def read_tags(path: str | os.PathLike) -> list[str]:
    if not supports(path):
        return []
    with open(path, "rb") as f:
        head = f.read(4 * 65536)
    try:
        segments, _ = split_jpeg(head)
    except FileTagError:
        # header bigger than what we read, or not a JPEG: read whole file once
        with open(path, "rb") as f:
            data = f.read()
        try:
            segments, _ = split_jpeg(data)
        except FileTagError:
            return []
    xmp = _xmp_payload(segments)
    if xmp:
        try:
            tags = tags_from_xmp(xmp)
            if tags:
                return tags
        except Exception:
            pass
    idx = _exif_payload_index(segments)
    if idx is not None:
        try:
            return tags_from_exif(segments[idx][1])
        except Exception:
            return []
    return []


def build_tagged_jpeg(data: bytes, tags: list[str]) -> bytes:
    """Return new JPEG bytes carrying `tags`. Image data is copied unchanged."""
    tags = _dedupe(tags)
    segments, rest = split_jpeg(data)
    xmp_old = _xmp_payload(segments)
    xmp_new = XMP_HEADER + build_xmp(xmp_old, tags)
    if len(xmp_new) > MAX_SEGMENT:
        raise FileTagError("태그가 너무 많아 파일에 쓸 수 없습니다")

    new_segments = []
    placed = False
    for marker, payload in segments:
        if marker == 0xE1 and payload.startswith(XMP_HEADER):
            if not placed:
                new_segments.append((marker, xmp_new))
                placed = True
            continue
        if marker == 0xE1 and payload.startswith(EXIF_HEADER):
            new_payload = update_exif_keywords(payload, tags)
            if len(new_payload) > MAX_SEGMENT:
                new_payload = payload
            new_segments.append((marker, new_payload))
            continue
        new_segments.append((marker, payload))
    if not placed:
        # put XMP right after APP0/APP1(Exif) so readers find it early
        insert_at = 0
        for i, (marker, payload) in enumerate(new_segments):
            if marker == 0xE0 or (marker == 0xE1 and payload.startswith(EXIF_HEADER)):
                insert_at = i + 1
        new_segments.insert(insert_at, (0xE1, xmp_new))
    return join_jpeg(new_segments, rest)


def write_tags(path: str | os.PathLike, tags: list[str]) -> None:
    """Safely store tags inside a JPEG. Raises FileTagError and leaves the file as it was on failure."""
    path = os.fspath(path)
    if not supports(path):
        raise FileTagError("JPEG 파일만 태그를 쓸 수 있습니다")
    if not os.access(path, os.W_OK):
        raise FileTagError("읽기 전용 파일입니다")
    st = os.stat(path)
    with open(path, "rb") as f:
        original = f.read()
    new_bytes = build_tagged_jpeg(original, tags)
    if new_bytes == original:
        return

    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".optag_", suffix=".jpg", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(new_bytes)
            f.flush()
            os.fsync(f.fileno())
        _verify(original, tmp, tags)
        try:
            shutil.copymode(path, tmp)
        except OSError:
            pass
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        _check_unchanged(path, st)
        os.replace(tmp, path)
    except FileTagError:
        _silent_remove(tmp)
        raise
    except OSError as e:
        _silent_remove(tmp)
        raise FileTagError(f"파일을 쓸 수 없습니다: {e.strerror or e}") from e
    except Exception as e:  # anything unexpected: keep the original
        _silent_remove(tmp)
        raise FileTagError(f"검증 실패: {e}") from e


def _check_unchanged(path: str, before: os.stat_result) -> None:
    """Refuse to replace a file that was moved, deleted or changed while we prepared the new version."""
    try:
        now = os.stat(path)
    except OSError:
        raise FileTagError("쓰는 동안 파일이 옮겨지거나 지워졌습니다") from None
    if (now.st_size, now.st_mtime_ns, now.st_ino) != (before.st_size, before.st_mtime_ns, before.st_ino):
        raise FileTagError("쓰는 동안 파일이 바뀌었습니다")


def _verify(original: bytes, tmp_path: str, tags: list[str]) -> None:
    from PIL import Image

    with open(tmp_path, "rb") as f:
        written = f.read()
    if image_data(written) != image_data(original):
        raise FileTagError("이미지 데이터가 달라져서 쓰지 않았습니다")
    with Image.open(tmp_path) as im:
        im.draft("RGB", (64, 64))
        im.load()
    if [t.lower() for t in read_tags(tmp_path)] != [t.lower() for t in _dedupe(tags)]:
        raise FileTagError("쓴 태그를 다시 읽지 못했습니다")


def _silent_remove(p: str) -> None:
    try:
        os.remove(p)
    except OSError:
        pass
