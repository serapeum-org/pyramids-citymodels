"""Parse FlatCityBuf (``.fcb``) into the shared IR (issue #89).

FlatCityBuf is a cloud-optimised CityJSON encoding: a FlatBuffers container with a packed R-tree
spatial index and B+-tree attribute indices, holding the CityJSON data model. The optional
``flatcitybuf`` package (the ``[flatcitybuf]`` extra) decodes it into **CityJSONSeq**-shaped data — a
header (``transform`` / ``metadata`` / version, plus any appearance palette or Extensions) and one
``CityJSONFeature`` per city feature, each with its own local, quantized ``vertices``.

:func:`parse_flatcitybuf` reuses the CityJSON reader instead of re-implementing one: it combines the
header with each feature into a standalone CityJSON document and runs it through
:func:`~pyramids_citymodels.readers.cityjson.parse_cityjson` (which applies the ``transform``,
dereferences boundaries, and carries semantics / Extensions), then merges the per-feature models into
one. Because ``parse_cityjson`` dereferences boundaries to coordinate tuples, merging the per-feature
models carries no vertex-index clash. The ``flatcitybuf`` import is lazy — only the read path needs it,
so a bare install reads the other city-model formats unchanged.

Scope / known limitation (this first version): geometry, semantic surfaces, attributes, CRS and
document metadata are read; **per-feature appearance pools** (materials / textures) are NOT merged into
the model-level appearance pool — FlatCityBuf stores one self-contained appearance pool per feature, and
unifying them needs cross-feature material/texture index remapping, which is a follow-up. Footprint and
attribute output is unaffected. A global appearance pool declared once on the header is still carried.
"""

import pyramids  # noqa: F401  # isort:skip  (keep first — activates vendored osgeo; see __init__)

import os
from dataclasses import replace
from typing import Any

from pyramids_citymodels.errors import CityModelError
from pyramids_citymodels.ir import CityModel
from pyramids_citymodels.options import ObjectFilter
from pyramids_citymodels.readers.cityjson import parse_cityjson

__all__ = ["looks_like_flatcitybuf", "parse_flatcitybuf"]

# FlatCityBuf files begin with the magic bytes b"fcb" at [0:3] and repeat them at [4:7]; byte 3 is the
# format version. Mirrors fcb_core::check_magic_bytes — checked here WITHOUT importing flatcitybuf, so
# the driver's `can_open` stays dependency-free (a bare install still recognises a `.fcb`).
_MAGIC = b"fcb"
_MAGIC_LEN = 8


def _read_stream_head(stream: Any) -> "bytes | None":
    """Read the first ``_MAGIC_LEN`` bytes of an open binary stream, restoring its position if it can.

    Never raises: a stream that cannot report, read, or restore its position yields ``None`` (read
    failed) or its head regardless (tell/seek failed). A text stream (non-bytes read) yields ``None``.
    """
    try:
        position = stream.tell()
    except Exception:  # noqa: BLE001 - a non-seekable stream still yields a readable head
        position = None
    try:
        head = stream.read(_MAGIC_LEN)
    except Exception:  # noqa: BLE001
        return None
    if position is not None:
        try:
            stream.seek(position)
        except Exception:  # noqa: BLE001
            pass
    return bytes(head) if isinstance(head, (bytes, bytearray)) else None


def _magic_head(source: Any) -> "bytes | None":
    """Return the first ``_MAGIC_LEN`` bytes of ``source`` (path, bytes, or binary file), or ``None``.

    Never raises: a missing file, a text stream, or an unreadable source yields ``None``.
    """
    if isinstance(source, (bytes, bytearray)):
        return bytes(source[:_MAGIC_LEN])
    if hasattr(source, "read"):
        return _read_stream_head(source)
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as handle:
                return handle.read(_MAGIC_LEN)
        except OSError:
            return None
    return None


def looks_like_flatcitybuf(source: Any) -> bool:
    """Return ``True`` when ``source`` begins with the FlatCityBuf magic bytes.

    This is the content sniff the driver's ``can_open`` uses. It reads only the first few bytes and
    imports nothing, so it works on a bare install (no ``[flatcitybuf]`` extra) and never raises — a
    missing file, a text document, or a short stream simply returns ``False``.

    Examples:
        - A FlatCityBuf file is recognised by its magic; other content is declined:
            ```python
            >>> looks_like_flatcitybuf(b"fcbXfcbY and the rest of the file")
            True
            >>> looks_like_flatcitybuf(b'{"type": "CityJSON"}')
            False

            ```
    """
    head = _magic_head(source)
    return (
        head is not None
        and len(head) >= _MAGIC_LEN
        and head[0:3] == _MAGIC
        and head[4:7] == _MAGIC
    )


def _import_flatcitybuf() -> Any:
    """Import the optional ``flatcitybuf`` backend, or raise a clear "install the extra" error.

    Reading a ``.fcb`` is an opt-in runtime extra — a bare install reads the other city-model formats,
    and only a FlatCityBuf read needs this backend — so the import is lazy and its absence raises an
    actionable :class:`~pyramids_citymodels.errors.CityModelError` rather than a bare ``ImportError``.

    Returns:
        The imported ``flatcitybuf`` module.

    Raises:
        CityModelError: When ``flatcitybuf`` is not importable (the ``[flatcitybuf]`` extra is not
            installed), naming the extra to install.
    """
    try:
        import flatcitybuf
    except ImportError as exc:
        raise CityModelError(
            "Reading a FlatCityBuf (.fcb) file needs the optional 'flatcitybuf' package; install it "
            "with `pip install pyramids-citymodels[flatcitybuf]`"
        ) from exc
    return flatcitybuf


def parse_flatcitybuf(source: Any, selector: "ObjectFilter | None" = None) -> CityModel:
    """Parse a FlatCityBuf (``.fcb``) file into a :class:`~pyramids_citymodels.ir.CityModel`.

    Each FlatCityBuf feature is a ``CityJSONFeature`` with its own local, quantized ``vertices``; this
    combines the header (``transform`` / CRS / metadata / appearance / Extensions) with each feature
    into a standalone CityJSON document, parses it with
    :func:`~pyramids_citymodels.readers.cityjson.parse_cityjson`, and merges the per-feature objects
    into one model.

    Args:
        source: A path to a ``.fcb`` file (``str`` or :class:`os.PathLike`). Only local files are
            supported; remote HTTP-range reading is out of scope for now.
        selector: An optional :class:`~pyramids_citymodels.options.ObjectFilter`. The per-object
            criteria (id / type / attributes / bbox / exclude) are applied per feature, before a
            geometry is dereferenced; the count-bounded random ``sample`` is drawn **once** over the
            whole merged model (so ``sample=N`` keeps N objects from the file, not N per feature).
            ``None`` reads every object.

    Returns:
        The merged city model, ``source_format`` set to ``"FlatCityBuf"``, with every (kept) boundary
        dereferenced to transformed coordinate tuples.

    Raises:
        CityModelError: If the ``[flatcitybuf]`` extra is not installed, or ``source`` is not a path.
    """
    if not isinstance(source, (str, os.PathLike)):
        raise CityModelError(
            f"parse_flatcitybuf reads a .fcb file path, not {type(source).__name__}"
        )
    flatcitybuf = _import_flatcitybuf()

    reader = flatcitybuf.FcbReader.open_file(os.fspath(source))
    header = reader.header
    meta = flatcitybuf.to_cityjson_metadata(header)
    base: dict[str, Any] = {
        "type": "CityJSON",
        "version": meta.get("version"),
        "transform": meta.get("transform"),
        "metadata": meta.get("metadata", {}) or {},
    }
    if meta.get("appearance") is not None:
        base["appearance"] = meta["appearance"]
    if meta.get("extensions") is not None:
        base["extensions"] = meta["extensions"]

    # The per-object filters (id / type / attributes / bbox / exclude) are applied per feature — each
    # matches one object at a time, so they compose correctly across the merge. The random ``sample`` is
    # count-bounded, so it must be drawn ONCE over the whole merged model (as ``parse_cityjson`` does on a
    # single document), never re-applied per feature; strip it from the per-feature selector here and
    # apply it after merging.
    per_feature_selector = (
        replace(selector, sample=None, seed=None) if selector is not None else None
    )

    merged: CityModel | None = None
    for feature in reader.select_all():
        cityjson_feature = flatcitybuf.to_cityjson_feature(feature, header)
        document = dict(base)
        document["CityObjects"] = cityjson_feature.get("CityObjects", {})
        document["vertices"] = cityjson_feature.get("vertices", [])
        # Appearance: a global pool declared on the header is carried (see ``base`` above). A
        # *per-feature* appearance pool — which FlatCityBuf emits for textured data, one self-contained
        # pool per feature — is deliberately NOT merged into the single model-level pool here: doing so
        # correctly needs cross-feature material/texture index remapping, which is a follow-up (see the
        # module docstring). Footprint and attribute output is unaffected; only full material/texture
        # round-trip is deferred.
        model = parse_cityjson(document, per_feature_selector)
        if merged is None:
            merged = model
        else:
            merged.objects.update(model.objects)

    if (
        merged is None
    ):  # a header with no features: an empty model that still carries the header info
        empty = dict(base)
        empty["CityObjects"] = {}
        empty["vertices"] = []
        merged = parse_cityjson(empty, per_feature_selector)

    # Draw the count-bounded random sample once, over every object that survived the per-feature filters
    # across all features — so ``sample=N`` keeps N objects from the whole file, not N per feature.
    if selector is not None and selector.sample is not None and merged.objects:
        kept = selector.sample_ids(list(merged.objects))
        merged.objects = {
            object_id: obj
            for object_id, obj in merged.objects.items()
            if object_id in kept
        }

    merged.source_format = "FlatCityBuf"
    return merged
