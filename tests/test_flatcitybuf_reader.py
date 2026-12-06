"""Tests for the read-only FlatCityBuf (.fcb) driver (issue #89).

FlatCityBuf is a cloud-optimised CityJSON encoding (FlatBuffers); each feature is a ``CityJSONFeature``.
The driver feeds the optional ``flatcitybuf`` reader's per-feature output through the existing CityJSON
parse path and merges the features into one :class:`CityModel`, so reading a ``.fcb`` yields the same
features and footprints as the equivalent CityJSON.

Tests that actually decode a ``.fcb`` need the optional ``[flatcitybuf]`` extra and are marked
``flatcitybuf`` (deselected on a bare install). The magic-sniff and missing-extra tests are
dependency-free — they import no ``flatcitybuf`` — so they run everywhere, including the bare-wheel job.
``flatcitybuf`` is never imported at module scope, so this module collects without the extra.
"""

import sys
from pathlib import Path

import pyramids  # noqa: F401  # isort:skip  (keep first — see conftest)

import pytest
from pyramids.feature import FeatureCollection

from pyramids_citymodels.drivers.flatcitybuf import FlatCityBufDriver
from pyramids_citymodels.errors import CityModelError
from pyramids_citymodels.readers.flatcitybuf import (
    looks_like_flatcitybuf,
    parse_flatcitybuf,
)

DATA = Path(__file__).resolve().parent / "data"


def _bounds(frame: "FeatureCollection") -> tuple[float, ...]:
    """The rounded (minx, miny, maxx, maxy) extent of a read-back FeatureCollection."""
    return tuple(round(float(v), 6) for v in frame.total_bounds)


@pytest.mark.flatcitybuf
def test_read_fcb_matches_cityjson_twin():
    """Reading ``single_feature.fcb`` yields the same feature count and footprint as its CityJSON twin."""
    fcb_frame = FeatureCollection.read_file(str(DATA / "single_feature.fcb"))
    cityjson_frame = FeatureCollection.read_file(str(DATA / "single_feature.city.json"))
    assert len(fcb_frame) == len(cityjson_frame) == 1
    assert _bounds(fcb_frame) == _bounds(cityjson_frame)


@pytest.mark.flatcitybuf
def test_read_fcb_carries_object_attributes():
    """City-object type and attributes survive the FlatCityBuf read."""
    model = parse_flatcitybuf(str(DATA / "single_feature.fcb"))
    obj = model.objects["only"]
    assert obj.type == "Building"
    assert obj.attributes["name"] == "solo"
    assert obj.attributes["n"] == 1


@pytest.mark.flatcitybuf
def test_read_fcb_propagates_crs_and_metadata():
    """The CRS and document metadata on the FlatCityBuf header reach the model."""
    model = parse_flatcitybuf(str(DATA / "header_metadata_full.fcb"))
    assert model.crs is not None
    assert model.metadata.get("identifier") == "urn:example:dataset:1"
    assert model.source_format == "FlatCityBuf"


def test_can_open_sniffs_magic_without_the_extra():
    """``can_open`` recognises the FlatCityBuf magic and declines a CityJSON ``.json`` — no extra needed."""
    assert FlatCityBufDriver.can_open(str(DATA / "single_feature.fcb")) is True
    assert FlatCityBufDriver.can_open(str(DATA / "single_feature.city.json")) is False
    assert looks_like_flatcitybuf(b"not an fcb file at all") is False


def test_missing_extra_raises_actionable_error(monkeypatch):
    """Without the ``flatcitybuf`` extra, reading a ``.fcb`` raises a clear install-the-extra error."""
    monkeypatch.setitem(
        sys.modules, "flatcitybuf", None
    )  # makes `import flatcitybuf` raise ImportError
    with pytest.raises(CityModelError, match=r"pyramids-citymodels\[flatcitybuf\]"):
        parse_flatcitybuf(str(DATA / "single_feature.fcb"))


# --- branch coverage via a stand-in backend (no real extra needed, so these run on the bare wheel too) ---


def _fake_flatcitybuf(features: list, meta: dict):
    """A stand-in ``flatcitybuf`` module whose reader yields ``features`` with header metadata ``meta``.

    Exercises the per-feature merge, header-Extension, and empty-file branches of
    :func:`parse_flatcitybuf` deterministically, without the real optional backend.
    """
    import types

    header = object()
    reader = types.SimpleNamespace(header=header, select_all=lambda: iter(features))
    module = types.ModuleType("flatcitybuf")
    module.FcbReader = types.SimpleNamespace(open_file=lambda path: reader)
    module.to_cityjson_metadata = lambda hdr: meta
    module.to_cityjson_feature = lambda feature, hdr: feature
    return module


def _feature(object_id: str, x: float) -> dict:
    """A minimal one-Building ``CityJSONFeature`` with a triangle offset by ``x`` on the X axis."""
    return {
        "type": "CityJSONFeature",
        "id": object_id,
        "CityObjects": {
            object_id: {
                "type": "Building",
                "geometry": [
                    {"type": "MultiSurface", "lod": "1", "boundaries": [[[0, 1, 2]]]}
                ],
            }
        },
        "vertices": [[x, 0, 0], [x + 1, 0, 0], [x + 1, 1, 0]],
    }


_BASE_META = {
    "type": "CityJSON",
    "version": "2.0",
    "transform": {"scale": [1.0, 1.0, 1.0], "translate": [0.0, 0.0, 0.0]},
    "metadata": {},
}


def test_parse_merges_multiple_features(monkeypatch):
    """Objects from every FlatCityBuf feature land in one merged model."""
    features = [_feature("a", 0.0), _feature("b", 10.0)]
    monkeypatch.setitem(
        sys.modules, "flatcitybuf", _fake_flatcitybuf(features, _BASE_META)
    )
    model = parse_flatcitybuf("ignored-by-fake.fcb")
    assert set(model.objects) == {"a", "b"}
    assert model.source_format == "FlatCityBuf"


def test_parse_carries_header_extensions_and_global_appearance(monkeypatch):
    """A CityJSON Extension and a global appearance pool declared on the header reach the model."""
    meta = dict(
        _BASE_META,
        extensions={"Noise": {"url": "http://example/noise", "version": "1.0"}},
        appearance={"materials": [{"name": "concrete"}]},
    )
    monkeypatch.setitem(
        sys.modules, "flatcitybuf", _fake_flatcitybuf([_feature("a", 0.0)], meta)
    )
    model = parse_flatcitybuf("ignored-by-fake.fcb")
    assert "Noise" in model.extensions
    assert model.appearances.get("materials") == [{"name": "concrete"}]


def test_parse_empty_fcb_yields_empty_model(monkeypatch):
    """A header with no features yields an empty model that still carries the header."""
    monkeypatch.setitem(sys.modules, "flatcitybuf", _fake_flatcitybuf([], _BASE_META))
    model = parse_flatcitybuf("ignored-by-fake.fcb")
    assert model.objects == {}
    assert model.source_format == "FlatCityBuf"


def test_parse_rejects_non_path_source():
    """``parse_flatcitybuf`` needs a file path, not bytes or a decoded object — raised before any import."""
    with pytest.raises(CityModelError, match="reads a .fcb file path"):
        parse_flatcitybuf(12345)


def test_magic_sniff_handles_streams_and_missing_files():
    """``looks_like_flatcitybuf`` reads a binary stream, and declines a short one or a missing path."""
    import io

    assert looks_like_flatcitybuf(io.BytesIO(b"fcbXfcbY and more bytes")) is True
    assert (
        looks_like_flatcitybuf(io.BytesIO(b"fcb")) is False
    )  # shorter than the 8-byte magic
    assert looks_like_flatcitybuf(str(DATA / "does-not-exist.fcb")) is False
    assert (
        looks_like_flatcitybuf(12345) is False
    )  # an unsupported source type is simply declined


def test_magic_sniff_tolerates_awkward_streams():
    """A stream that cannot report, restore, or read its position never raises — it just declines or reads."""
    import io

    class _NoTell(io.BytesIO):
        def tell(
            self,
        ):  # non-seekable: tell() unavailable -> position is treated as unknown
            raise OSError("no tell")

    class _NoSeek(io.BytesIO):
        def seek(
            self, *args, **kwargs
        ):  # restoring the read position fails but the head was read
            raise OSError("no seek")

    class _BadRead:
        def read(self, size=-1):  # reading the head fails entirely
            raise OSError("boom")

    assert looks_like_flatcitybuf(_NoTell(b"fcbXfcbYrest")) is True
    assert looks_like_flatcitybuf(_NoSeek(b"fcbXfcbYrest")) is True
    assert looks_like_flatcitybuf(_BadRead()) is False


def test_sample_bounds_the_whole_model_not_each_feature(monkeypatch):
    """``sample`` keeps a count over ALL features combined, not that count per feature (issue #89, H1)."""
    from pyramids_citymodels.options import ObjectFilter

    features = [_feature(f"f{i}", float(i) * 10) for i in range(5)]
    monkeypatch.setitem(
        sys.modules, "flatcitybuf", _fake_flatcitybuf(features, _BASE_META)
    )
    model = parse_flatcitybuf(
        "ignored-by-fake.fcb", ObjectFilter.coerce(sample=2, seed=0)
    )
    assert (
        len(model.objects) == 2
    )  # not 5 — the sample is drawn once over the merged model
