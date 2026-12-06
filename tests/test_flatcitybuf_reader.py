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
from pyramids_citymodels.readers.flatcitybuf import looks_like_flatcitybuf, parse_flatcitybuf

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
    monkeypatch.setitem(sys.modules, "flatcitybuf", None)  # makes `import flatcitybuf` raise ImportError
    with pytest.raises(CityModelError, match=r"pyramids-citymodels\[flatcitybuf\]"):
        parse_flatcitybuf(str(DATA / "single_feature.fcb"))
