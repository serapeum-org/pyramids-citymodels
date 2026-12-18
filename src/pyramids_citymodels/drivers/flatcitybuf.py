"""The FlatCityBuf vector driver (issue #89).

Registered into the ``pyramids.vector_drivers`` entry-point group alongside the CityJSON, CityGML and
3D Tiles drivers, this is what ``FeatureCollection.read_file`` dispatches a FlatCityBuf (``.fcb``) read
into. It follows the class-attribute contract pyramids' registry reads without constructing the driver,
so discovery imports neither the reader nor the optional ``flatcitybuf`` backend.

``.fcb`` is a FlatBuffers container, so :meth:`can_open` sniffs the FlatCityBuf **magic bytes** rather
than a suffix — and does so without importing ``flatcitybuf``, so a bare install still recognises the
format. The driver keeps ``extra = None`` (it is **not** gated at discovery): reading a ``.fcb``
imports ``flatcitybuf`` lazily inside :meth:`read` and raises a clear "install the ``[flatcitybuf]``
extra" error when it is missing, rather than being silently skipped at discovery and leaving the user
with GDAL's opaque "not recognized" error — the same reasoning that keeps the 3D Tiles driver's Draco
backend lazy. Reading is the only capability; writing ``.fcb`` is out of scope (the upstream library is
read-only).
"""

import pyramids  # noqa: F401  # isort:skip  (keep first — activates vendored osgeo; see __init__)

from typing import Any


class FlatCityBufDriver:
    """Read FlatCityBuf (``.fcb``) — cloud-optimised CityJSON — as a ``FeatureCollection``."""

    name = "flatcitybuf"
    long_name = "FlatCityBuf (cloud-optimised CityJSON — FlatBuffers)"
    api_version = 1
    suffixes = (".fcb",)
    schemes: tuple[str, ...] = ()
    capabilities = frozenset({"read"})
    #: Not a discovery gate: the driver is always discovered so a bare-install `.fcb` read raises a
    #: clear "install the [flatcitybuf] extra" error (mirroring the 3D Tiles/Draco precedent), rather
    #: than being skipped and falling through to GDAL. The `flatcitybuf` import is lazy, inside `read`.
    extra: str | None = None

    @classmethod
    def can_open(cls, source: Any) -> bool:
        """Return ``True`` only when ``source`` begins with the FlatCityBuf magic bytes.

        Sniffs the magic rather than trusting the suffix, and imports nothing, so it works on a bare
        install and never raises.

        Examples:
            - A FlatCityBuf file is claimed; a CityJSON document sharing nothing but intent is declined:
                ```python
                >>> FlatCityBufDriver.can_open(b"fcbXfcbY and the rest of the file")
                True
                >>> FlatCityBufDriver.can_open('{"type": "CityJSON", "CityObjects": {}}')
                False

                ```
        """
        from pyramids_citymodels.readers.flatcitybuf import looks_like_flatcitybuf

        return looks_like_flatcitybuf(source)

    def read(self, source: Any, **kwargs: Any) -> Any:
        """Parse ``source`` and flatten it into a :class:`pyramids.feature.FeatureCollection`.

        Keyword Args:
            ids: Read only objects with these ids (a str or iterable of strings).
            types: Read only objects of these types (e.g. ``"Building"``).
            attributes: Read only objects whose attributes satisfy these criteria (scalar equality or a
                predicate mapping such as ``{"ge": 10}``).
            bbox: ``(xmin, ymin, xmax, ymax)`` prefilter in the file's CRS.
            exclude: ids/types/attributes to drop (the negation of the keep criteria).
            sample: Keep a random subset — a ``float`` fraction or an ``int`` count — of the matches.
            seed: Seed for ``sample``, for a reproducible subset.
            strategy: ``"footprint"`` or ``"semantic_surfaces"`` (default).
            lod: Level of detail to select; ``None`` takes the highest present.
            geometry_dimension: ``"xyz"`` (default) keeps Z, ``"xy"`` drops it.
            child_inherits_parent_attributes: Whether child rows carry parent attributes.

        Raises:
            CityModelError: If the optional ``[flatcitybuf]`` extra is not installed.
        """
        from pyramids_citymodels.flatten import to_feature_collection
        from pyramids_citymodels.options import ObjectFilter
        from pyramids_citymodels.readers.flatcitybuf import parse_flatcitybuf

        selector = ObjectFilter.coerce(
            ids=kwargs.pop("ids", None),
            types=kwargs.pop("types", None),
            attributes=kwargs.pop("attributes", None),
            bbox=kwargs.pop("bbox", None),
            exclude=kwargs.pop("exclude", None),
            sample=kwargs.pop("sample", None),
            seed=kwargs.pop("seed", None),
        )
        model = parse_flatcitybuf(source, selector)
        return to_feature_collection(model, **kwargs)
