from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from come_a_little_bit_closer.data.schemas import (
    CityLocation,
    CitySearchResponse,
    GeocodingSettings,
)


class CityGeocoder:
    def __init__(self, settings: GeocodingSettings) -> None:
        self.settings = settings

    @lru_cache(maxsize=256)
    def search(self, city: str) -> tuple[CityLocation, ...]:
        query = urlencode(
            {"name": city, "count": 5, "language": "en", "format": "json"}
        )
        request = Request(
            f"{self.settings.url}?{query}",
            headers={"User-Agent": "ComeALittleCloser/0.1 (radio explorer)"},
        )
        with urlopen(request, timeout=self.settings.timeout_seconds) as response:
            return tuple(
                CitySearchResponse.model_validate_json(response.read()).results
            )
