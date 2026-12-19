# Data dictionary — original 40 columns

All continuous rasters are output at 30 m; source resolutions are recorded below. NoData=-9999 for float rasters, 0 for land cover. Blank listing fields remain missing. All listing-level fields are private pending source permission. The open GIS archive contains no listing records.

| Column | Data type / unit | Role | Privacy | Source | Date | Resolution / buffer | Notes |
|---|---|---|---|---|---|---|---|
| id | string | private identifier | private | workbook | collection | — | Original internal row ID |
| ilan_no | string | listing reference | private | listing | listing date | — | Never publish |
| listing_date | date | temporal descriptor | private when linked to listings | listing | 2026-11-20–2026-12-17 | day | Original ad date |
| url | string | reference | private | listing | collection | — | Never publish |
| neighbourhood | category | context | private for listings / open independent polygons | listing / OSM | 2026-12-18 | polygon | Public uses OSM spatial membership; original retained privately |
| ada_no | string | cadastral identifier | private | listing / cadastre | collection | — | Do not publish |
| parsel_no | string | cadastral identifier | private | listing / cadastre | collection | — | Do not publish |
| zoning_status | category | feature | private when linked to listings | listing | collection | parcel | Keep source text |
| area_m2 | float / m² | feature | private when linked to listings | listing | collection | parcel | Positive observed area |
| price_tl | float / TL | asking price | private when linked to listings | listing | collection | parcel | Not transaction price |
| unit_tl_m2 | float / TL/m² | target | private when linked to listings | price_tl / area_m2 | collection | parcel | Recalculated, not appraisal |
| floor_area_ratio | float / ratio | feature | private when linked to listings | listing | collection | parcel | Missing remains blank |
| max_height_m | float / m | feature | private when linked to listings | listing | collection | parcel | Missing remains blank |
| title_deed_status | category | feature | private listing field | listing | collection | parcel | No owner identity |
| seller_type | category | descriptor | private | listing | collection | parcel | Excluded from public candidate |
| location_how | category | provenance | private | manual collection | collection | — | Not model feature |
| tkgm_file | string | reference | private | manual collection | collection | — | Not public |
| latitude | float / degrees | coordinate | private when linked to listings | manual parcel map | collection | WGS84 | Reidentification risk: review |
| longitude | float / degrees | coordinate | private when linked to listings | manual parcel map | collection | WGS84 | Reidentification risk: review |
| collection_date | date | provenance | private | workbook | collection | day | Record collection window |
| x | float / m | coordinate | private when linked to listings | WGS84 transformed | 2026-12-18 | EPSG:32635 | Recomputed |
| y | float / m | coordinate | private when linked to listings | WGS84 transformed | 2026-12-18 | EPSG:32635 | Recomputed |
| ndvi_100m | float / ratio | feature | private when linked to listings | Sentinel-2 SR Harmonized | 2026-09-18–2026-12-17 | 20 m analysis / 100 m mean | NIR-red index |
| ndbi_100m | float / ratio | feature | private when linked to listings | Sentinel-2 SR Harmonized | 2026-09-18–2026-12-17 | 20 m analysis / 100 m mean | SWIR-NIR index |
| mndwi_100m | float / ratio | feature | private when linked to listings | Sentinel-2 SR Harmonized | 2026-09-18–2026-12-17 | 20 m analysis / 100 m mean | Green-SWIR index |
| night_light_500m | float / nW/cm²/sr | feature | private when linked to listings | NOAA VIIRS VCMSLCFG | 2025-10–2026-09 | 463.83 m / 500 m mean | 12-month median; cloud-free coverage >0 |
| elevation_m | float / m | feature | private when linked to listings | NASA SRTM | 2000 | ~30 m / 100 m mean | Negative terrain near coast possible; not auto-corrected |
| slope_deg | float / degrees | feature | private when linked to listings | NASA SRTM | 2000 | ~30 m / 100 m mean | Terrain slope |
| land_cover | integer / class | feature | private when linked to listings | ESA WorldCover v200 | 2021 | 10 m / 100 m mode | Categorical source code, not continuous |
| builtup_share_500m | float / fraction | feature | private when linked to listings | JRC GHSL P2023A | 2020 | 100 m / 500 m mean | Modelled epoch, built surface / 10000 |
| builtup_change_500m | float / difference | feature | private when linked to listings | JRC GHSL P2023A | 2015–2020 | 100 m / 500 m mean | 2020 minus 2015; modelled epochs |
| dist_city_center_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | main municipal town hall centroid (documented administrative centre proxy) |
| dist_main_road_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | motorway/trunk/primary/secondary incl. links |
| dist_public_transport_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | stops/platforms/stations |
| dist_school_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | schools |
| dist_hospital_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | hospitals |
| dist_park_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | parks |
| dist_water_m | float / m | feature | private when linked to listings | OSM via Geofabrik / Nominatim | 2026-12-18 | vector; shortest distance | coastline/river/canal |
| location_note | string | provenance | private | workbook | collection | — | No public free text |
| coord_source | category | provenance | private | workbook | collection | — | Original coordinate source |

Additional derived fields: point_id (candidate-local row ID), osm_neighbourhood (OSM polygon membership, private join), grid_id (30 m cell index). Grid contains geographic features only, not invented parcel details.

## WorldCover codes

| Code | Class |
|---|---|
| 10 | Tree cover |
| 20 | Shrubland |
| 30 | Grassland |
| 40 | Cropland |
| 50 | Built-up |
| 60 | Bare / sparse vegetation |
| 70 | Snow and ice |
| 80 | Permanent water bodies |
| 90 | Herbaceous wetland |
| 95 | Mangroves |
| 100 | Moss and lichen |
| 0 | NoData |

## Shapefile fields

| Original | DBF name |
|---|---|
| point_id | point_id |
| latitude | latitude |
| longitude | longitude |
| x | x |
| y | y |
| unit_tl_m2 | unit_tl_m2 |
| listing_date | list_date |
| price_tl | price_tl |
| area_m2 | area_m2 |
| floor_area_ratio | emsal |
| max_height_m | gabari_m |
| zoning_status | zoning |
| title_deed_status | deed |
| ndvi_100m | ndvi_100m |
| ndbi_100m | ndbi_100m |
| mndwi_100m | mndwi_100m |
| night_light_500m | night_500 |
| elevation_m | elev_m |
| slope_deg | slope_deg |
| land_cover | land_cover |
| builtup_share_500m | built_sh |
| builtup_change_500m | built_ch |
| dist_city_center_m | d_center |
| dist_main_road_m | d_road |
| dist_public_transport_m | d_trans |
| dist_school_m | d_school |
| dist_hospital_m | d_hosp |
| dist_park_m | d_park |
| dist_water_m | d_water |
| neighbourhood | mahalle |
