// CME434 | Tuzla GIS extraction | EPSG:32635
// Run first with EXPORT = false; review Console and imagery before exporting.
var EXPORT = false;
var FOLDER = 'CME434_GEE_Tuzla';
var CRS = 'EPSG:32635';
var GRID = [30, 0, 690150, 0, -30, 4539510];
var RGB_GRID = [10, 0, 690150, 0, -10, 4539510];
var REGION = ee.Geometry.Rectangle([690150, 4519290, 706890, 4539510], CRS, false);
var SEARCH = REGION.buffer(1000);
var START = '2026-09-18';
var END = '2026-12-18';
var RGB_START = '2026-11-01';

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(SEARCH).filterDate(START, END)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80));

function clear(img) {
  var scl = img.select('SCL');
  var mask = scl.eq(4).or(scl.eq(5)).or(scl.eq(6));
  return img.select(['B2','B3','B4','B8','B11']).updateMask(mask)
    .multiply(0.0001).copyProperties(img, ['system:time_start']);
}
function meanAround(img, metres, scale) {
  return img.reproject({crs: CRS, scale: scale}).reduceNeighborhood({
    reducer: ee.Reducer.mean(), kernel: ee.Kernel.circle(metres, 'meters'),
    skipMasked: false
  });
}
function save(img, name, transform, nodata) {
  if (!EXPORT) return;
  Export.image.toDrive({
    image: img.unmask(nodata, false), description: name,
    folder: FOLDER, fileNamePrefix: name, region: REGION,
    crs: CRS, crsTransform: transform, maxPixels: 1e9,
    fileFormat: 'GeoTIFF', formatOptions: {noData: nodata}
  });
}
function saveFloat(img, name) {
  save(img.rename(name).toFloat(), name, GRID, -9999);
}

Map.centerObject(REGION, 12);
print('Sentinel-2 scenes for indices', s2.size());
var recent = s2.filterDate(RGB_START, END).map(function(img) {
  return img.set('day', img.date().format('YYYY-MM-dd'));
});
var days = ee.List(recent.aggregate_array('day')).distinct();
var scores = ee.FeatureCollection(days.map(function(day) {
  var group = recent.filter(ee.Filter.eq('day', day));
  var coverage = group.map(clear).select('B4').mosaic().mask()
    .unmask(0, false).reduceRegion({
      reducer: ee.Reducer.mean(), geometry: REGION, scale: 120,
      maxPixels: 1e7
    }).get('B4');
  return ee.Feature(null, {date: day, clear_fraction: coverage, scenes: group.size()});
})).sort('clear_fraction', false);
print('Recent RGB dates (best clear coverage first)', scores.limit(10));
var best = ee.Feature(scores.first());
var day = ee.String(best.get('date'));
print('Selected RGB date', day);
print('RGB clear fraction', best.get('clear_fraction'));
var rgb = recent.filter(ee.Filter.eq('day', day)).map(clear).mosaic()
  .visualize({bands:['B4','B3','B2'],min:0,max:0.3,gamma:1.2});
Map.addLayer(rgb.clip(REGION), {}, 'Sentinel-2 RGB: date in Console');
Map.addLayer(ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(REGION)]), 1, 2), {palette:['FFFF00']}, 'Export extent', false);
save(rgb.toUint8(), 'sentinel2_rgb_raw', RGB_GRID, 0);

var comp = s2.map(clear).median().setDefaultProjection(CRS, null, 20);
var ndvi = meanAround(comp.normalizedDifference(['B8','B4']), 100, 20);
var ndbi = meanAround(comp.normalizedDifference(['B11','B8']), 100, 20);
var mndwi = meanAround(comp.normalizedDifference(['B3','B11']), 100, 20);
saveFloat(ndvi,'ndvi_100m');
saveFloat(ndbi,'ndbi_100m');
saveFloat(mndwi,'mndwi_100m');
Map.addLayer(ndvi.clip(REGION), {min:-0.3,max:0.8,palette:['a6611a','f5f5f5','018571']}, 'NDVI 100 m', false);

var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2014-01-01', END);
var last = ee.Date(viirs.aggregate_max('system:time_start'));
var viirsStart = last.advance(-11,'month');
var recentLights = viirs.filterDate(viirsStart,last.advance(1,'month'));
var light = recentLights.map(function(img) {
  return img.select('avg_rad').updateMask(img.select('cf_cvg').gt(0));
}).median().setDefaultProjection(CRS, null, 463.83);
saveFloat(meanAround(light,500,463.83),'night_light_500m');
print('VIIRS first/last month and count', viirsStart.format('YYYY-MM'),last.format('YYYY-MM'),recentLights.size());

var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
var slope = ee.Terrain.slope(dem);
saveFloat(meanAround(dem,100,30),'elevation_m');
saveFloat(meanAround(slope,100,30),'slope_deg');

var built = ee.ImageCollection('JRC/GHSL/P2023A/GHS_BUILT_S');
function builtShare(year) {
  var img = ee.Image(built.filter(ee.Filter.calendarRange(year,year,'year')).first());
  return meanAround(img.select('built_surface').divide(10000),500,100);
}
var share2020 = builtShare(2020);
var share2015 = builtShare(2015);
saveFloat(share2020,'builtup_share_500m');
saveFloat(share2020.subtract(share2015),'builtup_change_500m');
print('GHSL epochs available', built.aggregate_array('system:index'));

var wc = ee.Image(ee.ImageCollection('ESA/WorldCover/v200').first()).select('Map');
var mode = wc.reproject({crs:CRS,scale:10}).reduceNeighborhood({
  reducer:ee.Reducer.mode(),kernel:ee.Kernel.circle(100,'meters'),skipMasked:false
}).rename('land_cover').toUint8();
save(mode,'land_cover',GRID,0);

var meta = ee.Feature(null,{
  rgb_day:day, rgb_clear_fraction:best.get('clear_fraction'), rgb_scenes:best.get('scenes'),
  s2_start:START,s2_end_exclusive:END,s2_scene_count:s2.size(),
  s2_mask:'SCL 4/5/6',s2_analysis_scale_m:20,spectral_buffer_m:100,
  viirs_first_month:viirsStart.format('YYYY-MM'),viirs_last_month:last.format('YYYY-MM'),
  viirs_month_count:recentLights.size(),viirs_native_scale_m:463.83,viirs_buffer_m:500,
  elevation_source:'SRTM 2000',elevation_slope_buffer_m:100,
  ghsl_start:2015,ghsl_end:2020,ghsl_native_scale_m:100,ghsl_buffer_m:500,
  ghsl_units:'fraction 0-1; change=end minus start',
  land_cover_source:'ESA WorldCover 2021 v200',land_cover_native_scale_m:10,
  land_cover_mode_buffer_m:100,crs:CRS,pixel_m:30,cols:558,rows:674,
  xmin:690150,ymax:4539510,nodata_float:-9999,nodata_class:0
});
print('Export metadata', meta);
if (EXPORT) Export.table.toDrive({
  collection:ee.FeatureCollection([meta]),description:'gee_metadata',folder:FOLDER,
  fileNamePrefix:'gee_metadata',fileFormat:'CSV'
});
print('Export tasks enabled', EXPORT);
