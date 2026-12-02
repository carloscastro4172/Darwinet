// Exportación de datos para el estudio few-shot
// (NSGA-II-HDBSCAN + MLP compacto frente a XGBoost, U-Net y Prithvi).
//
// SIN PROBAR EN GEE: se escribió sin acceso a Earth Engine. Revisar antes de correr.
//
// Exporta a Google Drive, por isla, dos GeoTIFF int16 en la misma rejilla UTM:
//   <isla>_landsat30.tif  Landsat 8/9 C2 L2, 30 m
//   <isla>_s2_10.tif      Sentinel-2 L2A ajustado a OLI con coeficientes HLS, 10 m
// Las dos rejillas comparten origen: cada píxel de 30 m contiene exactamente 3x3 píxeles de 10 m.
//
// Bandas (en este orden):
//   blue, green, red, nir, swir1, swir2  reflectancia x 10000 (-32768 = sin dato)
//   n_obs                                observaciones válidas en la mediana
//   land                                 1 = tierra (SRTM > 0), 0 = mar
//   f_soil, f_veg, f_water               fracción x 100 de cada macro-clase según ESA WorldCover v200
//
// WorldCover se usa SOLO como referencia independiente (mapeo de clusters y evaluación),
// nunca como entrada de los modelos.

var START = '2021-01-01', END = '2022-01-01';  // mismo año que ESA WorldCover v200
var FOLDER = 'galapagos_fewshot';

// Rectángulos aproximados (lon/lat). Verificar con el área impresa al final.
// Isabela y Fernandina se solapan en un rectángulo: necesitan polígono propio (pendiente).
var ISLANDS = {
  san_cristobal: {rect: [-89.68, -0.96, -89.20, -0.66], crs: 'EPSG:32716', area_km2: 558},
  floreana:      {rect: [-90.56, -1.38, -90.34, -1.19], crs: 'EPSG:32715', area_km2: 173}
};

var NAMES = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];

// ---------- Landsat 8/9 ----------
var L_BANDS = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];
function prepLandsat(img) {
  // QA_PIXEL bits 0-4: fill, dilated cloud, cirrus, cloud, cloud shadow -> 1+2+4+8+16 = 31
  var clear = img.select('QA_PIXEL').bitwiseAnd(31).eq(0);
  var unsat = img.select('QA_RADSAT').eq(0);
  var sr = img.select(L_BANDS).multiply(0.0000275).add(-0.2).rename(NAMES);
  return sr.updateMask(clear).updateMask(unsat);
}

// ---------- Sentinel-2 ajustado a OLI (HLS) ----------
// Coeficientes MSI -> OLI de https://hls.gsfc.nasa.gov/bandpass-adjustment/ (consultado 2026-12-01).
// Se aplican como OLI = pendiente * MSI + offset, con reflectancia en 0-1.
// NIR usa la banda 8A (20 m), no la 8: es la equivalente de OLI B5 en HLS.
// Diferencia con HLS: aquí no se aplica la normalización BRDF (NBAR).
var S2_BANDS = ['B2', 'B3', 'B4', 'B8A', 'B11', 'B12'];
var HLS = ee.Dictionary({
  'Sentinel-2A': {slope: [0.9778, 1.0053, 0.9765, 0.9983, 0.9987, 1.003],
                  offset: [-0.004, -0.0009, 0.0009, -0.0001, -0.0011, -0.0012]},
  'Sentinel-2B': {slope: [0.9778, 1.0075, 0.9761, 0.9966, 1.000, 0.9867],
                  offset: [-0.004, -0.0008, 0.001, 0.000, -0.0003, 0.0004]}
});
var CS_THRESHOLD = 0.60;  // Cloud Score+ (banda cs): valores bajos = nube o sombra

function prepS2(img) {
  var coef = ee.Dictionary(HLS.get(img.get('SPACECRAFT_NAME')));
  var slope = ee.Image.constant(ee.List(coef.get('slope')));
  var offset = ee.Image.constant(ee.List(coef.get('offset')));
  var msi = img.select(S2_BANDS).divide(10000);
  var oli = msi.multiply(slope).add(offset).rename(NAMES);
  return oli.updateMask(img.select('cs').gte(CS_THRESHOLD));
}

// ---------- Referencia: ESA WorldCover v200 -> 3 macro-clases ----------
// 0 suelo/roca: 50 construido, 60 desnudo/vegetación escasa
// 1 vegetación: 10 árboles, 20 arbustos, 30 pastizal, 40 cultivo, 90 humedal, 95 manglar, 100 musgo
// 2 agua: 80 agua permanente, y mar no cartografiado fuera de la máscara SRTM
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').unmask(0);
var srtmLand = ee.Image('USGS/SRTMGL1_003').select('elevation').unmask(0).gt(0);
var soil10 = wc.eq(50).or(wc.eq(60));
var veg10 = wc.eq(10).or(wc.eq(20)).or(wc.eq(30)).or(wc.eq(40))
  .or(wc.eq(90)).or(wc.eq(95)).or(wc.eq(100));
var water10 = wc.eq(80).or(wc.eq(0).and(srtmLand.not()));

// Píxeles sin dato (nube en todo el año) se escriben como -32768.
function int16(img) { return img.round().unmask(-32768).toInt16(); }

function exportIsland(name) {
  var cfg = ISLANDS[name];
  var geom = ee.Geometry.Rectangle(cfg.rect);
  var crs = cfg.crs;

  // Origen común, múltiplo de 30 m, para alinear las rejillas de 30 m y 10 m.
  var b = ee.List(geom.transform(crs, 1).bounds(1, crs).coordinates().get(0));
  var xs = b.map(function (p) { return ee.List(p).get(0); });
  var ys = b.map(function (p) { return ee.List(p).get(1); });
  var x0 = Math.floor(ee.Number(xs.reduce(ee.Reducer.min())).getInfo() / 30) * 30;
  var y0 = Math.ceil(ee.Number(ys.reduce(ee.Reducer.max())).getInfo() / 30) * 30;
  var t30 = [30, 0, x0, 0, -30, y0];
  var t10 = [10, 0, x0, 0, -10, y0];

  // Landsat
  var lc = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterBounds(geom).filterDate(START, END).map(prepLandsat);
  var lMed = lc.median();
  var lN = lc.select('red').count().rename('n_obs');

  // Sentinel-2
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(geom).filterDate(START, END)
    .filter(ee.Filter.inList('SPACECRAFT_NAME', ['Sentinel-2A', 'Sentinel-2B']))
    .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs'])
    .map(prepS2);
  var sMed = s2.median();
  var sN = s2.select('red').count().rename('n_obs');

  // Fracciones de referencia a 30 m (media de los píxeles de 10 m dentro de cada píxel de 30 m)
  var frac30 = ee.Image.cat([soil10, veg10, water10]).rename(['f_soil', 'f_veg', 'f_water'])
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject({crs: crs, crsTransform: t30});
  var frac10 = ee.Image.cat([soil10, veg10, water10]).rename(['f_soil', 'f_veg', 'f_water']);

  var l30 = ee.Image.cat([
    int16(lMed.multiply(10000)), lN.unmask(0).toInt16(), srtmLand.rename('land').toInt16(),
    int16(frac30.multiply(100))
  ]);
  var s10 = ee.Image.cat([
    int16(sMed.multiply(10000)), sN.unmask(0).toInt16(), srtmLand.rename('land').toInt16(),
    int16(frac10.multiply(100))
  ]);

  Export.image.toDrive({image: l30, description: name + '_landsat30', folder: FOLDER,
    region: geom, crs: crs, crsTransform: t30, maxPixels: 1e10, fileFormat: 'GeoTIFF'});
  Export.image.toDrive({image: s10, description: name + '_s2_10', folder: FOLDER,
    region: geom, crs: crs, crsTransform: t10, maxPixels: 1e10, fileFormat: 'GeoTIFF'});

  // Chequeos antes de exportar
  var landKm2 = ee.Image.pixelArea().divide(1e6).updateMask(srtmLand).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: geom, scale: 30, maxPixels: 1e10
  }).get('area');
  print(name + ': tierra SRTM en el rectángulo (km²); referencia aprox. ' + cfg.area_km2, landKm2);
  print(name + ': escenas Landsat / Sentinel-2', lc.size(), s2.size());
  print(name + ': mediana de n_obs Landsat en tierra', lN.updateMask(srtmLand).reduceRegion({
    reducer: ee.Reducer.median(), geometry: geom, scale: 30, maxPixels: 1e10}));
}

exportIsland('san_cristobal');
exportIsland('floreana');
