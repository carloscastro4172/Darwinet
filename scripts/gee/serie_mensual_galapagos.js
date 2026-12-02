// Serie mensual Landsat 1985-2025, San Cristóbal (Galápagos).
// PROPUESTA SIN PROBAR. Revisar antes de correr.
// Clases: 0 = suelo/roca, 1 = vegetación, 2 = agua (fuera del polígono de la isla).
// Pendientes:
//   1) Subir el polígono exacto de la isla como asset y reemplazar el TODO.
//   2) Confirmar que ee.Classifier.smileKNN existe en tu versión de la API.
//   3) El KNN no escala las features; comparar con y sin escalado.

var START = 1985, END = 2025;
var MIN_SCENES = 2;   // meses con menos escenas se marcan en el análisis

var aoi = ee.Geometry.Rectangle([-89.75, -0.98, -89.35, -0.75]);
var island = ee.FeatureCollection('users/TU_USUARIO/san_cristobal'); // TODO: asset de la isla
var landMask = ee.Image(0).paint(island, 1).eq(1);

// Sensor -> [colección GEE, esquema de bandas]
var SENSORS = {
  LT04: ['LANDSAT/LT04/C02/T1_L2', 'tm'],
  LT05: ['LANDSAT/LT05/C02/T1_L2', 'tm'],
  LE07: ['LANDSAT/LE07/C02/T1_L2', 'tm'],
  LC08: ['LANDSAT/LC08/C02/T1_L2', 'oli'],
  LC09: ['LANDSAT/LC09/C02/T1_L2', 'oli']
};
var COMMON = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
var BANDS = {
  tm:  ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'],
  oli: ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
};
var FEAT = COMMON.concat(['ndvi', 'bsi']);

function scale(img) {
  return img.addBands(img.select('SR_B.*').multiply(0.0000275).add(-0.2), null, true);
}

// QA_PIXEL bits 1-4 (dilated cloud, cirrus, cloud, shadow) = 2+4+8+16 = 30
function maskQA(img) {
  return img.updateMask(img.select('QA_PIXEL').bitwiseAnd(30).eq(0));
}

function load(key) {
  var s = SENSORS[key];
  return ee.ImageCollection(s[0]).filterBounds(aoi)
    .map(scale).map(maskQA)
    .map(function (img) { return img.select(BANDS[s[1]], COMMON); });
}

var all = load('LT04').merge(load('LT05')).merge(load('LE07'))
  .merge(load('LC08')).merge(load('LC09'));

function addIdx(img) {
  var ndvi = img.normalizedDifference(['nir', 'red']).rename('ndvi');
  var bsi = img.expression('((s1 + r) - (n + b)) / ((s1 + r) + (n + b))', {
    s1: img.select('swir1'), r: img.select('red'),
    n: img.select('nir'), b: img.select('blue')
  }).rename('bsi');
  return img.addBands([ndvi, bsi]);
}

// Entrenamiento único con 2000 (como en el paper): etiquetas débiles + oeste.
var ref = addIdx(all.filterDate('2000-01-01', '2001-01-01').median());
var weak = ee.Image(-1)
  .where(ref.select('ndvi').gt(0.4), 1)
  .where(ref.select('ndvi').lt(0.2).and(ref.select('bsi').gt(0.1)), 0)
  .where(landMask.not(), 2);
var weakM = weak.updateMask(weak.neq(-1)).rename('class');
var west = ee.Geometry.Rectangle([-89.75, -0.98, -89.55, -0.75]);
var train = ref.select(FEAT).addBands(weakM).clip(west)
  .stratifiedSample({numPoints: 1000, classBand: 'class', region: west,
                     scale: 30, seed: 1, geometries: false});
var clf = ee.Classifier.smileKNN({k: 5})
  .train({features: train, classProperty: 'class', inputProperties: FEAT});

// Una fila por mes: escenas, cobertura válida y área de suelo y vegetación en la isla.
function stats(n) {
  n = ee.Number(n);
  var y = n.divide(12).floor().add(START);
  var m = n.mod(12).add(1);
  var start = ee.Date.fromYMD(y, m, 1);
  var col = all.filterDate(start, start.advance(1, 'month'));
  var cls = addIdx(col.median()).select(FEAT).classify(clf).updateMask(landMask);
  var pa = ee.Image.pixelArea().divide(1e6);
  var areaOf = function (c) {
    var d = pa.updateMask(cls.eq(c)).unmask(0).reduceRegion({
      reducer: ee.Reducer.sum(), geometry: island.geometry(), scale: 30, maxPixels: 1e10
    });
    return ee.Number(d.values().get(0));
  };
  var cover = ee.Number(cls.mask().reduceRegion({
    reducer: ee.Reducer.mean(), geometry: island.geometry(), scale: 30, maxPixels: 1e10
  }).values().get(0));
  return ee.Feature(null, {
    year: y, month: m, n_scenes: col.size(), cobertura: cover,
    soil_km2: areaOf(0), veg_km2: areaOf(1)
  });
}

// Exporta en bloques de 5 años para no pasar límites de GEE.
function exportBlock(y0, y1) {
  var idx = ee.List.sequence((y0 - START) * 12, (y1 - START + 1) * 12 - 1);
  Export.table.toDrive({
    collection: ee.FeatureCollection(idx.map(stats)),
    description: 'mensual_' + y0 + '_' + y1,
    fileFormat: 'CSV'
  });
}
for (var y0 = START; y0 <= END; y0 += 5) {
  exportBlock(y0, Math.min(y0 + 4, END));
}

// Chequeos rápidos antes de exportar.
print('Área de la isla (km², debería ser cercana a 558 si el polígono es bueno):',
      island.geometry().area().divide(1e6));
print('Chequeo ene-2000:', stats((2000 - START) * 12));
