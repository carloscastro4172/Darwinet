import pytest
from shapely.geometry import Polygon, mapping
from darwinet.aoi import guardar_aoi, leer_aoi, validar_aoi


def test_guardar_y_leer(tmp_path):
    geom = mapping(Polygon([(-91.5, -0.5), (-91.4, -0.5), (-91.4, -0.4), (-91.5, -0.5)]))
    path = tmp_path / 'aoi.geojson'
    guardar_aoi(geom, path)
    assert leer_aoi(path).is_valid
    with pytest.raises(FileExistsError):
        guardar_aoi(geom, path)


@pytest.mark.parametrize('geom', [
    Polygon([(-91.5, -0.5), (-91.4, -0.4), (-91.5, -0.4), (-91.4, -0.5), (-91.5, -0.5)]),
    Polygon([(-100, 0), (-99, 0), (-99, 1), (-100, 0)]),
    Polygon(),
])
def test_rechaza_poligonos_invalidos(geom):
    with pytest.raises(ValueError):
        validar_aoi(geom)


def test_poligono_dem_selecciona_isla_conserva_hueco_y_simplifica(tmp_path, monkeypatch):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds, transform
    from shapely.geometry import Point
    from darwinet.aoi import poligono_desde_dem
    from darwinet import referencias

    datos = np.zeros((30, 30), dtype='float32')
    datos[3:23, 3:20] = 10
    datos[8:12, 8:12] = 0
    datos[4:7, 20:22] = 10
    datos[24:28, 24:28] = 10
    affine = from_origin(650000, 9900000, 30, 30)
    archivo = tmp_path / 'dem.tif'
    with rasterio.open(archivo, 'w', driver='GTiff', height=30, width=30, count=1,
                       dtype='float32', crs='EPSG:32715', transform=affine) as dst:
        dst.write(datos, 1)
    monkeypatch.setattr(referencias, '_teselas', lambda config, bbox, nombres=None: [[str(archivo)]])
    bbox = transform_bounds('EPSG:32715', 'EPSG:4326', 650000, 9899100, 650900, 9900000)
    def punto(col, fila):
        x, y = affine * (col + .5, fila + .5)
        lon, lat = transform('EPSG:32715', 'EPSG:4326', [x], [y])
        return (lon[0], lat[0])
    config = {'resolucion_m': 10, 'factor_remuestreo': 3, 'bbox_archipielago': bbox, 'dem': {'elevacion_mar_m': 0},
              'islas': {'isabela': {'semilla': punto(4, 4)}}, 'tolerancia_simplificacion_m': 0}
    crudo = poligono_desde_dem('isabela', config)
    config['tolerancia_simplificacion_m'] = 35
    simplificado = poligono_desde_dem('isabela', config)
    assert validar_aoi(simplificado).covers(Point(*punto(4, 4)))
    assert not simplificado.covers(Point(*punto(25, 25)))
    assert not simplificado.covers(Point(*punto(10, 10)))
    assert not simplificado.covers(Point(*punto(1, 1)))
    assert len(simplificado.exterior.coords) < len(crudo.exterior.coords)
    config['islas']['isabela']['semilla'] = punto(1, 1)
    with pytest.raises(ValueError, match='semilla.*mar'):
        poligono_desde_dem('isabela', config)


def test_selector_confirma_propuesta_y_requiere_boton(tmp_path, monkeypatch):
    import IPython.display
    from darwinet.aoi import mostrar_selector

    elementos = []
    monkeypatch.setattr(IPython.display, 'display', lambda *args: elementos.extend(args))
    ruta = tmp_path / 'aoi.geojson'
    propuesta = Polygon([(-91.5, -0.5), (-91.4, -0.5), (-91.4, -0.4), (-91.5, -0.5)])
    mostrar_selector(ruta, propuesta)
    assert not ruta.exists()
    assert any(getattr(capa, 'name', None) == 'Propuesta DEM' for capa in elementos[0].layers)
    elementos[1].click()
    assert leer_aoi(ruta).equals(propuesta)
