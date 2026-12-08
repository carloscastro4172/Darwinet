import numpy as np
from darwinet.aoi import ROOT, leer_aoi
from darwinet.exportar_gee import BANDAS, crs_aoi, mascara_qa


def test_bandas_y_crs():
    assert BANDAS == ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land', 'f_soil', 'f_veg', 'f_water')
    assert crs_aoi(leer_aoi(ROOT / 'data/reference/aoi_san_cristobal.geojson')) == 'EPSG:32716'
    assert crs_aoi(leer_aoi(ROOT / 'data/reference/aoi_isabela.geojson')) == 'EPSG:32715'


def test_qa():
    np.testing.assert_array_equal(mascara_qa(np.array([0, 1, 8, 16, 32, 64, 0]), np.array([0, 0, 0, 0, 0, 0, 1])), [True, False, False, False, True, True, False])


def test_qa_confianza_nubes_sombras_y_saturacion():
    from darwinet.exportar_gee import mascara_qa_confianza
    qa = np.array([0, 1 << 8, 2 << 8, 3 << 8, 1 << 10, 2 << 10, 3 << 10, 8, 0])
    np.testing.assert_array_equal(mascara_qa_confianza(qa, np.array([0] * 8 + [1])),
                                  [True, True, False, False, True, False, False, False, False])


def test_qa_confianza_imagen_simulada():
    from darwinet.exportar_gee import mascara_qa_confianza

    class Imagen:
        def __init__(self, valores):
            self.valores = np.asarray(valores)
        def bitwiseAnd(self, valor):
            return Imagen(self.valores & valor)
        def eq(self, valor):
            return Imagen(self.valores == valor)
        def lt(self, valor):
            return Imagen(self.valores < valor)
        def And(self, otra):
            return Imagen(self.valores & otra.valores)

    qa = np.array([0, 256, 512, 1024, 2048, 4096, 8])
    radsat = np.array([0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(mascara_qa_confianza(Imagen(qa), Imagen(radsat)).valores,
                                  mascara_qa_confianza(qa, radsat))


def test_compuerta_b2_por_escena_antes_de_mediana():
    from darwinet.exportar_gee import compuerta_b2

    class Imagen:
        def __init__(self, valores):
            self.valores = np.asarray(valores, dtype=float)
        def select(self, banda):
            assert banda == 'SR_B2'
            return self
        def lte(self, limite):
            return self.valores <= limite
        def updateMask(self, mascara):
            return Imagen(np.where(mascara, self.valores, np.nan))

    escenas = [Imagen([0.25, 0.25, 0.2]), Imagen([0.15, 0.3, 0.2])]
    filtradas = [compuerta_b2(escena).valores for escena in escenas]
    np.testing.assert_allclose(filtradas, [[np.nan, np.nan, 0.2], [0.15, np.nan, 0.2]], equal_nan=True)
    from galapagos_fewshot.extraer_entrenamiento import mezclar_bandas
    np.testing.assert_allclose(mezclar_bandas(filtradas), [0.15, np.nan, 0.2], equal_nan=True)
