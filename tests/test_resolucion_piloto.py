import numpy as np
import pytest
import rasterio

from galapagos_fewshot import resolucion_piloto as rp
from galapagos_fewshot.resolucion_disponibilidad import ventanas_del_anio


def ventana(anio, tipo, indice):
    return next(v for v in ventanas_del_anio(anio) if v.tipo == tipo and v.indice == indice)


def test_ventanas_de_configuracion():
    assert len(rp.ventanas_de_configuracion('mensual8', 2019)) == 12
    assert len(rp.ventanas_de_configuracion('trimestral8', 2019)) == 4
    assert [v.fin for v in rp.ventanas_de_configuracion('movil12', 2018)] == [(2018, 12)]
    assert [v.fin for v in rp.ventanas_de_configuracion('movil12', 2022)] == [(2022, 12)]
    assert len(rp.ventanas_de_configuracion('movil12', 2023)) == 12
    assert [v.tipo for v in rp.ventanas_de_configuracion('anual14', 2020)] == ['anio']
    assert [v.tipo for v in rp.ventanas_de_configuracion('anual8', 2020)] == ['anio']


def test_las_moviles_de_entrenamiento_no_empiezan_en_2017_ni_2021():
    for anio in rp.ANIOS_ENTRENAMIENTO:
        for v in rp.ventanas_de_configuracion('movil12', anio):
            assert v.inicio[0] not in (2017, 2021)


def test_meses_de_la_ventana():
    assert rp.meses_de(ventana(2024, 'mes', 3)) == [(2024, 3)]
    assert rp.meses_de(ventana(2024, 'trimestre', 2)) == [(2024, 4), (2024, 5), (2024, 6)]
    cruzada = rp.meses_de(ventana(2023, 'movil12', 3))
    assert cruzada[0] == (2022, 4) and cruzada[-1] == (2023, 3) and len(cruzada) == 12


def votos_por_mes(anios, clase_por_mes):
    """Un píxel; el mes dado vota por la clase indicada de las 9 de Dynamic World."""
    votos = {(a, m): np.zeros((9, 1, 1), dtype=np.uint8) for a in anios for m in range(1, 13)}
    for (anio, mes), (clase, n) in clase_por_mes.items():
        votos[(anio, mes)][clase, 0, 0] = n
    return votos


def test_la_etiqueta_usa_solo_los_meses_de_la_ventana():
    votos = votos_por_mes([2024], {(2024, 3): (1, 5), (2024, 5): (0, 9)})
    etiqueta, con_voto = rp.etiqueta_de_ventana(votos, ventana(2024, 'mes', 3))
    assert etiqueta[0, 0] == 2 and con_voto[0, 0]
    trimestre, _ = rp.etiqueta_de_ventana(votos, ventana(2024, 'trimestre', 1))
    assert trimestre[0, 0] == 2


def test_la_etiqueta_de_una_movil_cruza_anios():
    votos = votos_por_mes([2022, 2023], {(2022, 5): (6, 4), (2023, 1): (0, 3), (2022, 2): (0, 99)})
    etiqueta, _ = rp.etiqueta_de_ventana(votos, ventana(2023, 'movil12', 3))
    assert etiqueta[0, 0] == 1  # gana la clase 6 (suelo) de mayo de 2022; febrero de 2022 queda fuera


def test_sin_votos_es_sin_dato_y_falta_un_mes_es_error():
    etiqueta, con_voto = rp.etiqueta_de_ventana(votos_por_mes([2024], {}), ventana(2024, 'mes', 3))
    assert etiqueta[0, 0] == 255 and not con_voto[0, 0]
    with pytest.raises(KeyError):
        rp.etiqueta_de_ventana({}, ventana(2024, 'mes', 3))


def test_cuotas_redistribuyen_y_reportan_deficit():
    ventanas = ventanas_del_anio(2018)[:3]
    asignadas, deficit = rp.cuotas_por_ventana(ventanas, [0, 30000, 30000])
    assert asignadas == [0, 15000, 15000] and deficit == 0
    pocas, faltante = rp.cuotas_por_ventana(ventanas, [100, 200, 300])
    assert sum(pocas) == 600 and faltante == 29400


def test_la_cuota_se_reparte_por_igual_cuando_alcanza():
    asignadas, deficit = rp.cuotas_por_ventana(ventanas_del_anio(2019)[:12], [10 ** 6] * 12)
    assert asignadas == [2500] * 12 and deficit == 0


def test_muestra_uniforme_sin_repetir_y_reproducible():
    partes = [{'x': np.arange(n)[:, None] + 100 * i, 'y': np.full(n, i + 1), 'bloque': np.full(n, i)} for i, n in enumerate((5, 3, 4))]
    totales = np.array([5, 3, 4])
    primera = rp.muestra_uniforme(partes, totales, 7, np.random.default_rng(1))
    segunda = rp.muestra_uniforme(partes, totales, 7, np.random.default_rng(1))
    assert len(primera['x']) == 7 and len(np.unique(primera['x'])) == 7
    assert np.array_equal(primera['x'], segunda['x'])
    assert len(rp.muestra_uniforme(partes, totales, 12, np.random.default_rng(0))['x']) == 12


def test_pixeles_comunes_es_la_interseccion():
    comunes = rp.pixeles_comunes([[True, True, False], [True, False, False], [True, True, True]])
    assert comunes.tolist() == [True, False, False]


def test_metricas_de_matriz_a_mano():
    metricas = rp.metricas_de_matriz([[8, 2, 0], [1, 9, 0], [0, 0, 10]])
    assert metricas['f1_macro'] == pytest.approx((16 / 19 + 18 / 21 + 1) / 3)
    assert metricas['exactitud_balanceada'] == pytest.approx((0.8 + 0.9 + 1) / 3)


def test_acumular_por_bloque():
    matrices = {}
    rp.acumular(matrices, np.array([7, 7, 9]), np.array([1, 2, 3]), np.array([1, 1, 3]))
    assert matrices[7].tolist() == [[1, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert matrices[9][2, 2] == 1


def test_los_votos_de_10m_caen_en_la_celda_de_30m_correcta(isla_sintetica, tmp_path):
    with rasterio.open(tmp_path / 'votos.tif', 'r+') as r:
        datos = np.zeros((108, 10, 16), dtype=np.uint8)
        datos[2 * 9 + 1, 3, 3] = 1  # píxel de 10 m (fila 3, columna 3): su celda de 30 m es (1, 1) con este desfase
        r.write(datos)
    agregado = rp.votos_de_meses('isabela', 2024, [3], 0, 4, 6)[3]
    assert agregado.shape == (9, 4, 6) and agregado.sum() == 1 and agregado[1, 1, 1] == 1


def test_votos_de_varios_meses_no_se_mezclan_entre_si(isla_sintetica, tmp_path):
    with rasterio.open(tmp_path / 'votos.tif', 'r+') as r:
        datos = np.zeros((108, 10, 16), dtype=np.uint8)
        datos[2 * 9 + 1, 3, 3] = 1  # marzo, clase 1
        datos[4 * 9, 3, 3] = 2  # mayo, clase 0
        r.write(datos)
    juntos = rp.votos_de_meses('isabela', 2024, [3, 5], 0, 4, 6)
    assert juntos[3][1, 1, 1] == 1 and juntos[3].sum() == 1 and juntos[5][0, 1, 1] == 2 and juntos[5].sum() == 2
    assert all(np.array_equal(juntos[m], rp.votos_de_meses('isabela', 2024, [m], 0, 4, 6)[m]) for m in (3, 5))


def test_franjas_excluyen_sin_observacion_sin_voto_y_agua_de_otro_mes(isla_sintetica):
    franja = next(rp.franjas_de_ventana('isabela', 2024, isla_sintetica, 'evaluacion'))
    assert len(franja['y']) == 24 - 3  # sin tierra (0,0), sin observación (1,1) y sin voto (2,2)
    assert set(franja['y']) == {2}  # solo marzo: vegetación, no el agua de mayo
    assert franja['n_sin_voto'] == 1 and franja['n_sin_entrada'] == 1
    assert np.allclose(franja['x'][0, :6], 0.1) and franja['x'][0, 6] == 100 and franja['x'][0, 7] == 5


def test_el_estandarizador_se_ajusta_solo_con_entrenamiento(monkeypatch):
    x_entrenamiento = np.column_stack([np.arange(10.0)] * 6 + [np.zeros(10), np.zeros(10)]).astype('float32')
    visto = {}
    original = rp.Standardizer.fit
    monkeypatch.setattr(rp.Standardizer, 'fit', classmethod(lambda cls, x: visto.setdefault('n', len(x)) and original(x)))
    monkeypatch.setattr(rp, 'datos_de_entrenamiento', lambda nombre, semilla: (x_entrenamiento, np.ones(10, dtype=int), {}))
    monkeypatch.setattr(rp, 'datos_de_validacion', lambda nombre: (x_entrenamiento[:3] + 1000, np.ones(3, dtype=int)))
    monkeypatch.setattr(rp, 'entrenar', lambda x, y, w, xv, yv, cfg, semilla, perdida: (None, {}))
    rp.entrenar_configuracion('mensual8', 0)
    assert visto['n'] == 10


def test_anual14_descarta_los_pixeles_sin_voto(monkeypatch):
    datos = {'x': np.arange(10.0).reshape(5, 2), 'cruda': np.array([1, 0, 3, 255, 2]), 'bloque': np.arange(5)}
    monkeypatch.setattr(rp, 'cargar_isla', lambda *args, **opciones: datos)
    limpio, descartados = rp.datos_anual14('san_cristobal', [2024], 'prueba')
    assert limpio['cruda'].tolist() == [1, 3, 2] and descartados == 2
    assert limpio['x'].shape == (3, 2) and limpio['bloque'].tolist() == [0, 2, 4]
