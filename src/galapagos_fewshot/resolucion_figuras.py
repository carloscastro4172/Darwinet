from pathlib import Path
import matplotlib.pyplot as plt
from .ieee_plots import usar_estilo_ieee

def _records(resultados, tipo):
    for isla, years in resultados.items():
        for year, tipos in years.items():
            for idx, rec in tipos.get(tipo, {}).items():
                yield isla, int(year), int(idx), rec

def figura_cobertura_mensual(resultados, umbral=1):
    usar_estilo_ieee()
    islas = sorted(resultados)
    anios = sorted({int(y) for datos in resultados.values() for y in datos})
    fig, ejes = plt.subplots(len(islas), 1, squeeze=False, figsize=(7.16, 2.1 * len(islas) + 0.4), sharex=True)
    for eje, isla in zip(ejes[:, 0], islas):
        filas = [
            [resultados[isla].get(str(y), {}).get('mes', {}).get(str(m), {}).get(f'frac_ge{umbral}') for m in range(1, 13)]
            for y in anios
        ]
        matriz = [[float('nan') if x is None else x for x in fila] for fila in filas]
        imagen = eje.imshow(matriz, vmin=0, vmax=1, aspect='auto')
        eje.set_yticks(range(len(anios)), anios)
        eje.set_xticks(range(12), range(1, 13))
        eje.set_title(isla)
    ejes[-1, 0].set_xlabel('Month')
    fig.tight_layout()
    fig.colorbar(imagen, ax=ejes[:, 0].tolist(), label=f'Land fraction with >={umbral} valid observation', shrink=0.8)
    return fig

def figura_meses_por_umbral(resultados):
    usar_estilo_ieee()
    islas = sorted(resultados)
    fig, ejes = plt.subplots(1, len(islas), figsize=(7.16, 2.6), sharey=True, squeeze=False)
    ejes = ejes[0]
    for eje, isla in zip(ejes, islas):
        anios = sorted(int(y) for y in resultados[isla])
        for umbral in (1, 3):
            meses = [
                sum(1 for r in resultados[isla][str(y)].get('mes', {}).values()
                    if r.get(f'frac_ge{umbral}') is not None and r[f'frac_ge{umbral}'] >= 0.5)
                for y in anios
            ]
            eje.plot(anios, meses, marker='o', label=f'>= {umbral} obs.')
        eje.set_title(isla)
        eje.set_xlabel('Year')
    ejes[0].set_ylabel('Months with >=50% of land covered')
    ejes[0].legend()
    fig.tight_layout()
    return fig

def figura_trimestral_y_movil(resultados):
    usar_estilo_ieee(); fig,axes=plt.subplots(2,1,figsize=(7.16,5))
    for ax,tipo in zip(axes,('trimestre','movil12')):
        for isla,years in resultados.items():
            pts=[(int(y),int(idx),r.get('frac_ge1')) for y,ts in years.items() for idx,r in ts.get(tipo,{}).items() if r.get('frac_ge1') is not None]
            divisor = 4 if tipo == 'trimestre' else 12
            ax.plot([y+(m-1)/divisor for y,m,v in pts],[v for y,m,v in pts],'.-',label=isla)
        ax.set_title(tipo); ax.set_ylabel('Land fraction with >=1 observation'); ax.legend()
    fig.tight_layout(); return fig

def guardar(fig,nombre):
    out=Path(__file__).resolve().parents[2]/'results/figures'; out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'): fig.savefig(out/f'{nombre}.{ext}',dpi=300,bbox_inches='tight')
