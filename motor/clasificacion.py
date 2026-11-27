"""Módulo 4 · Descripción y clasificación de la demanda (pasos 19–26 del proceso de referencia).

clasificar(matriz, catalogo, opciones) -> Resultado
    matriz    meses (Period M) × producto, unidades netas ≥ 0 (salida del módulo 3)
    catalogo  producto, descripcion?, familia?, costo_unitario?
    opciones  {'base_abc': 'auto'|'valor'|'unidades', 'corte_a': 0.80, 'corte_b': 0.95,
               'corte_x': 0.5, 'corte_y': 1.0, 'adi': 1.32, 'cv2': 0.49}

Clasificaciones:
  ABC   participación acumulada en el valor (o en las unidades si no hay costo): A ≤ 80 %, B ≤ 95 %, C resto.
  XYZ   coeficiente de variación mensual: X ≤ 0,5, Y ≤ 1, Z > 1.
  SBC   Syntetos-Boylan-Croston: ADI (meses entre ventas) y CV² de las ventas no nulas.
        Suave (ADI < 1,32 y CV² ≤ 0,49), Errática (ADI < 1,32 y CV² > 0,49),
        Intermitente (ADI ≥ 1,32 y CV² ≤ 0,49), Irregular (ADI ≥ 1,32 y CV² > 0,49).
Además: Pareto (participación del 20 % de productos), tendencia (Kendall), estacionalidad (Kruskal-Wallis, ≥ 24 meses).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

OPCIONES = {'base_abc': 'auto', 'corte_a': 0.80, 'corte_b': 0.95, 'corte_x': 0.5, 'corte_y': 1.0, 'adi': 1.32, 'cv2': 0.49}
PATRONES = ['Suave', 'Errática', 'Intermitente', 'Irregular']


@dataclass
class Resultado:
    tabla: pd.DataFrame                    # una fila por producto con todas las clasificaciones
    resumen: dict = field(default_factory=dict)
    bitacora: list = field(default_factory=list)
    hallazgos: list = field(default_factory=list)
    pareto: pd.DataFrame | None = None     # curva: % productos vs % acumulado
    familias: pd.DataFrame | None = None


def _paso(bit, n, regla, encontrado, afectados, decision):
    bit.append({'paso': n, 'regla': regla, 'encontrado': encontrado, 'afectados': int(afectados), 'decision': decision})


def _pct(x, d=1):
    return f'{x:.{d}f}'.replace('.', ',') + ' %'


def _miles(x):
    return f'{x:,.0f}'.replace(',', '.')


def clasificar(matriz: pd.DataFrame, catalogo: pd.DataFrame, opciones: dict | None = None) -> Resultado:
    op = {**OPCIONES, **(opciones or {})}
    bit, hall = [], []
    Y = matriz.values.astype(float)
    T, N = Y.shape
    cat = catalogo.set_index('producto').reindex(matriz.columns)
    tiene_costo = 'costo_unitario' in cat and cat['costo_unitario'].notna().any()
    base = op['base_abc'] if op['base_abc'] != 'auto' else ('valor' if tiene_costo else 'unidades')
    if base == 'valor' and not tiene_costo:
        base = 'unidades'
    costo = cat['costo_unitario'].fillna(cat['costo_unitario'].median()).values if tiene_costo else np.ones(N)
    del_base = 'del valor' if base == 'valor' else 'de las unidades'

    # 19. totales
    und = Y.sum(0)
    val = und * costo
    tot_mes = Y.sum(1)
    _paso(bit, 19, 'Totales', f'{_miles(und.sum())} unidades' + (f' y COP {_miles(val.sum() / 1e6)} millones a costo' if tiene_costo else ''),
          N, f'{T} meses y {_miles(N)} productos.')

    # 20. tendencia
    tau = stats.kendalltau(np.arange(T), tot_mes)
    k = 12 if T >= 24 else max(1, T // 2)
    cambio = (tot_mes[-k:].sum() - tot_mes[:k].sum()) / max(tot_mes[:k].sum(), 1e-9) * 100
    if tau.pvalue < 0.05:
        txt_t = 'creciente' if tau.statistic > 0 else 'decreciente'
    else:
        txt_t = 'estable'
    _paso(bit, 20, 'Tendencia (Kendall)', f'τ = {tau.statistic:.2f}; p = {tau.pvalue:.3f}'.replace('.', ','), 0,
          f'Tendencia {txt_t}: los últimos {k} meses frente a los primeros {k} cambian {_pct(cambio)}.')

    # estacionalidad (solo con 24 meses o más): desviaciones respecto de la tendencia lineal por mes del año
    est_p = None
    if T >= 24:
        t_ = np.arange(T)
        sl, ic = np.polyfit(t_, tot_mes, 1)
        dev = tot_mes - (ic + sl * t_)
        meses = np.array([p.month for p in matriz.index])
        grupos = [dev[meses == m] for m in range(1, 13) if (meses == m).sum() >= 2]
        if len(grupos) >= 6:
            est_p = float(stats.kruskal(*grupos).pvalue)

    # 21. ABC
    orden = np.argsort(-(val if base == 'valor' else und))
    peso = (val if base == 'valor' else und)
    acum = np.cumsum(peso[orden]) / max(peso.sum(), 1e-9)
    abc = np.empty(N, dtype=object)
    abc[orden] = np.where(acum <= op['corte_a'], 'A', np.where(acum <= op['corte_b'], 'B', 'C'))
    part = {c: float(peso[abc == c].sum() / max(peso.sum(), 1e-9) * 100) for c in 'ABC'}
    cnt = {c: int((abc == c).sum()) for c in 'ABC'}
    _paso(bit, 21, f'ABC por {base}', f'A: {cnt["A"]} ({_pct(part["A"])}) · B: {cnt["B"]} ({_pct(part["B"])}) · C: {cnt["C"]} ({_pct(part["C"])})',
          cnt['A'], f'Cortes en {op["corte_a"]:.0%} y {op["corte_b"]:.0%} {del_base} acumulado.')

    # 22. Pareto
    n20 = max(1, int(round(0.2 * N)))
    p20 = float(np.sort(peso)[::-1][:n20].sum() / max(peso.sum(), 1e-9) * 100)
    n80 = int(np.searchsorted(acum, 0.8) + 1)
    p80 = n80 / N * 100
    hay = p20 >= 70
    _paso(bit, 22, 'Pareto 80/20', f'El 20 % de los productos aporta el {_pct(p20)} {del_base}', n20,
          f'{"Sí" if hay else "No"} se cumple: el 80 % lo hace el {_pct(p80)} de los productos.')
    curva = pd.DataFrame({'pct_productos': np.arange(1, N + 1) / N * 100, 'pct_acumulado': acum * 100})
    if len(curva) > 400:
        curva = curva.iloc[np.unique(np.linspace(0, len(curva) - 1, 400).astype(int))]

    # 23. XYZ
    mu = Y.mean(0)
    cv = Y.std(0, ddof=1) / np.where(mu > 0, mu, np.nan) if T > 1 else np.full(N, np.nan)
    xyz = np.where(cv <= op['corte_x'], 'X', np.where(cv <= op['corte_y'], 'Y', 'Z'))
    cx = {c: int((xyz == c).sum()) for c in 'XYZ'}
    _paso(bit, 23, 'XYZ (variabilidad)', f'X: {cx["X"]} · Y: {cx["Y"]} · Z: {cx["Z"]}', cx['Z'],
          f'Coeficiente de variación: X ≤ {op["corte_x"]}, Y ≤ {op["corte_y"]}, Z mayor.'.replace('.', ','))

    # 24. patrón de demanda SBC
    nz = (Y > 0).sum(0)
    adi = T / np.maximum(nz, 1)
    cv2 = np.zeros(N)
    for j in range(N):
        v = Y[Y[:, j] > 0, j]
        if len(v) > 1 and v.mean() > 0:
            cv2[j] = (v.std() / v.mean()) ** 2
    sbc = np.where(adi < op['adi'], np.where(cv2 <= op['cv2'], 'Suave', 'Errática'),
                   np.where(cv2 <= op['cv2'], 'Intermitente', 'Irregular'))
    cs = {p: int((sbc == p).sum()) for p in PATRONES}
    dificil = (cs['Intermitente'] + cs['Irregular'] + cs['Errática']) / N * 100
    _paso(bit, 24, 'Patrón de demanda (ADI–CV²)', ' · '.join(f'{p}: {cs[p]}' for p in PATRONES), N - cs['Suave'],
          f'Cortes ADI {op["adi"]} y CV² {op["cv2"]}. El {_pct(dificil)} no es suave.'.replace('.', ',', 2))

    # 25. ceros
    ceros = float((Y == 0).mean() * 100)
    _paso(bit, 25, 'Meses sin venta', f'{_pct(ceros)} de los registros producto-mes son cero', int((Y == 0).sum()),
          'Alta intermitencia: se compararán métodos específicos (Croston, SBA, TSB).' if ceros > 30 else 'Intermitencia moderada.')

    # tabla por producto
    tabla = pd.DataFrame({'producto': matriz.columns, 'unidades': und.round(2), 'valor_costo': val.round(0) if tiene_costo else np.nan,
                          'clase_abc': abc, 'clase_xyz': xyz, 'patron': sbc, 'adi': adi.round(2), 'cv2': cv2.round(3), 'cv': np.round(cv, 3),
                          'meses_con_venta': nz, 'media_mensual': mu.round(2)})
    for c in ('descripcion', 'familia'):
        if c in cat:
            tabla.insert(1, c, cat[c].values)
    tabla = tabla.sort_values('valor_costo' if base == 'valor' else 'unidades', ascending=False).reset_index(drop=True)
    tabla.insert(len(tabla.columns), 'pct_acumulado', np.round(np.cumsum(tabla['valor_costo' if base == 'valor' else 'unidades'])
                                                               / max(peso.sum(), 1e-9) * 100, 2))

    # 26. familias y cruces
    fam = None
    if 'familia' in tabla:
        fam = tabla.groupby('familia').agg(productos=('producto', 'size'), unidades=('unidades', 'sum'),
                                           valor=('valor_costo', 'sum'), clase_a=('clase_abc', lambda s: int((s == 'A').sum())))
        campo = 'valor' if base == 'valor' else 'unidades'
        fam['participacion_pct'] = (fam[campo] / fam[campo].sum() * 100).round(1)
        fam = fam.sort_values(campo, ascending=False).reset_index()
    abc_sbc = pd.crosstab(tabla['clase_abc'], tabla['patron']).reindex(index=list('ABC'), columns=PATRONES, fill_value=0)
    abc_xyz = pd.crosstab(tabla['clase_abc'], tabla['clase_xyz']).reindex(index=list('ABC'), columns=list('XYZ'), fill_value=0)
    a_suave = abc_sbc.loc['A', 'Suave'] / max(cnt['A'], 1) * 100
    _paso(bit, 26, 'Cruces y familias', f'{len(fam) if fam is not None else 0} familias; clase A suave: {_pct(a_suave)}',
          len(fam) if fam is not None else 0, 'Matrices ABC × patrón y ABC × XYZ para priorizar.')

    # hallazgos en lenguaje del comprador
    hall.append(f'{"Hay" if hay else "No hay"} concentración tipo Pareto: el 20 % de los productos genera el {_pct(p20)} {del_base}.')
    hall.append(f'{cnt["A"]} productos de clase A concentran el {_pct(part["A"])} {del_base}: son los que no pueden faltar.')
    hall.append(f'El {_pct(dificil)} de los productos tiene demanda difícil de pronosticar (intermitente, irregular o errática).')
    if cnt['A']:
        hall.append(f'Dentro de la clase A, el {_pct(a_suave)} tiene venta regular (suave): '
                    + ('los más valiosos son también los más predecibles.' if a_suave >= 50 else 'aun los más valiosos son difíciles de pronosticar.'))
    tau_txt = f'{tau.statistic:.2f}'.replace('.', ',')
    hall.append(f'La tendencia de las ventas totales es {txt_t} (τ = {tau_txt}): cambio de {_pct(cambio)} entre los primeros y los últimos {k} meses.')
    if est_p is not None:
        hall.append(f'{"Hay" if est_p < 0.05 else "No hay"} estacionalidad significativa (Kruskal-Wallis, p = ' + f'{est_p:.3f}'.replace('.', ',') + ').')
    else:
        hall.append(f'No se evalúa la estacionalidad: hay {T} meses y se necesitan 24.')

    resumen = {'base_abc': base, 'productos': N, 'meses': T, 'unidades': float(und.sum()), 'valor': float(val.sum()) if tiene_costo else None,
               'abc': cnt, 'abc_part': part, 'xyz': cx, 'sbc': cs, 'pareto_20': p20, 'productos_80_pct': p80, 'hay_pareto': hay,
               'ceros_pct': ceros, 'tau': float(tau.statistic), 'tau_p': float(tau.pvalue), 'cambio_pct': float(cambio), 'tendencia': txt_t,
               'estacionalidad_p': est_p, 'abc_sbc': abc_sbc.to_dict(), 'abc_xyz': abc_xyz.to_dict(), 'dificil_pct': dificil}
    return Resultado(tabla=tabla, resumen=resumen, bitacora=bit, hallazgos=hall, pareto=curva, familias=fam)
