"""Descriptivo, clasificación ABC-XYZ-SBC y comparación de pronósticos con origen móvil."""
import json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings('ignore')
B = os.path.dirname(__file__); D = os.path.join(B, '..', 'datos'); S = os.path.join(B, '..', 'salidas')
SEED = 42
w = pd.read_csv(os.path.join(D, 'ventas_completas.csv'), index_col=0); Y = w.values.astype(float)   # 51 x N
T, N = Y.shape; out = {}

# ---------------- descriptivo
tot = Y.sum(axis=1); anio = np.array([int(m[:4]) for m in w.index])
out['total_unidades'] = float(Y.sum()); out['media_mensual_total'] = float(tot.mean())
out['ventas_por_anio'] = {int(a): float(tot[anio == a].sum()) for a in np.unique(anio)}
out['meses_por_anio'] = {int(a): int((anio == a).sum()) for a in np.unique(anio)}
out['prom_mensual_por_anio'] = {int(a): float(tot[anio == a].mean()) for a in np.unique(anio)}
t = np.arange(T); sl, ic, r, p, se = stats.linregress(t, tot)
out['tendencia'] = {'pendiente_unid_mes': float(sl), 'p': float(p), 'r2': float(r ** 2), 'primer_12': float(tot[:12].mean()), 'ultimo_12': float(tot[-12:].mean())}
out['tendencia']['variacion_pct'] = float((tot[-12:].mean() / tot[:12].mean() - 1) * 100)
mk = stats.kendalltau(t, tot); out['tendencia']['tau'] = float(mk.statistic); out['tendencia']['p_tau'] = float(mk.pvalue)
# estacionalidad mensual (índice), prueba de Kruskal-Wallis sobre el total desagregado en tendencia
det = tot - (ic + sl * t); mon = np.array([int(m[5:]) for m in w.index])
kw = stats.kruskal(*[det[mon == k] for k in range(1, 13)]); out['estacionalidad_kw_p'] = float(kw.pvalue)
acf1 = float(np.corrcoef(det[:-1], det[1:])[0, 1]); out['acf1_total_detrend'] = acf1
tabm = pd.DataFrame({'mes': w.index, 'unidades': tot}); tabm.to_csv(os.path.join(S, 'total_mensual.csv'), index=False)

# ---------------- ABC (por volumen), XYZ (CV mensual), SBC (ADI / CV2)
v = Y.sum(axis=0); order = np.argsort(-v); cum = np.cumsum(v[order]) / v.sum()
abc = np.empty(N, dtype='<U1'); abc[order] = np.where(cum <= 0.80, 'A', np.where(cum <= 0.95, 'B', 'C'))
# el producto que cruza el umbral se asigna a la clase siguiente (convención de acumulado <= corte)
mu = Y.mean(axis=0); sd = Y.std(axis=0, ddof=1); cv = sd / mu
xyz = np.where(cv <= 0.5, 'X', np.where(cv <= 1.0, 'Y', 'Z'))
nz = (Y > 0).sum(axis=0); adi = T / nz
cv2 = np.array([(np.std(Y[Y[:, j] > 0, j], ddof=0) / Y[Y[:, j] > 0, j].mean()) ** 2 for j in range(N)])
sbc = np.where(adi < 1.32, np.where(cv2 <= 0.49, 'Suave', 'Errática'), np.where(cv2 <= 0.49, 'Intermitente', 'Irregular (lumpy)'))
cat = pd.DataFrame({'codigo': w.columns, 'unidades': v, 'media_mensual': mu, 'cv': cv, 'adi': adi, 'cv2': cv2, 'abc': abc, 'xyz': xyz, 'sbc': sbc,
                    'meses_con_venta': nz, 'participacion': v / v.sum()})
cat.to_csv(os.path.join(S, 'catalogo_clasificado.csv'), index=False)
out['abc'] = {k: int((abc == k).sum()) for k in 'ABC'}
out['abc_unid_pct'] = {k: float(v[abc == k].sum() / v.sum() * 100) for k in 'ABC'}
out['pareto_20pct_productos_unid_pct'] = float(v[order][:int(round(0.2 * N))].sum() / v.sum() * 100)
out['productos_para_50pct'] = int((cum <= 0.5).sum() + 1)
out['xyz'] = {k: int((xyz == k).sum()) for k in 'XYZ'}
out['sbc'] = {k: int((sbc == k).sum()) for k in ['Suave', 'Errática', 'Intermitente', 'Irregular (lumpy)']}
out['adi_mediana'] = float(np.median(adi)); out['cv2_mediana'] = float(np.median(cv2))
out['ceros_pct'] = float((Y == 0).mean() * 100)
out['cv_mediana'] = float(np.median(cv))
mat = pd.crosstab(cat.abc, cat.sbc); mat.to_csv(os.path.join(S, 'matriz_abc_sbc.csv')); print(mat)
mat2 = pd.crosstab(cat.abc, cat.xyz); mat2.to_csv(os.path.join(S, 'matriz_abc_xyz.csv')); print(mat2)
# asociación ABC vs SBC
chi = stats.chi2_contingency(mat.values); out['chi2_abc_sbc'] = {'chi2': float(chi.statistic), 'p': float(chi.pvalue), 'gl': int(chi.dof)}
kwv = stats.kruskal(*[cat.loc[cat.sbc == k, 'unidades'] for k in cat.sbc.unique()]); out['kw_unidades_por_sbc_p'] = float(kwv.pvalue)

# ---------------- pronósticos con origen móvil, horizonte 1, últimos 12 meses de prueba
ORIG = list(range(T - 12, T))   # origen = primer mes a pronosticar (índice)
from modelos import ses_opt, tsb
def feats(Ymat, t0, t1):
    """Matriz de atributos para pronosticar los meses t0..t1-1 de todas las series (lags 1-12, medias móviles, mes)."""
    X, ys = [], []
    for t in range(t0, t1):
        lag = [Ymat[t - k] for k in range(1, 13)]
        f = np.column_stack(lag + [Ymat[max(0, t - 3):t].mean(axis=0), Ymat[max(0, t - 12):t].mean(axis=0), (Ymat[:t] > 0).mean(axis=0),
                                   np.full(N, (t % 12) + 1.0), np.full(N, float(t))])
        X.append(f); ys.append(Ymat[t])
    return np.vstack(X), np.concatenate(ys)
MODELS = ['Cero', 'Ingenuo', 'Media histórica', 'Media móvil (3)', 'SES', 'Croston', 'SBA', 'TSB', 'Random Forest']
fc = {m: np.zeros((len(ORIG), N)) for m in MODELS}; obs = np.zeros((len(ORIG), N))
for r, o in enumerate(ORIG):
    obs[r] = Y[o]
    for j in range(N):
        y = Y[:o, j]
        fc['Cero'][r, j] = 0.
        fc['Ingenuo'][r, j] = y[-1]
        fc['Media histórica'][r, j] = y.mean()
        fc['Media móvil (3)'][r, j] = y[-3:].mean()
        fc['SES'][r, j] = ses_opt(y)
        nzi = np.flatnonzero(y > 0)
        if len(nzi) == 0: fc['Croston'][r, j] = fc['SBA'][r, j] = fc['TSB'][r, j] = 0.
        else:
            a = 0.1; z = y[nzi[0]]; p = nzi[0] + 1.
            for k in range(1, len(nzi)):
                z = a * y[nzi[k]] + (1 - a) * z; p = a * (nzi[k] - nzi[k - 1]) + (1 - a) * p
            fc['Croston'][r, j] = z / p; fc['SBA'][r, j] = z / p * (1 - a / 2); fc['TSB'][r, j] = tsb(y)
    Xtr, ytr = feats(Y, 12, o); Xte, _ = feats(Y, o, o + 1)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    fc['Random Forest'][r] = np.maximum(rf.predict(Xte), 0)
    print('origen', o, 'ok', flush=True)
np.save(os.path.join(S, 'obs.npy'), obs)
for m in MODELS: np.save(os.path.join(S, 'fc_' + m.replace(' ', '_').replace('(', '').replace(')', '') + '.npy'), fc[m])
# métricas por serie
scale = np.array([np.mean(np.abs(np.diff(Y[:ORIG[0], j]))) for j in range(N)]); scale[scale == 0] = np.nan
rows = []; per = {}
for m in MODELS:
    e = fc[m] - obs
    mae = np.abs(e).mean(axis=0); rmse = np.sqrt((e ** 2).mean(axis=0)); mase = mae / scale
    per[m] = {'mae': mae, 'rmse': rmse, 'mase': mase, 'bias': e.mean(axis=0)}
    rows.append({'modelo': m, 'MAE': mae.mean(), 'RMSE': rmse.mean(), 'MASE': np.nanmean(mase), 'sesgo': e.mean(), 'RMSE_global': np.sqrt((e ** 2).mean())})
res = pd.DataFrame(rows).sort_values('RMSE'); res.to_csv(os.path.join(S, 'metricas_modelos.csv'), index=False); print(res.round(4))
pd.DataFrame({m: per[m]['mae'] for m in MODELS}).assign(codigo=w.columns, sbc=sbc).to_csv(os.path.join(S, 'mae_por_serie.csv'), index=False)
pd.DataFrame({m: per[m]['rmse'] for m in MODELS}).assign(codigo=w.columns, sbc=sbc).to_csv(os.path.join(S, 'rmse_por_serie.csv'), index=False)
# por clase SBC
rr = []
for k in ['Suave', 'Errática', 'Intermitente', 'Irregular (lumpy)']:
    idx = sbc == k
    if idx.sum() == 0: continue
    for m in MODELS: rr.append({'sbc': k, 'n': int(idx.sum()), 'modelo': m, 'RMSE': per[m]['rmse'][idx].mean(), 'MAE': per[m]['mae'][idx].mean()})
pd.DataFrame(rr).to_csv(os.path.join(S, 'metricas_por_sbc.csv'), index=False)
# pruebas pareadas sobre RMSE por serie: mejor modelo vs referencias
best = res.iloc[0]['modelo']; out['mejor_modelo_rmse'] = best
pv = []
for m in MODELS:
    if m == best: continue
    d = per[m]['rmse'] - per[best]['rmse']
    try: p = stats.wilcoxon(d).pvalue
    except Exception: p = 1.0
    pv.append((m, float(d.mean()), float(p)))
pv.sort(key=lambda x: x[2]); k = len(pv)
holm = []; prev_p = 0
for i, (m, dm, p) in enumerate(pv):
    adj = min(1.0, max(prev_p, p * (k - i))); prev_p = adj; holm.append({'modelo': m, 'dif_rmse_media_vs_mejor': dm, 'p': p, 'p_holm': adj})
pd.DataFrame(holm).to_csv(os.path.join(S, 'pruebas_pareadas.csv'), index=False)
# Friedman sobre RMSE por serie, todos los modelos
fr = stats.friedmanchisquare(*[per[m]['rmse'] for m in MODELS]); out['friedman'] = {'chi2': float(fr.statistic), 'p': float(fr.pvalue)}
out['n_series'] = N; out['n_pronosticos_por_modelo'] = int(len(ORIG) * N); out['escala_mase_series_validas'] = int(np.isfinite(scale).sum())
json.dump(out, open(os.path.join(S, 'resultados.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
