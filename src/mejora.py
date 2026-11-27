"""Mejora del desempeño predictivo sin fuga de información.

Dos estrategias:
  A) Agregación temporal: de meses a trimestres (17 trimestres, ene-1998 a mar-2002).
  B) Ajuste de hiperparámetros de Random Forest y LightGBM con validación temporal interna.

Regla: los hiperparámetros se eligen SOLO con datos de entrenamiento (validación interna sobre los
4 trimestres / 4 meses previos al periodo de prueba). El periodo de prueba (abr-2001 a mar-2002) no se
usa para ninguna decisión y es el mismo que en el análisis mensual original.
"""
import json, os, time, warnings, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from modelos import ses_opt, tsb, croston_sba
warnings.filterwarnings('ignore')
B = os.path.dirname(__file__); D = os.path.join(B, '..', 'datos'); S = os.path.join(B, '..', 'salidas')
SEED = 42
w = pd.read_csv(os.path.join(D, 'ventas_completas.csv'), index_col=0)
Ym = w.values.astype(float)                        # 51 x N mensual
T, N = Ym.shape
Yq = Ym.reshape(17, 3, N).sum(axis=1)              # 17 x N trimestral (51 meses = 17 trimestres exactos)
cat = pd.read_csv(os.path.join(S, 'catalogo_clasificado.csv')); sbc = cat.sbc.values

# ------------------------------------------------------------------ atributos para modelos globales
def feats_q(t):
    """Atributos para pronosticar el trimestre t de todas las series con información hasta t-1."""
    lag = [Yq[t - k] if t - k >= 0 else np.zeros(N) for k in range(1, 5)]
    mlast = [Ym[3 * t - k] for k in range(1, 7)]                   # últimos 6 meses individuales
    hist = Yq[:t]
    return np.column_stack(lag + mlast + [hist[-2:].mean(0), hist[-4:].mean(0), hist.mean(0), (Ym[:3 * t] > 0).mean(0),
                                          hist.std(0), np.full(N, (t % 4) + 1.0), np.full(N, float(t))])
def feats_m(t):
    lag = [Ym[t - k] for k in range(1, 13)]
    return np.column_stack(lag + [Ym[max(0, t - 3):t].mean(0), Ym[max(0, t - 6):t].mean(0), Ym[max(0, t - 12):t].mean(0),
                                  Ym[:t].mean(0), (Ym[:t] > 0).mean(0), Ym[max(0, t - 12):t].std(0),
                                  np.full(N, (t % 12) + 1.0), np.full(N, float(t))])
def train_set(feats, Y, t0, t1):
    X = np.vstack([feats(t) for t in range(t0, t1)]); y = np.concatenate([Y[t] for t in range(t0, t1)]); return X, y

def fit_predict(kind, params, feats, Y, tmin, origin):
    Xtr, ytr = train_set(feats, Y, tmin, origin); Xte = feats(origin)
    if kind == 'rf':
        m = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=SEED, **params).fit(Xtr, ytr)
    else:
        m = lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=2, **params).fit(Xtr, ytr)
    return np.maximum(m.predict(Xte), 0)

def rmse_series(f, o): return np.sqrt(((f - o) ** 2).mean(axis=0))

def tune(kind, grid, feats, Y, tmin, val_origins):
    res = []
    for params in grid:
        f = np.array([fit_predict(kind, params, feats, Y, tmin, o) for o in val_origins]); o = Y[val_origins]
        res.append((rmse_series(f, o).mean(), params))
    res.sort(key=lambda x: x[0]); return res

RF_GRID = [dict(min_samples_leaf=l, max_features=f, max_depth=d) for l in (1, 5, 20) for f in (0.3, 0.6) for d in (None, 10)]
LGB_GRID = [dict(num_leaves=nl, learning_rate=lr, n_estimators=ne, min_child_samples=mc, objective=ob, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
            for nl in (7, 15) for lr in (0.03, 0.1) for ne in (150, 400) for mc in (20, 100) for ob in ('tweedie', 'regression')]

out = {'regla': 'hiperparámetros elegidos solo con validación interna previa al periodo de prueba'}
t0 = time.time()
# ================================================================== A) TRIMESTRAL
TEST_Q = [13, 14, 15, 16]          # abr-2001 a mar-2002 (mismos 12 meses que la prueba mensual)
VAL_Q = [9, 10, 11, 12]            # abr-2000 a mar-2001 (solo para elegir hiperparámetros)
TMIN_Q = 4
rf_q = tune('rf', RF_GRID, feats_q, Yq, TMIN_Q, VAL_Q); lgb_q = tune('lgb', LGB_GRID, feats_q, Yq, TMIN_Q, VAL_Q)
out['trimestral_mejor_rf'] = {'rmse_val': rf_q[0][0], 'params': rf_q[0][1]}; out['trimestral_mejor_lgb'] = {'rmse_val': lgb_q[0][0], 'params': lgb_q[0][1]}
print('tuning trimestral', round(time.time() - t0), 's', rf_q[0], lgb_q[0], flush=True)

MODELS = ['Ingenuo', 'Media histórica', 'Media móvil (4 trim.)', 'SES', 'Croston', 'SBA', 'TSB', 'Random Forest ajustado', 'LightGBM ajustado']
def stat_forecasts(Y, origins, ma):
    fc = {m: np.zeros((len(origins), N)) for m in MODELS[:7]}
    for r, o in enumerate(origins):
        for j in range(N):
            y = Y[:o, j]
            fc['Ingenuo'][r, j] = y[-1]; fc['Media histórica'][r, j] = y.mean(); fc[MODELS[2]][r, j] = y[-ma:].mean()
            fc['SES'][r, j] = ses_opt(y); c, s = croston_sba(y); fc['Croston'][r, j] = c; fc['SBA'][r, j] = s; fc['TSB'][r, j] = tsb(y)
    return fc
fcq = stat_forecasts(Yq, TEST_Q, 4)
fcq['Random Forest ajustado'] = np.array([fit_predict('rf', rf_q[0][1], feats_q, Yq, TMIN_Q, o) for o in TEST_Q])
fcq['LightGBM ajustado'] = np.array([fit_predict('lgb', lgb_q[0][1], feats_q, Yq, TMIN_Q, o) for o in TEST_Q])
obsq = Yq[TEST_Q]
np.save(os.path.join(S, 'q_obs.npy'), obsq)
for m in MODELS: np.save(os.path.join(S, 'q_fc_' + m.split()[0] + ('_' + m.split()[1] if len(m.split()) > 1 else '') + '.npy'), fcq[m])

def metricas(fc, obs, Ytrain_scale, models):
    scale = np.array([np.mean(np.abs(np.diff(Ytrain_scale[:, j]))) for j in range(N)]); scale[scale == 0] = np.nan
    rows, per = [], {}
    nv = rmse_series(fc['Ingenuo'], obs)
    for m in models:
        e = fc[m] - obs; rm = np.sqrt((e ** 2).mean(0)); mae = np.abs(e).mean(0)
        per[m] = rm
        rows.append({'modelo': m, 'RMSE': rm.mean(), 'MAE': mae.mean(), 'MASE': np.nanmean(mae / scale),
                     'WAPE_%': np.abs(e).sum() / obs.sum() * 100, 'RMSE_rel_ingenuo': rm.mean() / nv.mean(),
                     'error_total_%': (fc[m].sum() - obs.sum()) / obs.sum() * 100})
    return pd.DataFrame(rows).sort_values('RMSE'), per
mq, perq = metricas(fcq, obsq, Yq[:TEST_Q[0]], MODELS)
mq.to_csv(os.path.join(S, 'metricas_trimestrales.csv'), index=False); print(mq.round(3).to_string(), flush=True)
best_q = mq.iloc[0].modelo; pv = []
for m in MODELS:
    if m == best_q: continue
    try: p = stats.wilcoxon(perq[m] - perq[best_q]).pvalue
    except Exception: p = 1.0
    pv.append([m, float((perq[m] - perq[best_q]).mean()), float(p)])
pv.sort(key=lambda x: x[2]); prev = 0
for i, r in enumerate(pv): r.append(min(1.0, max(prev, r[2] * (len(pv) - i)))); prev = r[3]
pd.DataFrame(pv, columns=['modelo', 'dif_rmse_vs_mejor', 'p', 'p_holm']).to_csv(os.path.join(S, 'pares_trimestrales.csv'), index=False)
fr = stats.friedmanchisquare(*[perq[m] for m in MODELS]); out['friedman_trimestral'] = {'chi2': float(fr.statistic), 'p': float(fr.pvalue)}
rows = []
for k in ['Intermitente', 'Irregular (lumpy)']:
    idx = sbc == k
    for m in MODELS: rows.append({'sbc': k, 'modelo': m, 'RMSE': perq[m][idx].mean()})
pd.DataFrame(rows).to_csv(os.path.join(S, 'metricas_trimestrales_sbc.csv'), index=False)
zq = (Yq == 0).mean() * 100; out['ceros_trimestral_pct'] = float(zq)
adi_q = 17 / np.maximum((Yq > 0).sum(0), 1); out['adi_trimestral_mediana'] = float(np.median(adi_q))

# ================================================================== B) MENSUAL con ajuste
TEST_M = list(range(39, 51)); VAL_M = [35, 36, 37, 38]; TMIN_M = 12
rf_m = tune('rf', RF_GRID[:6], feats_m, Ym, TMIN_M, VAL_M); lgb_m = tune('lgb', [g for g in LGB_GRID if g['num_leaves'] == 15], feats_m, Ym, TMIN_M, VAL_M)
out['mensual_mejor_rf'] = {'rmse_val': rf_m[0][0], 'params': rf_m[0][1]}; out['mensual_mejor_lgb'] = {'rmse_val': lgb_m[0][0], 'params': lgb_m[0][1]}
print('tuning mensual', round(time.time() - t0), 's', flush=True)
obsm = np.load(os.path.join(S, 'obs.npy'))
fcm = {m: np.load(os.path.join(S, f'fc_{m}.npy')) for m in ['Ingenuo', 'SES', 'TSB', 'Random_Forest']}
fcm = {'Ingenuo': fcm['Ingenuo'], 'SES': fcm['SES'], 'TSB': fcm['TSB'], 'Random Forest (original)': fcm['Random_Forest']}
fcm['Random Forest ajustado'] = np.array([fit_predict('rf', rf_m[0][1], feats_m, Ym, TMIN_M, o) for o in TEST_M])
fcm['LightGBM ajustado'] = np.array([fit_predict('lgb', lgb_m[0][1], feats_m, Ym, TMIN_M, o) for o in TEST_M])
mm, perm = metricas(fcm, obsm, Ym[:TEST_M[0]], list(fcm))
mm.to_csv(os.path.join(S, 'metricas_mensuales_ajustadas.csv'), index=False); print(mm.round(3).to_string())
for m in ['Random Forest ajustado', 'LightGBM ajustado']:
    out[f'mensual_{m}_vs_SES_p'] = float(stats.wilcoxon(perm[m] - perm['SES']).pvalue)
out['segundos'] = round(time.time() - t0)
json.dump(out, open(os.path.join(S, 'mejora.json'), 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))

# ================================================================== C) precisión agregada (decisión de compra total)
def prec_total(fc, obs):
    err = np.abs(fc.sum(1) - obs.sum(1)) / obs.sum(1) * 100
    return float(100 - err.mean()), [float(x) for x in err]
agg = {}
for m in ['SES', 'Random Forest ajustado', 'LightGBM ajustado']:
    agg['trimestral_' + m] = prec_total(fcq[m], obsq)
for m in ['SES', 'Random Forest ajustado', 'LightGBM ajustado']:
    agg['mensual_' + m] = prec_total(fcm[m], obsm)
for m in ['Random Forest ajustado', 'LightGBM ajustado']:
    d_ = perm[m] - perm['SES']; agg[f'mensual_{m}_mediana_dif_vs_SES'] = float(np.median(d_)); agg[f'mensual_{m}_media_dif_vs_SES'] = float(d_.mean())
cat_abc = cat.abc.values
for k in 'ABC':
    i = cat_abc == k
    agg[f'trimestral_LightGBM_WAPE_clase_{k}'] = float(np.abs(fcq['LightGBM ajustado'][:, i] - obsq[:, i]).sum() / obsq[:, i].sum() * 100)
json.dump(agg, open(os.path.join(S, 'precision_agregada.json'), 'w'), indent=1); print(json.dumps(agg, indent=1))
