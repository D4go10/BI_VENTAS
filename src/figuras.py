"""Figuras del documento (matplotlib). Ejecutar después de analisis.py."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = os.path.dirname(__file__); S = os.path.join(B, '..', 'salidas'); F = os.path.join(B, '..', 'figuras')
BLUE, LBLUE, ORANGE, GRAY = '#2a78d6', '#9ec5f4', '#eb6834', '#898781'; INK, INK2, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.family': 'Liberation Serif', 'font.size': 10,
  'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': AXIS, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
def num(x, d=0): return f'{x:,.{d}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
tm = pd.read_csv(os.path.join(S, 'total_mensual.csv')); cat = pd.read_csv(os.path.join(S, 'catalogo_clasificado.csv')); m = pd.read_csv(os.path.join(S, 'metricas_modelos.csv'))
# 1 serie total
fig, ax = plt.subplots(figsize=(7.2, 3.0)); x = np.arange(len(tm)); ax.plot(x, tm.unidades, color=BLUE, lw=1.8, marker='o', ms=3)
sl, ic = np.polyfit(x, tm.unidades, 1); ax.plot(x, ic + sl * x, color=ORANGE, lw=1.5, ls='--')
ax.set_xticks(x[::6]); ax.set_xticklabels(tm.mes[::6], rotation=0, fontsize=8); ax.set_ylabel('Unidades vendidas por mes'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.text(len(tm) - 1, ic + sl * (len(tm) - 1) + 90, f'tendencia: {num(sl, 1)} unidades por mes', color=ORANGE, ha='right', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig1_serie_total.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
# 2 Pareto
v = np.sort(cat.unidades.values)[::-1]; cum = np.cumsum(v) / v.sum() * 100; px = np.arange(1, len(v) + 1) / len(v) * 100
fig, ax = plt.subplots(figsize=(6.4, 3.4)); ax.plot(px, cum, color=BLUE, lw=2); ax.plot([0, 100], [0, 100], color=GRAY, lw=1, ls=':')
for yv, lab in ((80, 'A: 80 % de las unidades'), (95, 'B: 95 %')):
    ax.axhline(yv, color=ORANGE, lw=0.9, ls='--'); xv = px[np.searchsorted(cum, yv)]; ax.plot([xv], [yv], 'o', color=ORANGE, ms=5)
    ax.text(xv - 2, yv - 6.5, f'{lab}: {num(xv, 1)} % de productos', ha='right', fontsize=8.5, color=INK2)
ax.set_xlabel('Porcentaje acumulado de productos (ordenados por unidades)'); ax.set_ylabel('Porcentaje acumulado de unidades'); ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(os.path.join(F, 'fig2_pareto.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
# 3 ADI-CV2
fig, ax = plt.subplots(figsize=(6.4, 3.8)); col = {'Intermitente': BLUE, 'Irregular (lumpy)': ORANGE, 'Suave': GRAY, 'Errática': GRAY}
for k, g in cat.groupby('sbc'): ax.scatter(g.adi, g.cv2, s=7, alpha=0.45, color=col[k], label=f'{k} ({num(len(g))})', edgecolors='none')
ax.axvline(1.32, color=INK2, lw=1, ls='--'); ax.axhline(0.49, color=INK2, lw=1, ls='--'); ax.set_xscale('log'); ax.set_xlabel('ADI (intervalo medio entre demandas, meses, escala log)'); ax.set_ylabel('CV² de los tamaños de demanda')
ax.text(1.36, ax.get_ylim()[1] * 0.93, 'ADI = 1,32', fontsize=8.5, color=INK2); ax.text(ax.get_xlim()[1] * 0.95, 0.52, 'CV² = 0,49', fontsize=8.5, color=INK2, ha='right')
ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0.12, 0.95), labelcolor=INK2); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig3_adi_cv2.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
# 4 modelos: RMSE y MAE
mm = m.sort_values('RMSE', ascending=False); fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
for ax, c, t in ((axs[0], 'RMSE', 'RMSE medio por serie'), (axs[1], 'MAE', 'MAE medio por serie')):
    cols = [ORANGE if r == 'Cero' else (BLUE if r == m.sort_values('RMSE').modelo.iloc[0] else LBLUE) for r in mm.modelo]
    ax.barh(mm.modelo, mm[c], color=cols, height=0.62)
    for yy, vv in enumerate(mm[c]): ax.text(vv + 0.008, yy, num(vv, 3), va='center', fontsize=8.5, color=INK2)
    ax.set_title(t, fontsize=10, color=INK2); ax.set_xlim(0, mm[c].max() * 1.18); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig4_modelos.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
# 5 verificación
fig, ax = plt.subplots(figsize=(7.2, 2.6)); import json
vj = json.load(open(os.path.join(S, 'verificacion.json'))) if os.path.exists(os.path.join(S, 'verificacion.json')) else None
if vj:
    rows = [('Funcionales', [('Cumple', vj['rf_cumple'], BLUE), ('Parcial', vj['rf_parcial'], LBLUE)]), ('No funcionales', [('Cumple', vj['rnf_cumple'], BLUE), ('Parcial', vj['rnf_parcial'], ORANGE), ('No evaluado', vj['rnf_no'], GRAY)])]
    for y, (name, parts) in enumerate(rows[::-1]):
        left = 0
        for lab, vv, cc in parts:
            if vv: ax.barh(y, vv, left=left, color=cc, height=0.5, edgecolor=SURF, linewidth=2); ax.text(left + vv / 2, y, str(vv), ha='center', va='center', color='#fff' if cc != LBLUE else INK, fontsize=11, fontweight='bold')
            left += vv
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.set_xlabel('Número de requerimientos'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label='Cumple'), Patch(color=LBLUE, label='Parcial (funcional)'), Patch(color=ORANGE, label='Parcial'), Patch(color=GRAY, label='No evaluado')], ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'fig5_verificacion.png'), dpi=200, bbox_inches='tight')
plt.close(fig); print('figuras ok')
