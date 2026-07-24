"""
============================================================
  MAXIMIZAÇÃO DE d — Otimização com Restrição
============================================================
  Objetivo:  Maximizar  d = Rr * (Rr + Hrchasis + 0.5) * β / Re
  Sujeito a: b * Mt * g / Re  <  (Ma + Mc) * g * α / β

  Constantes fixas:
    Hrchasis = 0.1   Ma = 0.5   α = 1   β = 1   g = 9.8
    Mt = Ma + Mc + 1.5   (o termo Vo² é ignorado)

  Variáveis livres:  Rr, Re, b, Mc
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PARÂMETROS FIXOS
# ─────────────────────────────────────────────
Ma        = 0.5     # massa do eixo (kg)
Hrchasis  = 0.1     # altura do chassis (m)
alpha     = 1.0     # α
beta      = 1.0     # β
g         = 9.8     # aceleração gravítica (m/s²)

# ─────────────────────────────────────────────
# FUNÇÕES DO PROBLEMA
# ─────────────────────────────────────────────
def Mt(Mc):
    return Ma + Mc + 1.5

def calcular_d(Rr, Re, Mc):
    """Função objectivo (sem o termo Vo²)."""
    return Rr * (Rr + Hrchasis + 0.5) * beta / Re

def restricao_valor(Rr, Re, b, Mc):
    """Retorna RHS − LHS; deve ser > 0 na zona viável."""
    lhs = b * Mt(Mc) * g / Re
    rhs = (Ma + Mc) * g * alpha / beta
    return rhs - lhs          # > 0  ⟺  viável

# ─────────────────────────────────────────────
# LIMITES FÍSICOS DAS VARIÁVEIS
# ─────────────────────────────────────────────
# [Rr (m), Re (m), b (m), Mc (kg)]
bounds = [
    (0.05, 0.19),    # Rr  — raio da roda
    (0.0025, 0.0100),    # Re  — raio efectivo
    (0.002, 0.002),    # b   — meia largura de via
    (0.100, 0.200),   # Mc  — massa do chassis
]

def objetivo_neg(x):
    Rr, Re, b, Mc = x
    return -calcular_d(Rr, Re, Mc)

# Para SLSQP
constraints_slsqp = [
    {'type': 'ineq',
     'fun': lambda x: restricao_valor(x[0], x[1], x[2], x[3])}
]

# Para differential_evolution
from scipy.optimize import NonlinearConstraint
nlc = NonlinearConstraint(
    lambda x: restricao_valor(x[0], x[1], x[2], x[3]),
    lb=1e-9, ub=np.inf
)

# ─────────────────────────────────────────────
# OTIMIZAÇÃO GLOBAL — Differential Evolution
# ─────────────────────────────────────────────
print("=" * 60)
print("  A executar otimização global (Differential Evolution)…")
print("=" * 60)

result_de = differential_evolution(
    objetivo_neg,
    bounds,
    constraints=nlc,
    seed=42,
    maxiter=5000,
    tol=1e-12,
    mutation=(0.4, 1.5),
    recombination=0.9,
    popsize=25,
    polish=True,
)

# Refinamento local a partir do melhor resultado global
best = result_de
for trial in range(800):
    x0 = [np.random.uniform(lo, hi) for (lo, hi) in bounds]
    res = minimize(
        objetivo_neg, x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints_slsqp,
        options={'ftol': 1e-14, 'maxiter': 2000}
    )
    if res.success and res.fun < best.fun:
        best = res

Rr_opt, Re_opt, b_opt, Mc_opt = best.x
Mt_opt   = Mt(Mc_opt)
d_opt    = -best.fun
lhs_opt  = b_opt * Mt_opt * g / Re_opt
rhs_opt  = (Ma + Mc_opt) * g * alpha / beta
margem   = rhs_opt - lhs_opt

# ─────────────────────────────────────────────
# IMPRESSÃO DOS RESULTADOS
# ─────────────────────────────────────────────
print()
print("╔══════════════════════════════════════════════════════╗")
print("║            RESULTADO DA OTIMIZAÇÃO                   ║")
print("╠══════════════════════════════════════════════════════╣")
print(f"║  Rr  (raio da roda)         = {Rr_opt:>10.5f}  m          ║")
print(f"║  Re  (raio efetivo)         = {Re_opt:>10.5f}  m          ║")
print(f"║  b   (meia largura de via)  = {b_opt:>10.5f}  m          ║")
print(f"║  Mc  (massa chassis)        = {Mc_opt:>10.4f}  kg         ║")
print(f"║  Mt  (massa total)          = {Mt_opt:>10.4f}  kg         ║")
print("╠══════════════════════════════════════════════════════╣")
print(f"║  ★  d MÁXIMO                = {d_opt:>10.6f}  m          ║")
print("╠══════════════════════════════════════════════════════╣")
print(f"║  Verificação da restrição:                           ║")
print(f"║    Fatrito = b·Mt·g/Re          = {lhs_opt:>10.5f}         ║")
print(f"║    Fmotriz = (Ma+Mc)·g·α/β      = {rhs_opt:>10.5f}         ║")
print(f"║    Fnet         = {margem:>10.5f}                         ║")
print(f"║    Restrição satisfeita?    {'✓  SIM' if margem > 0 else '✗  NÃO'}                   ║")
print("╚══════════════════════════════════════════════════════╝")

# ─────────────────────────────────────────────
# VISUALIZAÇÕES
# ─────────────────────────────────────────────
plt.style.use('dark_background')
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0d0d1a')

gs = gridspec.GridSpec(3, 3, figure=fig,
                       hspace=0.52, wspace=0.38,
                       left=0.06, right=0.97,
                       top=0.92, bottom=0.07)

GOLD   = '#FFD700'
CYAN   = '#00E5FF'
GREEN  = '#69FF47'
ORANGE = '#FF6B35'
RED    = '#FF3366'
PURPLE = '#BF5FFF'
BG     = '#0d0d1a'
PANEL  = '#141428'

def estilo_eixo(ax, title):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color('#333355')
    ax.tick_params(colors='#aaaacc', labelsize=8)
    ax.xaxis.label.set_color('#aaaacc')
    ax.yaxis.label.set_color('#aaaacc')
    ax.set_title(title, color=GOLD, fontsize=10, fontweight='bold', pad=8)
    ax.grid(True, color='#222244', linewidth=0.6, alpha=0.7)

N = 400

# ── 1. d vs Rr ──────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
Rr_v = np.linspace(*bounds[0], N)
d_Rr = calcular_d(Rr_v, Re_opt, Mc_opt)
ax1.plot(Rr_v, d_Rr, color=CYAN, linewidth=2.2)
ax1.axvline(Rr_opt, color=RED, linestyle='--', lw=1.8, label=f'Rr* = {Rr_opt:.4f} m')
ax1.axhline(d_opt, color=GREEN, linestyle=':', lw=1.4, alpha=0.7)
ax1.scatter([Rr_opt], [d_opt], color=RED, s=90, zorder=5)
ax1.set_xlabel('Rr (m)'); ax1.set_ylabel('d (m)')
ax1.legend(fontsize=8, facecolor='#1a1a35', edgecolor='#333355', labelcolor='white')
estilo_eixo(ax1, 'd  vs  Rr')

# ── 2. d vs Re ──────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
Re_v = np.linspace(*bounds[1], N)
d_Re = calcular_d(Rr_opt, Re_v, Mc_opt)
Re_min_c = b_opt * Mt_opt / (Ma + Mc_opt)
ax2.plot(Re_v, d_Re, color=CYAN, linewidth=2.2)
ax2.axvline(Re_opt,   color=RED,    linestyle='--', lw=1.8, label=f'Re* = {Re_opt:.4f} m')
ax2.axvline(Re_min_c, color=ORANGE, linestyle='-.', lw=1.6, label=f'Re_min = {Re_min_c:.4f} m')
ax2.fill_betweenx([0, d_Re.max()*1.05], bounds[1][0], Re_min_c,
                  color=RED, alpha=0.08)
ax2.scatter([Re_opt], [d_opt], color=RED, s=90, zorder=5)
ax2.set_ylim(0, d_Re.max()*1.05)
ax2.set_xlabel('Re (m)'); ax2.set_ylabel('d (m)')
ax2.legend(fontsize=8, facecolor='#1a1a35', edgecolor='#333355', labelcolor='white')
estilo_eixo(ax2, 'd  vs  Re')

# ── 3. d vs Mc (Re na fronteira) ────────────
ax3 = fig.add_subplot(gs[0, 2])
Mc_v = np.linspace(*bounds[3], N)
Re_bound = b_opt * (Ma + Mc_v + 1.5) / (Ma + Mc_v) * 0.9999
Re_bound = np.clip(Re_bound, bounds[1][0], bounds[1][1])
d_Mc = calcular_d(Rr_opt, Re_bound, Mc_v)
ax3.plot(Mc_v, d_Mc, color=PURPLE, linewidth=2.2)
ax3.axvline(Mc_opt, color=RED, linestyle='--', lw=1.8, label=f'Mc* = {Mc_opt:.1f} kg')
ax3.axhline(d_opt, color=GREEN, linestyle=':', lw=1.4, alpha=0.7)
ax3.scatter([Mc_opt], [d_opt], color=RED, s=90, zorder=5)
ax3.set_xlabel('Mc (kg)'); ax3.set_ylabel('d (m)')
ax3.legend(fontsize=8, facecolor='#1a1a35', edgecolor='#333355', labelcolor='white')
estilo_eixo(ax3, 'd  vs  Mc  (Re na fronteira da restrição)')

# ── 4. Heatmap d — Rr vs Re (zona viável) ───
ax4 = fig.add_subplot(gs[1, 0:2])
Rr_g = np.linspace(*bounds[0], 200)
Re_g = np.linspace(*bounds[1], 200)
RR, RE = np.meshgrid(Rr_g, Re_g)
D_map = calcular_d(RR, RE, Mc_opt)
constr_mask = restricao_valor(RR, RE, b_opt, Mc_opt)
D_map_f = np.where(constr_mask > 0, D_map, np.nan)

cf = ax4.contourf(RR, RE, D_map_f, levels=40, cmap='plasma')
cs = ax4.contour(RR, RE, D_map_f, levels=12, colors='white',
                  linewidths=0.5, alpha=0.35)
plt.colorbar(cf, ax=ax4, label='d (m)', shrink=0.9).ax.yaxis.label.set_color('#aaaacc')
ax4.scatter(Rr_opt, Re_opt, color=GREEN, s=160, zorder=6,
            marker='*', label=f'Ótimo ({Rr_opt:.3f}, {Re_opt:.3f})')
ax4.clabel(cs, fmt='%.2f', fontsize=7, colors='white')
ax4.set_xlabel('Rr (m)'); ax4.set_ylabel('Re (m)')
ax4.legend(fontsize=9, facecolor='#1a1a35', edgecolor='#333355', labelcolor='white')
estilo_eixo(ax4, 'Heatmap de d  (Rr × Re)  — apenas zona viável  [Mc = Mc*,  b = b*]')

# ── 5. Região viável — b vs Mc ──────────────
ax5 = fig.add_subplot(gs[1, 2])
b_g  = np.linspace(*bounds[2], 250)
Mc_g = np.linspace(*bounds[3], 250)
B, MC = np.meshgrid(b_g, Mc_g)
c_map = restricao_valor(Rr_opt, Re_opt, B, MC)

ax5.contourf(B, MC, c_map, levels=[-1e6, 0],
             colors=['#FF336622'], alpha=0.5)
ax5.contourf(B, MC, c_map, levels=[0, 1e6],
             colors=['#69FF4722'], alpha=0.4)
ax5.contour(B, MC, c_map, levels=[0], colors=[ORANGE], linewidths=2)
ax5.scatter(b_opt, Mc_opt, color=GREEN, s=200, zorder=6,
            marker='*', label=f'Ótimo\nb={b_opt:.3f}, Mc={Mc_opt:.1f}')
ax5.set_xlabel('b (m)'); ax5.set_ylabel('Mc (kg)')
ax5.legend(fontsize=8, facecolor='#1a1a35', edgecolor='#333355', labelcolor='white')
ax5.text(0.25, 0.35, 'INVIÁVEL', transform=ax5.transAxes,
         color=RED, fontsize=12, alpha=0.7, fontweight='bold',
         ha='center', va='center', rotation=20)
ax5.text(0.75, 0.70, 'VIÁVEL', transform=ax5.transAxes,
         color=GREEN, fontsize=12, alpha=0.7, fontweight='bold',
         ha='center', va='center', rotation=20)
estilo_eixo(ax5, 'Região viável  (b × Mc)')

# ── 6. Análise de sensibilidade ─────────────
ax6 = fig.add_subplot(gs[2, 0:2])
pct = np.linspace(-30, 30, 200)
vars_sens = {
    'Rr':  [calcular_d(Rr_opt*(1+p/100), Re_opt, Mc_opt) for p in pct],
    'Re':  [calcular_d(Rr_opt, Re_opt*(1+p/100), Mc_opt) for p in pct],
    'b':   [calcular_d(Rr_opt, Re_opt, Mc_opt) for p in pct],   # b não entra em d directamente
    'Mc':  [calcular_d(Rr_opt, Re_opt, Mc_opt*(1+p/100)) for p in pct],
}
cores = [CYAN, ORANGE, PURPLE, GREEN]
for (nome, vals), cor in zip(vars_sens.items(), cores):
    d_norm = [(v - d_opt)/d_opt * 100 for v in vals]
    ax6.plot(pct, d_norm, color=cor, linewidth=2.2, label=nome)
ax6.axhline(0, color='white', linewidth=0.8, alpha=0.5)
ax6.axvline(0, color='white', linewidth=0.8, alpha=0.5)
ax6.set_xlabel('Variação do parâmetro (%)')
ax6.set_ylabel('Variação em d (%)')
ax6.legend(fontsize=9, facecolor='#1a1a35', edgecolor='#333355',
           labelcolor='white', title='Variável', title_fontsize=8)
estilo_eixo(ax6, 'Análise de Sensibilidade  — impacto de cada variável em d  (± 30%)')

# ── 7. Painel de resultados ──────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor(PANEL)
ax7.axis('off')
for sp in ax7.spines.values():
    sp.set_color('#333355')

linhas = [
    ("VARIÁVEL",     "VALOR",         ""),
    ("─" * 13,       "─" * 11,        ""),
    ("Rr",           f"{Rr_opt:.5f}", "m"),
    ("Re",           f"{Re_opt:.5f}", "m"),
    ("b",            f"{b_opt:.5f}",  "m"),
    ("Mc",           f"{Mc_opt:.3f}", "kg"),
    ("Mt",           f"{Mt_opt:.3f}", "kg"),
    ("─" * 13,       "─" * 11,        ""),
    ("★ d  MÁX",     f"{d_opt:.6f}", "m"),
    ("─" * 13,       "─" * 11,        ""),
    ("LHS restr.",   f"{lhs_opt:.4f}", ""),
    ("RHS restr.",   f"{rhs_opt:.4f}", ""),
    ("Margem",       f"{margem:.5f}", ""),
    ("─" * 13,       "─" * 11,        ""),
    ("Viável?",      "✓  SIM" if margem > -1e-6 else "✗  NÃO", ""),
]
y = 0.97
for nome, val, unit in linhas:
    c = GREEN if nome == "★ d  MÁX" else ("#666688" if nome.startswith("─") else "#ddddee")
    ax7.text(0.04, y, nome, transform=ax7.transAxes, fontsize=8.5,
             fontfamily='monospace', va='top', color=c)
    ax7.text(0.50, y, val,  transform=ax7.transAxes, fontsize=8.5,
             fontfamily='monospace', va='top', color=GOLD if nome == "★ d  MÁX" else '#aaaacc')
    ax7.text(0.88, y, unit, transform=ax7.transAxes, fontsize=8.5,
             fontfamily='monospace', va='top', color='#888899')
    y -= 0.068

ax7.set_title('Resultados Ótimos', color=GOLD, fontsize=10,
              fontweight='bold', pad=8)

# ── Título principal ────────────────────────
fig.text(0.5, 0.965,
         "Maximização de  d = Rr·(Rr + Hrchasis + 0.5)·β / Re",
         ha='center', va='top', fontsize=15, color=GOLD,
         fontweight='bold', fontfamily='monospace')
fig.text(0.5, 0.946,
         "Sujeito a:  b·Mt·g/Re  <  (Ma+Mc)·g·α/β",
         ha='center', va='top', fontsize=11, color='#aaaacc',
         fontfamily='monospace')
plt.show()
