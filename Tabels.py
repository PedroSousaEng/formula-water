"""
=============================================================
  OTIMIZAÇÃO DE DISTÂNCIA  |  Fa < Fmotriz
=============================================================
  d       = (Rrodas + 0.60) * Rrodas / Reixo

  Mtotal  = Mcarro + Mcontentor
  Fa      = 0.008 * Mtotal * g
  Fmotriz = Mcontentor * g * 0.9 * (Reixo / Rrodas)

  Condição normal   : Fmotriz >        Fa
  Condição margem   : Fmotriz > 1.15 * Fa  (15% de margem)
=============================================================
"""

import numpy as np

# ╔══════════════════════════════════════════════════════════╗
# ║         DEFINE OS INTERVALOS DAS VARIÁVEIS AQUI        ║
# ╠══════════════════════════════════════════════════════════╣

#              mínimo   máximo
Mcontentor = (   0,      0.5  )    # kg
Rrodas     = (   0.03,   0.1)    # m

# Número de pontos por variável (mais = mais preciso)
N_PONTOS = 20

# ╚══════════════════════════════════════════════════════════╝


# ── Constantes ───────────────────────────────────────────
MCARRO = 1.0
G      = 9.8
REIXO  = 0.003    # m (3 mm)


# ── Funções ──────────────────────────────────────────────

def distancia(Rr, Mc, Rr_val=None):
    Mtotal  = MCARRO + Mc
    Fa, Fm  = forcas(Mc, Rr)

    d1 = (Rr + 0.51) * Rr / REIXO

    Futil = Fm - Fa
    if Futil <= 0:
        d2 = 0
    else:
        d2 = ((Futil / Mtotal) * (0.51 + Rr) * (Rr / REIXO)) / (0.008 * G)

    return d1 + d2

def forcas(Mc, Rr):
    Mtotal  = MCARRO + Mc
    Fa      = 0.001 * Mtotal * G
    Fmotriz = Mc * G * 0.9 * (REIXO / Rr)
    return Fa, Fmotriz


# ── Grelha automática ────────────────────────────────────

Mcs = np.linspace(Mcontentor[0], Mcontentor[1], N_PONTOS)
Rrs = np.linspace(Rrodas[0],     Rrodas[1],     N_PONTOS)

resultados = []
for Mc in Mcs:
    for Rr in Rrs:
        Fa, Fm  = forcas(Mc, Rr)
        d       = distancia(Rr, Mc)
        valido  = Fm >        Fa          # condição normal
        margem  = Fm > 1.15 * Fa         # condição com 15% margem
        resultados.append((Mc, Rr, d, Fa, Fm, valido, margem))

resultados.sort(key=lambda r: -r[2])

validos = [r for r in resultados if r[5]]
margem  = [r for r in resultados if r[6]]
melhor_normal = validos[0] if validos else None
melhor_margem = margem[0]  if margem  else None


# ── Função para imprimir tabela ──────────────────────────

def imprimir_tabela(titulo, subtitulo, dados, col_ok):
    SEP = "─" * 84
    print()
    print("═" * 84)
    print(f"  {titulo}")
    print(f"  {subtitulo}")
    print("═" * 84)
    print(f"  {'#':<5} {'Mc (kg)':<13} {'Rrodas (m)':<13} {'d (m)':<14} {'Fa (N)':<11} {'Fmotriz (N)':<13} {'OK'}")
    print(SEP)
    for i, r in enumerate(dados, 1):
        Mc, Rr, d, Fa, Fm = r[0], r[1], r[2], r[3], r[4]
        flag = "✓" if r[col_ok] else "✗"
        print(f"  {i:<5} {Mc:<13.4f} {Rr:<13.4f} {d:<14.4f} {Fa:<11.6f} {Fm:<13.6f} {flag}")
    print(SEP)


def imprimir_melhor(melhor, label):
    print()
    print("═" * 84)
    print(f"  MELHOR RESULTADO  —  {label}")
    print("═" * 84)
    if melhor is None:
        print("  ✗  Nenhuma combinação satisfaz esta condição.")
    else:
        Mc, Rr, d, Fa, Fm = melhor[0], melhor[1], melhor[2], melhor[3], melhor[4]
        print(f"  Mcontentor  =  {Mc:.4f} kg")
        print(f"  Rrodas      =  {Rr:.4f} m")
        print(f"  Reixo       =  {REIXO*1000:.0f} mm  (fixo)")
        print()
        print(f"  Fa          =  {Fa:.6f} N")
        print(f"  Fmotriz     =  {Fm:.6f} N")
        print(f"  Fmotriz/Fa  =  {Fm/Fa*100:.1f} %")
        print()
        print(f"  ► d (máx)   =  {d:.4f} m")
    print("═" * 84)


# ── TABELA 1 — condição normal ───────────────────────────

imprimir_tabela(
    "TABELA 1  |  Condição normal  :  Fmotriz > Fa",
    "✓ = Fmotriz > Fa     ✗ = condição violada",
    resultados, col_ok=5
)
imprimir_melhor(melhor_normal, "Fmotriz > Fa")


# ── TABELA 2 — margem 15% ────────────────────────────────

imprimir_tabela(
    "TABELA 2  |  Condição com margem  :  Fmotriz > 1.15 × Fa  (15% de margem)",
    "✓ = Fmotriz > 1.15 × Fa     ✗ = condição violada",
    resultados, col_ok=6
)
imprimir_melhor(melhor_margem, "Fmotriz > 1.15 × Fa  (15% de margem)")

print()