"""
config.py — Parâmetros físicos constantes e hiperparâmetros.
Torre de resfriamento contracorrente de contato direto.

Treinamento em 2 estágios:
  Estágio 1 — ProfileNet + kyam como parâmetro livre por amostra
  Estágio 2 — KyamNet como regressão supervisionada (sensores → kyam)
"""

# =======================================
# Constantes físicas
# =======================================
Z_T = 1.8               # Altura do fill (m)
G_B = 8.0               # Vazão de ar seco (kg/m²·s)
L_IN = 5.8              # Vazão de água na entrada - topo (kg/m²·s)
YW_IN = 0.01            # Razão de umidade do ar na entrada - base

CP_B = 1005.0           # Calor específico do ar seco (J/kg·K)
CP_W_GAS = 1860.0       # Calor específico do vapor d'água (J/kg·K)
CP_W_LIQ = 4186.0       # Calor específico da água líquida (J/kg·K)
DH_VAP = 2.45e6         # Entalpia de vaporização da água (J/kg)
LE = 0.9                # Número de Lewis

TL_IN_NOMINAL = 307.0   # Temperatura da água entrando (topo)
TG_IN_NOMINAL = 286.0   # Temperatura do ar entrando (base)

# =================
# Escalas de normalização
# =================
SCALE_YW = 5e-3
SCALE_L = 0.04
SCALE_T = 2.0

# =============================
# Defaults de geração de dados
# =============================
NOISE_STD = 0.15
dist_STD = NOISE_STD
TL_IN_VARIATION = 1.0
TG_IN_VARIATION = 1.0

YW_IN_MIN = 0.005
YW_IN_MAX = 0.020
L_IN_MIN  = 4.0
L_IN_MAX  = 8.0

# =============================================
# Hiperparâmetros — Estágio 1 (ProfileNet + kyam livre)
# =============================================
S1_EPOCHS = 1500           # Épocas do estágio 1
S1_N_COLLOC = 50           # Pontos de colocação por amostra
S1_LR = 3e-4              # Taxa de aprendizado (pode ser mais alta: só 1 rede + escalares)
S1_LR_KYAM = 1e-2         # Taxa de aprendizado dos parâmetros kyam (mais alta)
S1_W_PHYS = 5.0           # Peso da perda física
S1_W_BC = 150.0        # Peso da perda de dados (boundary conditions)
S1_GRAD_CLIP = 3.0        # Clip de gradiente
S1_BATCH_SIZE = 32        # Mini-batch
S1_KYAM_INIT = 1.5        # Valor inicial do parâmetro kyam (no espaço raw, ~3.5 após softplus)

# =============================================
# Hiperparâmetros — Estágio 2 (KyamNet supervisionada)
# =============================================
S2_EPOCHS = 1000           # Épocas do estágio 2
S2_LR = 1e-3              # Taxa de aprendizado (regressão simples, converge rápido)
S2_BATCH_SIZE = 64        # Mini-batch maior (sem physics_loss, é leve)

# =============================================
# Geral
# =============================================
PINN_TRAIN_SPLIT = 0.8    # Fração treino/teste
