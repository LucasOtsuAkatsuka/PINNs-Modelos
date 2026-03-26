"""
config.py — Parâmetros físicos constantes e hiperparâmetros.
Torre de resfriamento contracorrente de contato direto.
"""

# =======================================
# constantes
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
dist_STD = NOISE_STD           # alias usado pelo gerador de dados
TL_IN_VARIATION = 1.0
TG_IN_VARIATION = 1.0

# Faixas realistas para Yw_in e L_in (variáveis por amostra)
YW_IN_MIN = 0.005              # Umidade mínima do ar na entrada (ar seco)
YW_IN_MAX = 0.020              # Umidade máxima do ar na entrada (ar úmido)
L_IN_MIN  = 4.0                # Vazão mínima de água (kg/m²·s)
L_IN_MAX  = 8.0                # Vazão máxima de água (kg/m²·s)

# =================================
# Hiperparâmetros da PINN unificada
# =================================
PINN_EPOCHS = 2000
PINN_N_COLLOC = 50
PINN_LR = 1e-4
PINN_W_PHYS = 10.0
PINN_W_BC = 20.0
PINN_GRAD_CLIP = 3.0
PINN_BATCH_SIZE = 32            # Mini-batch: amostras por passo de gradiente
PINN_TRAIN_SPLIT = 0.8
