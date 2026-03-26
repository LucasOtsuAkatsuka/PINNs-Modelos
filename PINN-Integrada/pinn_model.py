"""
pinn_model.py — PINN unificada: Rede N (perfis) + Rede K (kyam)

Este arquivo define as duas redes neurais e todas as funções auxiliares.
É o "motor" do sistema — o pinn_train.py apenas chama o que está aqui.

Inclui versões batch das funções para treino vetorizado em GPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (
    Z_T,       # Altura total da torre em metros
    G_B,       # Vazão mássica do gás seco [kg/m²s]
    CP_B,      # Calor específico do gás seco [J/kg·K]
    CP_W_GAS,  # Calor específico do vapor d'água no gás [J/kg·K]
    CP_W_LIQ,  # Calor específico da água líquida [J/kg·K]
    DH_VAP,    # Entalpia de vaporização da água [J/kg]
    LE,        # Número de Lewis
    SCALE_YW,  # Escala típica de Yw
    SCALE_L,   # Escala típica de L
    SCALE_T,   # Escala típica de temperatura
)


# ════════════════════════════════════════════════════════════════
# DETECÇÃO AUTOMÁTICA DE DISPOSITIVO
# ════════════════════════════════════════════════════════════════

def get_device():
    """Detecta o melhor dispositivo disponível: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"[GPU] Usando CUDA: {torch.cuda.get_device_name(0)}")
        return dev
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        dev = torch.device('mps')
        print("[GPU] Usando Apple MPS")
        return dev
    else:
        print("[CPU] Nenhuma GPU detectada, usando CPU")
        return torch.device('cpu')


# REDE N - ProfileNet
# rede que simula o interior da torre
class ProfileNet(nn.Module):

    def __init__(self, hidden_layers=4, hidden_dim=32):
        super().__init__()

        # As 5 entradas são: z_norm, TL_in_norm, TG_in_norm, Yw_in_norm, L_in_norm
        layers = [nn.Linear(5, hidden_dim), nn.SiLU()]

        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]

        # Última camada: 64 -> 4 (Yw, L, TG, TL)
        # Sem ativação pq a transformação física é feita no forward()
        layers.append(nn.Linear(hidden_dim, 4))

        # nn.Sequential empacota a lista numa rede que processa em sequência da arquitetura
        # O * tira de dentro da chaves Sequential(*[a,b,c]) == Sequential(a,b,c)
        self.net = nn.Sequential(*layers)

        # Inicialização dos pesos com Xavier
        # Xavier calibra os pesos para que o sinal flua bem entre as camadas
        for m in self.net:
            if isinstance(m, nn.Linear):             # só camadas lineares têm pesos
                nn.init.xavier_normal_(m.weight)     # distribuição normal calibrada
                nn.init.zeros_(m.bias)               # todos os vies começam em zero

    def forward(self, z_norm, TL_in_norm, TG_in_norm, Yw_in_norm, L_in_norm):
        # forward() define o que acontece quando você chama profile_net(z, tl, tg, yw, l)
        # PyTorch chama este método automaticamente, não chamar nunca .forward() direto
        # Recebe cinco tensores de forma (N, 1) e retorna (N, 4)

        # Une as 5 entradas lado a lado para dar 5 colunas
        # (N,1) + (N,1) + ... -> (N, 5)
        x = torch.cat([z_norm, TL_in_norm, TG_in_norm, Yw_in_norm, L_in_norm], dim=1)

        # Passa pelas camadas -> 4 números normalizados por ponto
        raw = self.net(x)   # forma: (N, 4)

        # Transforma saídas em variáveis físicas

        # Yw: fração mássica de vapor d'água no gás
        # sigmoid mapeia qualquer real -> (0, 1)
        # Yw fica em torno de (0.005, 0.060)
        Yw = 0.005 + 0.055 * torch.sigmoid(raw[:, 0:1])

        # L: vazão de líquido
        # tanh mapeia qualquer real -> (-1, 1)
        # L fica em (2.0, 10.0) para cobrir a faixa variável de L_in
        L  = 6.0 + 4.0 * torch.tanh(raw[:, 1:2])

        # TG e TL
        TG = 290.0 + 25.0  * raw[:, 2:3]
        TL = 300.0 + 25.0  * raw[:, 3:4]

        # Empilha as 4 variáveis de volta em um tensor (N, 4)
        return torch.cat([Yw, L, TG, TL], dim=1)



# REDE K
# Mapeia leituras dos sensores -> coeficiente Kyam
class KyamNet(nn.Module):

    def __init__(self, hidden_dim=32):
        super().__init__()

        # 6 entradas: TL_in, TG_out, TG_in, TL_out, Yw_in, L_in normalizados
        # 1 saída: o valor de Kyam
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # inicialização xavier
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, sensors_norm):
        # Recebe tensor (B, 6) com os 6 sensores normalizados
        raw = self.net(sensors_norm)

        # softplus(x) = log(1 + eˣ)
        return 0.5 + F.softplus(raw)


# ════════════════════════════════════════════════════════════════
# FUNÇÕES SINGLE-SAMPLE (inferência / predict_single)
# ════════════════════════════════════════════════════════════════

def normalize_sensors(TL_in, TG_out, TG_in, TL_out, Yw_in, L_in):
    """
    Recebe os 6 valores (4 sensores + Yw_in + L_in) e os normaliza
    """
    vals = torch.tensor([
        (float(TL_in)  - 300.0) / 15.0,
        (float(TG_out) - 290.0) / 10.0,
        (float(TG_in)  - 285.0) / 10.0,
        (float(TL_out) - 295.0) / 10.0,
        (float(Yw_in)  - 0.012) / 0.008,   # centro ~0.012, escala ~0.008
        (float(L_in)   - 6.0)   / 2.0,     # centro ~6.0, escala ~2.0
    ], dtype=torch.float32)

    return vals.unsqueeze(0)  # (1, 6)


def normalize_inputs(TL_in, TG_in, Yw_in, L_in):
    """
    Normaliza TL_in, TG_in, Yw_in e L_in para passar para a ProfileNet
    Retorna quatro tensores separados de forma (1, 1)
    """
    tl = torch.tensor(float(TL_in), dtype=torch.float32).reshape(1, 1)
    tg = torch.tensor(float(TG_in), dtype=torch.float32).reshape(1, 1)
    yw = torch.tensor(float(Yw_in), dtype=torch.float32).reshape(1, 1)
    li = torch.tensor(float(L_in),  dtype=torch.float32).reshape(1, 1)

    return (
        (tl - 300.0) / 15.0,
        (tg - 285.0) / 10.0,
        (yw - 0.012) / 0.008,
        (li - 6.0)   / 2.0,
    )


def make_collocation(n_colloc):
    """
    Gera os pontos em z onde as EDOs serão verificadas
    Mistura metade fixa e metade aleatória
    """
    n_f = n_colloc // 2
    n_r = n_colloc - n_f

    z_f = torch.linspace(0, Z_T, n_f).unsqueeze(1)  # (n_f, 1)
    z_r = torch.rand(n_r, 1) * Z_T

    z_all = torch.cat([z_f, z_r], dim=0)

    return z_all.requires_grad_(True)


def physics_loss(profile_net, z_c, TL_in_norm, TG_in_norm, Yw_in_norm, L_in_norm, kyam):
    """
    Calcula quanto a ProfileNet viola as 4 EDOs do processo físico
    """

    # Normaliza z de [0, Z_T] para [0, 1] antes de entrar na rede
    z_norm = z_c / Z_T   # (Nc, 1)

    # Passa pela ProfileNet -> perfis em cada ponto z
    state = profile_net(z_norm, TL_in_norm, TG_in_norm, Yw_in_norm, L_in_norm)  # (Nc, 4)

    # Extrai cada variável por nome
    Yw = state[:, 0]
    L  = state[:, 1]
    TG = state[:, 2]
    TL = state[:, 3]

    # Deriva automaticamente por autograd
    dYw_dz = torch.autograd.grad(Yw.sum(), z_c, create_graph=True)[0].squeeze(-1)
    dL_dz  = torch.autograd.grad(L.sum(),  z_c, create_graph=True)[0].squeeze(-1)
    dTG_dz = torch.autograd.grad(TG.sum(), z_c, create_graph=True)[0].squeeze(-1)
    dTL_dz = torch.autograd.grad(TL.sum(), z_c, create_graph=True)[0].squeeze(-1)

    # Preparação das variáveis para as EDOs
    kyam_v = kyam.reshape(-1)[0]

    L_s  = torch.clamp(L,  min=0.1)
    Yw_s = torch.clamp(Yw, min=1e-4)
    TL_c = torch.clamp(TL, 260.0, 380.0)

    # Pressão de saturação do vapor d'água
    psat_val = torch.exp(73.649 - 7258.2 / TL_c - 7.3037 * torch.log(TL_c) + 4.1653e-6 * TL_c**2)
    psat_val = torch.clamp(psat_val, max=101325.0 * 0.99)

    # Yw_I: fração mássica de vapor no contato gás-líquido
    Yw_I = 0.622 * psat_val / (101325.0 - psat_val)

    # Força motriz da transferência de massa
    dYw_diff = Yw_I - Yw_s

    # Calor específico da mistura gás seco + vapor
    Cp_h = CP_B + Yw_s * CP_W_GAS

    # Coeficiente de transferência de calor por convecção
    hG_aH = LE * kyam_v * Cp_h

    # 4 EDOs
    rhs_Yw = kyam_v * dYw_diff / G_B
    rhs_L  = kyam_v * dYw_diff
    rhs_TG = (hG_aH*(TL-TG) + kyam_v*dYw_diff*CP_W_GAS*(TL-TG)) / (G_B * Cp_h)
    rhs_TL = (hG_aH*(TL-TG) + kyam_v*dYw_diff*DH_VAP) / (L_s * CP_W_LIQ)

    # Resíduos normalizados
    loss = (
        ((dYw_dz - rhs_Yw) / SCALE_YW)**2 +
        ((dL_dz  - rhs_L)  / SCALE_L)**2 +
        ((dTG_dz - rhs_TG) / SCALE_T)**2 +
        ((dTL_dz - rhs_TL) / SCALE_T)**2
    )

    return loss.mean()


def data_loss(profile_net, TL_in, TG_out, TG_in, TL_out, Yw_in, L_in):
    """
    Calcula quanto a rede erra nas condições de contorno medidas pelos sensores
    Usa Yw_in e L_in por amostra (não mais constantes)
    """

    # Converte todos os inputs para tensores float32
    TL_in_v  = torch.tensor(float(TL_in),  dtype=torch.float32)
    TG_out_v = torch.tensor(float(TG_out), dtype=torch.float32)
    TG_in_v  = torch.tensor(float(TG_in),  dtype=torch.float32)
    TL_out_v = torch.tensor(float(TL_out), dtype=torch.float32)
    Yw_in_v  = torch.tensor(float(Yw_in),  dtype=torch.float32)
    L_in_v   = torch.tensor(float(L_in),   dtype=torch.float32)

    # Normaliza as entradas da torre para passar à ProfileNet
    TL_in_n, TG_in_n, Yw_in_n, L_in_n = normalize_inputs(TL_in_v, TG_in_v, Yw_in_v, L_in_v)

    # Cria tensores para os dois extremos da torre
    z0 = torch.zeros(1, 1)  # entrada gás, saída líquido
    zT = torch.ones(1, 1)   # entrada líquido — saída gás

    # Avalia a rede nos dois extremos
    s0 = profile_net(z0, TL_in_n, TG_in_n, Yw_in_n, L_in_n)  # perfil em z=0
    sT = profile_net(zT, TL_in_n, TG_in_n, Yw_in_n, L_in_n)  # perfil em z=Z_T

    # Condições de contorno usando Yw_in e L_in por amostra
    loss = (
        ((s0[0, 0] - Yw_in_v) / SCALE_YW)**2 +   # Yw em z=0 == Yw_in da amostra
        ((s0[0, 1] - L_in_v) / SCALE_L)**2  +     # L  em z=0 == L_in da amostra
        ((s0[0, 2] - TG_in_v) / SCALE_T)**2  +    # TG em z=0 == TG_in medido
        ((s0[0, 3] - TL_out_v) / SCALE_T)**2  +   # TL em z=0 == TL_out medido
        ((sT[0, 2] - TG_out_v) / SCALE_T)**2  +   # TG em z=ZT == TG_out medido
        ((sT[0, 3] - TL_in_v) / SCALE_T)**2       # TL em z=ZT == TL_in medido
    )
    return loss


# ════════════════════════════════════════════════════════════════
# FUNÇÕES BATCH (treino vetorizado — sem loop Python)
# ════════════════════════════════════════════════════════════════

def normalize_sensors_batch(TL_in, TG_out, TG_in, TL_out, Yw_in, L_in):
    """
    Versão batch de normalize_sensors.
    Recebe tensores (B,) já no device correto.
    Retorna (B, 6).
    """
    return torch.stack([
        (TL_in  - 300.0) / 15.0,
        (TG_out - 290.0) / 10.0,
        (TG_in  - 285.0) / 10.0,
        (TL_out - 295.0) / 10.0,
        (Yw_in  - 0.012) / 0.008,
        (L_in   - 6.0)   / 2.0,
    ], dim=1)


def normalize_inputs_batch(TL_in, TG_in, Yw_in, L_in):
    """
    Versão batch de normalize_inputs.
    Recebe tensores (B,) já no device correto.
    Retorna quatro tensores (B, 1).
    """
    return (
        ((TL_in - 300.0) / 15.0).unsqueeze(1),
        ((TG_in - 285.0) / 10.0).unsqueeze(1),
        ((Yw_in - 0.012) / 0.008).unsqueeze(1),
        ((L_in  - 6.0)   / 2.0).unsqueeze(1),
    )


def make_collocation_batch(B, n_colloc, device=None):
    """
    Gera pontos de colocação para B amostras simultaneamente.
    Retorna (B, Nc, 1) com requires_grad=True.
    """
    n_f = n_colloc // 2
    n_r = n_colloc - n_f

    z_f = torch.linspace(0, Z_T, n_f, device=device)
    z_f = z_f.unsqueeze(0).expand(B, -1)           # (B, n_f)

    z_r = torch.rand(B, n_r, device=device) * Z_T  # (B, n_r)

    z_all = torch.cat([z_f, z_r], dim=1).unsqueeze(2)  # (B, Nc, 1)

    return z_all.requires_grad_(True)


def physics_loss_batch(profile_net, z_c, TL_in_n, TG_in_n, Yw_in_n, L_in_n, kyam_batch):
    """
    Versão batch de physics_loss — processa todo o mini-batch numa única passada.

    Args:
        z_c:         (B, Nc, 1)  pontos de colocação, requires_grad=True
        TL_in_n ...  (B, 1)     condições normalizadas
        kyam_batch:  (B, 1)     kyam por amostra (saída da KyamNet)
    """
    B, Nc, _ = z_c.shape
    BNc = B * Nc

    # Achata z para (B*Nc, 1) e normaliza
    z_flat = z_c.reshape(BNc, 1) / Z_T

    # Expande condições de (B, 1) → (B, Nc, 1) → (B*Nc, 1)
    tl_flat = TL_in_n.unsqueeze(1).expand(B, Nc, 1).reshape(BNc, 1)
    tg_flat = TG_in_n.unsqueeze(1).expand(B, Nc, 1).reshape(BNc, 1)
    yw_flat = Yw_in_n.unsqueeze(1).expand(B, Nc, 1).reshape(BNc, 1)
    l_flat  = L_in_n.unsqueeze(1).expand(B, Nc, 1).reshape(BNc, 1)

    # UMA passada pela rede: (B*Nc, 4)
    state = profile_net(z_flat, tl_flat, tg_flat, yw_flat, l_flat)

    Yw = state[:, 0]   # (B*Nc,)
    L  = state[:, 1]
    TG = state[:, 2]
    TL = state[:, 3]

    # Gradientes em relação a z_c original (B, Nc, 1)
    dYw_dz = torch.autograd.grad(Yw.sum(), z_c, create_graph=True)[0].reshape(BNc)
    dL_dz  = torch.autograd.grad(L.sum(),  z_c, create_graph=True)[0].reshape(BNc)
    dTG_dz = torch.autograd.grad(TG.sum(), z_c, create_graph=True)[0].reshape(BNc)
    dTL_dz = torch.autograd.grad(TL.sum(), z_c, create_graph=True)[0].reshape(BNc)

    # kyam: (B, 1) → (B*Nc,)
    kyam_v = kyam_batch.squeeze(1).unsqueeze(1).expand(B, Nc).reshape(BNc)

    # Tudo (B*Nc,) — operações vetorizadas
    L_s  = torch.clamp(L,  min=0.1)
    Yw_s = torch.clamp(Yw, min=1e-4)
    TL_c = torch.clamp(TL, 260.0, 380.0)

    psat_val = torch.exp(73.649 - 7258.2 / TL_c - 7.3037 * torch.log(TL_c) + 4.1653e-6 * TL_c**2)
    psat_val = torch.clamp(psat_val, max=101325.0 * 0.99)

    Yw_I = 0.622 * psat_val / (101325.0 - psat_val)
    dYw_diff = Yw_I - Yw_s

    Cp_h = CP_B + Yw_s * CP_W_GAS
    hG_aH = LE * kyam_v * Cp_h

    rhs_Yw = kyam_v * dYw_diff / G_B
    rhs_L  = kyam_v * dYw_diff
    rhs_TG = (hG_aH * (TL - TG) + kyam_v * dYw_diff * CP_W_GAS * (TL - TG)) / (G_B * Cp_h)
    rhs_TL = (hG_aH * (TL - TG) + kyam_v * dYw_diff * DH_VAP) / (L_s * CP_W_LIQ)

    residual = (
        ((dYw_dz - rhs_Yw) / SCALE_YW)**2 +
        ((dL_dz  - rhs_L)  / SCALE_L)**2 +
        ((dTG_dz - rhs_TG) / SCALE_T)**2 +
        ((dTL_dz - rhs_TL) / SCALE_T)**2
    )

    return residual.mean()


def data_loss_batch(profile_net, TL_in, TG_out, TG_in, TL_out, Yw_in, L_in, device):
    """
    Versão batch de data_loss — processa todo o mini-batch numa única passada.

    Args: todos (B,) tensores no device.
    """
    B = TL_in.shape[0]

    TL_in_n, TG_in_n, Yw_in_n, L_in_n = normalize_inputs_batch(TL_in, TG_in, Yw_in, L_in)

    z0 = torch.zeros(B, 1, device=device)   # base
    zT = torch.ones(B, 1, device=device)    # topo

    s0 = profile_net(z0, TL_in_n, TG_in_n, Yw_in_n, L_in_n)  # (B, 4)
    sT = profile_net(zT, TL_in_n, TG_in_n, Yw_in_n, L_in_n)  # (B, 4)

    loss = (
        ((s0[:, 0] - Yw_in)  / SCALE_YW)**2 +
        ((s0[:, 1] - L_in)   / SCALE_L)**2 +
        ((s0[:, 2] - TG_in)  / SCALE_T)**2 +
        ((s0[:, 3] - TL_out) / SCALE_T)**2 +
        ((sT[:, 2] - TG_out) / SCALE_T)**2 +
        ((sT[:, 3] - TL_in)  / SCALE_T)**2
    )

    return loss.mean()
