"""
physics.py — As 4 EDOs do modelo Restrepo-Reyes (não-saturado)

Este arquivo é o "simulador clássico" da torre de resfriamento.
Ele resolve as equações físicas do processo usando métodos numéricos
tradicionais (sem redes neurais).

Serve para duas coisas:
  1. Gerar os dados sintéticos que vão treinar a PINN
  2. Plotar perfis de referência para comparar com a PINN depois
"""

import numpy as np
from scipy.integrate import solve_ivp  # Integrador numérico de EDOs
from config import Z_T, G_B, CP_B, CP_W_GAS, CP_W_LIQ, DH_VAP, LE, YW_IN, L_IN


def psat(T):
    """
    Calcula a pressão de vapor saturado da água em Pascal,
    dada a temperatura T em Kelvin.

    Em palavras simples: responde à pergunta
    "a que pressão a água começa a evaporar nessa temperatura?"

    A fórmula é a Equação de Antoine — empírica, ajustada a dados
    experimentais de vapor d'água coletados ao longo de séculos.
    """

    # Antes de calcular, limita T ao intervalo [260, 380] K
    # Por quê? O integrador pode testar valores absurdos durante seus passos
    # internos. Se T for negativo, log(T) explode. Se for muito alto,
    # o exponencial explode. O clip é uma proteção de segurança.
    T = np.clip(T, 260, 380)

    # A equação em si — quatro termos somados dentro de um exp()
    # Cada coeficiente (73.649, 7258.2, etc.) foi determinado experimentalmente
    # Não tente derivar esses números — são constantes empíricas
    return np.exp(73.649 - 7258.2 / T - 7.3037 * np.log(T) + 4.1653e-6 * T**2)


def yw_sat(T, Patm=101325.0):
    """
    Calcula a fração mássica de vapor d'água em equilíbrio
    com o líquido na temperatura T.

    Em palavras simples: "se o gás estivesse em contato com
    água líquida a temperatura T por tempo infinito, quanto
    vapor ele teria?"

    Esse valor é o "alvo" — a quantidade de vapor que o gás
    quer atingir. A diferença entre esse alvo e o que o gás
    tem agora é o que impulsiona a transferência de massa.
    """

    ps = psat(T)  # primeiro calcula a pressão de saturação

    # Garante que psat não chegue ao valor da pressão atmosférica
    # Se ps == Patm, o denominador lá embaixo vira zero — divisão impossível
    # 0.99 * Patm é uma margem de segurança
    ps = np.minimum(ps, Patm * 0.99)

    # Fórmula da lei de Dalton para misturas úmidas
    # O 0.622 vem de: massa molar da água (18) / massa molar do ar seco (29) ≈ 0.622
    # Resultado: kg de vapor por kg de ar seco
    return 0.622 * ps / (Patm - ps)


def odes(z, state, kyam):
    """
    Define as 4 equações diferenciais que governam o processo na torre.

    O SciPy chama essa função repetidamente durante a integração.
    A cada chamada, recebe a posição z e o estado atual,
    e deve retornar as 4 derivadas (taxas de variação com z).

    É como descrever as "regras do jogo" — dado onde você está,
    qual é a velocidade de mudança de cada variável?
    """

    # Desempacota o vetor de estado nas 4 variáveis com nomes legíveis
    Yw, L, TG, TL = state

    # Proteções numéricas — o integrador pode testar valores fisicamente
    # impossíveis nos seus passos internos. Sem esses limites:
    # - L <= 0: divisão por zero em dTL_dz
    # - TG, TL <= 0: log explode em psat()
    # - Yw <= 0: pode causar instabilidade nas equações
    L  = max(L,  0.1)
    TG = max(TG, 260.0)
    TL = max(TL, 260.0)
    Yw = max(Yw, 1e-4)

    # Yw_I: quanto vapor o gás "quer ter" no equilíbrio com o líquido
    Yw_I = yw_sat(TL)

    # dYw: força motriz da transferência de massa
    # Positivo → gás absorve vapor (evaporação predomina)
    # Negativo → gás perde vapor (condensação predomina)
    dYw = Yw_I - Yw

    # Calor específico da mistura: ar seco + vapor que já está no gás
    Cp_h = CP_B + Yw * CP_W_GAS

    # Coeficiente global de transferência de calor
    # Inclui o número de Lewis (LE), que relaciona difusividade
    # térmica com difusividade mássica do vapor no ar
    hG_aH = LE * kyam * Cp_h

    # ── As 4 EDOs ────────────────────────────────────────────────
    # Cada uma descreve como uma variável muda ao longo da altura z

    # EDO 1: variação da umidade do gás
    # Kyam controla quão rápido o vapor é transferido
    dYw_dz = kyam * dYw / G_B

    # EDO 2: variação da vazão de líquido
    # O líquido perde (ou ganha) massa pelo mesmo processo de transferência
    dL_dz = kyam * dYw

    # EDO 3: variação da temperatura do gás
    # Dois efeitos somados: convecção (diferença de temperatura) +
    # calor carregado pelo vapor transferido
    dTG_dz = (hG_aH * (TL - TG) + kyam * dYw * CP_W_GAS * (TL - TG)) / (G_B * Cp_h)

    # EDO 4: variação da temperatura do líquido
    # Dois efeitos: convecção + calor latente de vaporização (DH_VAP)
    # DH_VAP é grande (~2.4 MJ/kg) — evaporar água consome muita energia
    dTL_dz = (hG_aH * (TL - TG) + kyam * dYw * DH_VAP) / (L * CP_W_LIQ)

    # Retorna as 4 derivadas — o SciPy usa isso para avançar um passo em z
    return [dYw_dz, dL_dz, dTG_dz, dTL_dz]


def solve_tower(kyam, TL_in, TG_in, Yw_in=YW_IN, L_in=L_IN,
                n_eval=200, return_profiles=False):
    """
    Resolve o sistema de 4 EDOs para uma torre contracorrente.

    O desafio aqui é que a torre é CONTRACORRENTE:
    - O gás entra embaixo (z=0): conhecemos TG_in e Yw_in
    - O líquido entra em cima (z=Z_T): conhecemos TL_in

    Para integrar de z=0 até z=Z_T, precisamos saber TL em z=0
    (temperatura do líquido saindo) — mas não sabemos!

    Solução: Shooting Method (método do tiro).
    Chutamos TL em z=0, integramos, verificamos se TL chegou
    ao valor correto em z=Z_T. Se não, ajustamos o chute.
    Repetimos até encontrar o valor certo.

    É como ajustar o ângulo de um canhão: atira, vê onde caiu,
    corrige o ângulo, atira de novo — até acertar o alvo.
    """

    def _shoot(TL_base):
        """
        Faz um "tiro": integra as EDOs com um chute de TL_base em z=0
        e retorna o valor de TL que chegou no topo (z=Z_T).
        Se a integração falhar, retorna None.
        """
        # Monta o estado inicial com o chute de temperatura do líquido
        y0 = [Yw_in, L_in, TG_in, TL_base]

        try:
            # solve_ivp integra as EDOs de z=0 até z=Z_T
            # lambda z, s: converte a chamada para o formato que solve_ivp espera
            # rtol, atol: tolerâncias de precisão (1e-8 é bem exigente)
            # max_step: passo máximo — evita que o integrador "pule" detalhes
            sol = solve_ivp(
                lambda z, s: odes(z, s, kyam),
                [0, Z_T], y0,
                method='RK45',
                rtol=1e-8, atol=1e-10,
                max_step=Z_T / 50
            )
            # sol.y[3, -1]: variável índice 3 (TL), último ponto (-1) = topo da torre
            return sol.y[3, -1] if sol.success else None
        except Exception:
            # Se explodir numericamente, retorna None para o método do tiro tratar
            return None

    # ── Busca binária para encontrar o TL correto em z=0 ─────────
    # O intervalo de busca: TL deve estar entre TG_in (mínimo físico)
    # e TL_in (máximo — o líquido não pode sair mais quente do que entra)
    TL_lo = TG_in + 0.1   # limite inferior do chute
    TL_hi = TL_in - 0.1   # limite superior do chute

    for _ in range(80):   # no máximo 80 iterações (mais que suficiente)

        # Testa o ponto do meio do intervalo atual
        TL_mid = (TL_lo + TL_hi) / 2.0
        TL_top = _shoot(TL_mid)   # integra com esse chute e vê onde TL chega

        if TL_top is None:
            # A integração falhou com esse chute — diminui o intervalo
            # pelo lado superior (chute estava alto demais)
            TL_hi = TL_mid
            continue

        # Convergiu: o TL chegou no topo com erro menor que 0.0001 K
        if abs(TL_top - TL_in) < 1e-4:
            break

        # TL chegou no topo abaixo do esperado → chute estava baixo
        # Precisamos de um TL_base maior → sobe o limite inferior
        if TL_top < TL_in:
            TL_lo = TL_mid
        else:
            # TL chegou acima do esperado → chute estava alto → baixa o teto
            TL_hi = TL_mid

        # A cada iteração, o intervalo cai pela metade
        # Após 80 iterações: precisão de (intervalo_inicial) / 2^80 ≈ 0

    # ── Integração final com o TL_mid correto ────────────────────
    # Agora que sabemos o TL certo em z=0, integramos uma última vez
    # avaliando a solução em 200 pontos uniformes para ter perfis suaves

    z_eval = np.linspace(0, Z_T, n_eval)   # 200 posições de z=0 até z=Z_T

    y0 = [Yw_in, L_in, TG_in, TL_mid]     # condição inicial com o TL correto

    sol = solve_ivp(
        lambda z, s: odes(z, s, kyam),
        [0, Z_T], y0,
        method='RK45',
        t_eval=z_eval,          # avalia exatamente nesses 200 pontos
        rtol=1e-8, atol=1e-10,
        max_step=Z_T / 50
    )

    # ── Monta o resultado ─────────────────────────────────────────
    # sol.y tem forma (4, 200): 4 variáveis × 200 pontos em z
    result = {
        'TL_out': sol.y[3, 0],    # TL no ponto z=0: saída do líquido (índice 0)
        'TG_out': sol.y[2, -1],   # TG no ponto z=Z_T: saída do gás (índice -1)
    }

    # Se quiser os perfis completos (para plotar), inclui tudo
    # Se não, retorna só as temperaturas de saída (para gerar o CSV de treino)
    if return_profiles:
        result['z']  = sol.t      # as 200 posições z
        result['Yw'] = sol.y[0]   # perfil de umidade ao longo da torre
        result['L']  = sol.y[1]   # perfil de vazão de líquido
        result['TG'] = sol.y[2]   # perfil de temperatura do gás
        result['TL'] = sol.y[3]   # perfil de temperatura do líquido

    return result