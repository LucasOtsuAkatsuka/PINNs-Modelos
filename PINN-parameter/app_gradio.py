"""
app_gradio.py — Interface com 2 abas para PINN em 2 estágios.

Estágio 1: ProfileNet + kyam livre → convergência física
Estágio 2: KyamNet supervisionada → inferência instantânea
"""

import os
import torch
import numpy as np
import traceback
import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pinn_train import (
    train_pinn, predict_single, diagnose,
    save_models, load_models,
)
from config import Z_T, YW_IN, L_IN

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pinn_weights.pth')

_state = {
    'profile_net': None,
    'kyam_net': None,
}


# ══════════════════════════════════════════════════════════════════════════════
# ABA 1 — TREINAR
# ══════════════════════════════════════════════════════════════════════════════

def treinar(csv_file, epochs, n_colloc, progress=gr.Progress()):
    if csv_file is None:
        return "Erro: faça upload de um CSV.", None

    csv_path = csv_file.name if hasattr(csv_file, 'name') else str(csv_file)

    try:
        def prog_cb(epoch, total, loss, stage=1):
            if stage == 1:
                frac = 0.7 * epoch / total
                progress(frac, desc=f"Estágio 1 — Época {epoch}/{total} — loss={loss:.4f}")
            else:
                frac = 0.7 + 0.3 * epoch / total
                progress(frac, desc=f"Estágio 2 — Época {epoch}/{total} — MSE={loss:.6f}")

        profile_net, kyam_net, train_res, test_res, history = train_pinn(
            csv_path=csv_path,
            epochs=int(epochs),
            n_colloc=int(n_colloc),
            progress_callback=prog_cb,
        )

        _state['profile_net'] = profile_net
        _state['kyam_net'] = kyam_net
        save_models(profile_net, kyam_net, WEIGHTS_PATH)

        # Resumo
        has_true = 'kyam_true' in train_res[0]
        resumo = f"Treinamento concluído (2 estágios)!\n"
        resumo += f"Amostras treino: {len(train_res)} | teste: {len(test_res)}\n"
        resumo += f"Pesos salvos em: {WEIGHTS_PATH}\n\n"

        if has_true:
            # Erros do estágio 1 (kyam livre) — só treino
            if 'error_s1' in train_res[0]:
                s1_errs = [r['error_s1'] for r in train_res]
                s1_rel  = [r['error_s1']/r['kyam_true']*100 for r in train_res]
                resumo += "ESTÁGIO 1 (kyam livre, treino):\n"
                resumo += f"  Erro abs. médio: {np.mean(s1_errs):.4f}\n"
                resumo += f"  Erro rel. médio: {np.mean(s1_rel):.2f}%\n\n"

            # Erros do estágio 2 (KyamNet)
            train_errs = [r['error'] for r in train_res]
            test_errs  = [r['error'] for r in test_res]
            train_rel  = [r['error']/r['kyam_true']*100 for r in train_res]
            test_rel   = [r['error']/r['kyam_true']*100 for r in test_res]

            resumo += "ESTÁGIO 2 — KyamNet (treino):\n"
            resumo += f"  Erro abs. médio: {np.mean(train_errs):.4f}\n"
            resumo += f"  Erro rel. médio: {np.mean(train_rel):.2f}%\n\n"
            resumo += "ESTÁGIO 2 — KyamNet (teste):\n"
            resumo += f"  Erro abs. médio: {np.mean(test_errs):.4f}\n"
            resumo += f"  Erro rel. médio: {np.mean(test_rel):.2f}%\n"
            resumo += f"  Erro máximo:     {np.max(test_errs):.4f}\n"
        else:
            kp = [r['kyam_pred'] for r in train_res + test_res]
            resumo += f"kyam inferido: [{min(kp):.2f}, {max(kp):.2f}]\n"

        # ── Gráficos: 3 painéis ──
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Painel 1: Convergência do Estágio 1
        ax1 = axes[0]
        ax1.semilogy(history['loss'], color='#333', linewidth=1, label='Total')
        ax1.semilogy(history['phys'], color='#E24B4A', linewidth=0.8, alpha=0.6, label='Física')
        ax1.semilogy(history['bc'], color='#378ADD', linewidth=0.8, alpha=0.6, label='Dados')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Loss')
        ax1.set_title('Estágio 1 — Convergência')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Painel 2: Convergência do Estágio 2
        ax2 = axes[1]
        if 'loss_s2' in history:
            ax2.semilogy(history['loss_s2'], color='#5DCAA5', linewidth=1.5)
            ax2.set_xlabel('Época')
            ax2.set_ylabel('MSE')
            ax2.set_title('Estágio 2 — KyamNet (MSE)')
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'Sem dados do estágio 2',
                     ha='center', va='center', transform=ax2.transAxes)

        # Painel 3: Real vs Predito
        ax3 = axes[2]
        if has_true:
            kt_tr = [r['kyam_true'] for r in train_res]
            kp_tr = [r['kyam_pred'] for r in train_res]
            kt_te = [r['kyam_true'] for r in test_res]
            kp_te = [r['kyam_pred'] for r in test_res]

            ax3.scatter(kt_tr, kp_tr, c='#378ADD', s=30, alpha=0.6,
                        edgecolors='k', linewidths=0.3, label='Treino (KyamNet)')
            ax3.scatter(kt_te, kp_te, c='#E24B4A', s=50, alpha=0.8,
                        edgecolors='k', linewidths=0.5, label='Teste (KyamNet)')

            # Se tiver kyam do estágio 1, mostra também
            if 'kyam_s1' in train_res[0]:
                ks1 = [r['kyam_s1'] for r in train_res]
                ax3.scatter(kt_tr, ks1, c='#EF9F27', s=20, alpha=0.4,
                            marker='x', linewidths=1, label='Treino (kyam livre)')

            all_v = kt_tr + kt_te + kp_tr + kp_te
            lims = [min(all_v)-0.5, max(all_v)+0.5]
            ax3.plot(lims, lims, 'k--', alpha=0.3)
            ax3.set_xlim(lims)
            ax3.set_ylim(lims)
            ax3.set_xlabel('kyam real')
            ax3.set_ylabel('kyam predito')
            ax3.set_title('Real vs Predito')
            ax3.legend(fontsize=8)
            ax3.set_aspect('equal')
        else:
            ax3.text(0.5, 0.5, 'CSV sem kyam_true',
                     ha='center', va='center', transform=ax3.transAxes)
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()

        return resumo, fig

    except Exception as e:
        erro = f"ERRO no treinamento:\n\n{str(e)}\n\n{traceback.format_exc()}"
        return erro, None


# ══════════════════════════════════════════════════════════════════════════════
# ABA 2 — PREVER
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_models():
    if _state['profile_net'] is not None:
        return True
    if os.path.exists(WEIGHTS_PATH):
        try:
            p, k = load_models(WEIGHTS_PATH)
            _state['profile_net'] = p
            _state['kyam_net'] = k
            return True
        except Exception:
            return False
    return False


def prever(TL_in, TG_out, TG_in, TL_out, Yw_in, L_in):
    if not _ensure_models():
        return "Erro: treine na Aba 1 primeiro.", "", None

    if TG_in >= TL_in:
        return "Erro: TG_in deve ser < TL_in.", "", None

    try:
        kyam, profiles = predict_single(
            _state['profile_net'], _state['kyam_net'],
            TL_in, TG_out, TG_in, TL_out,
            Yw_in=Yw_in, L_in=L_in,
        )

        status, _ = diagnose(kyam)

        resultado = f"kyam inferido: {kyam:.3f} kg/m³·s\n"
        resultado += f"Diagnóstico:   {status}\n\n"
        resultado += f"S1 — Água entrada (TL_in):  {TL_in:.1f} K ({TL_in-273.15:.1f} °C)\n"
        resultado += f"S2 — Ar saída    (TG_out):  {TG_out:.1f} K ({TG_out-273.15:.1f} °C)\n"
        resultado += f"S3 — Ar entrada  (TG_in):   {TG_in:.1f} K ({TG_in-273.15:.1f} °C)\n"
        resultado += f"S4 — Água saída  (TL_out):  {TL_out:.1f} K ({TL_out-273.15:.1f} °C)\n\n"

        rng = TL_in - TL_out
        app = TL_out - TG_in
        resultado += f"Range:      {rng:.1f} K\n"
        resultado += f"Approach:   {app:.1f} K\n"
        if rng + app > 0:
            resultado += f"Eficiência: {rng/(rng+app)*100:.1f}%\n"

        diag = f"{status} (kyam={kyam:.3f})"

        fig, ax = plt.subplots(figsize=(8, 6))
        z = profiles['z']
        ax.plot(profiles['TL']-273.15, z, '-', color='#E24B4A', linewidth=2.5, label='Água $T_L(z)$')
        ax.plot(profiles['TG']-273.15, z, '-', color='#378ADD', linewidth=2.5, label='Ar $T_G(z)$')

        ax.plot(TL_in-273.15, Z_T, 'v', color='#E24B4A', ms=12, mec='k', mew=0.8,
                label=f'S1: TL_in={TL_in-273.15:.1f}°C', zorder=5)
        ax.plot(TG_out-273.15, Z_T, '^', color='#378ADD', ms=12, mec='k', mew=0.8,
                label=f'S2: TG_out={TG_out-273.15:.1f}°C', zorder=5)
        ax.plot(TG_in-273.15, 0, '^', color='#85B7EB', ms=12, mec='k', mew=0.8,
                label=f'S3: TG_in={TG_in-273.15:.1f}°C', zorder=5)
        ax.plot(TL_out-273.15, 0, 'v', color='#993C1D', ms=12, mec='k', mew=0.8,
                label=f'S4: TL_out={TL_out-273.15:.1f}°C', zorder=5)

        ax.axhspan(0, 0.3, alpha=0.05, color='#378ADD')
        ax.axhspan(0.3, 1.5, alpha=0.05, color='#5DCAA5')
        ax.axhspan(1.5, Z_T, alpha=0.05, color='#EF9F27')
        ax.set_xlabel('Temperatura (°C)')
        ax.set_ylabel('Altura z (m)')
        ax.set_title(f'Perfis — kyam={kyam:.3f} — {status}')
        ax.legend(fontsize=9, loc='center left', bbox_to_anchor=(1.01, 0.5))
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        return resultado, diag, fig

    except Exception as e:
        return f"ERRO: {str(e)}\n\n{traceback.format_exc()}", "", None


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

with gr.Blocks(title="PINN — Torre de Resfriamento", theme=gr.themes.Soft()) as demo:

    gr.Markdown("# PINN 2 estágios — Torre de resfriamento")
    gr.Markdown("**Estágio 1:** ProfileNet + kyam livre por amostra  |  "
                "**Estágio 2:** KyamNet supervisionada para inferência instantânea")

    with gr.Tab("1. Treinar PINN"):
        gr.Markdown("### Carregue o CSV → treina em 2 estágios → pesos salvos automaticamente")
        with gr.Row():
            with gr.Column():
                csv_upload = gr.File(label="Upload CSV", file_types=['.csv'])
                epochs_sl = gr.Slider(500, 5000, value=1500, step=100,
                                       label="Épocas (Estágio 1)")
                colloc_sl = gr.Slider(30, 200, value=50, step=10,
                                       label="Pontos de colocação")
                btn_treinar = gr.Button("Treinar e salvar pesos", variant="primary")
            with gr.Column():
                resumo_txt = gr.Textbox(label="Resultado", lines=20, interactive=False)
        plot_train = gr.Plot(label="Convergência e validação")
        btn_treinar.click(fn=treinar, inputs=[csv_upload, epochs_sl, colloc_sl],
                          outputs=[resumo_txt, plot_train])

    with gr.Tab("2. Prever / Diagnosticar"):
        gr.Markdown("### Insira as leituras dos 4 sensores → KyamNet infere kyam instantaneamente")
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Topo da torre (z = Z_T):**")
                tl_in_sl = gr.Slider(295, 320, value=307, step=0.1,
                                      label="S1 — TL_in: Água entrando (K)")
                tg_out_sl = gr.Slider(280, 310, value=296, step=0.1,
                                       label="S2 — TG_out: Ar saindo (K)")
                gr.Markdown("**Base da torre (z = 0):**")
                tg_in_sl = gr.Slider(275, 300, value=286, step=0.1,
                                      label="S3 — TG_in: Ar entrando (K)")
                tl_out_sl = gr.Slider(280, 310, value=295, step=0.1,
                                       label="S4 — TL_out: Água saindo (K)")
                gr.Markdown("**Condições operacionais:**")
                yw_in_sl = gr.Slider(0.005, 0.020, value=YW_IN, step=0.001,
                                      label="Yw_in: Umidade do ar na entrada")
                l_in_sl = gr.Slider(4.0, 8.0, value=L_IN, step=0.1,
                                     label="L_in: Vazão de água (kg/m²·s)")
                btn_prever = gr.Button("Prever", variant="primary")
            with gr.Column():
                resultado_txt = gr.Textbox(label="Resultado", lines=14, interactive=False)
                diag_txt = gr.Textbox(label="Diagnóstico", interactive=False)
        plot_perfis = gr.Plot(label="Perfis de temperatura")
        btn_prever.click(fn=prever, inputs=[tl_in_sl, tg_out_sl, tg_in_sl, tl_out_sl,
                                                yw_in_sl, l_in_sl],
                         outputs=[resultado_txt, diag_txt, plot_perfis])

if __name__ == '__main__':
    demo.launch(share=False)
