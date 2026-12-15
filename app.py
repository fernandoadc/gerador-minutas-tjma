import os
import requests
import streamlit as st
import base64
from pathlib import Path

def carregar_imagem_base64(caminho: str) -> str:
    arquivo = Path(caminho)
    if not arquivo.exists():
        return ""
    encoded = base64.b64encode(arquivo.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

API_URL = os.environ.get("MINUTAS_API_URL", "http://localhost:8000")
API_KEY = os.environ.get("TJMA_API_KEY", "")

MACROCLASSES = [
    "Julgamento Parcialmente Procedente com Condenação",
    "Improcedência por Regularidade da Assinatura Digital",
    "Improcedência por ausência de abusividade contratual",
    "Improcedência por falta de prova da fraude",
    "Improcedência por Litigância de Má-Fé",
    "Extinção por Homologação de Acordo",
    "Homologação da desistência e extinção do processo",
    "Homologação de Cálculos e Extinção por Pagamento",
    "Extinção do processo sem resolução de mérito",
    "Extinção sem Mérito em Audiência",
    "Extinção por Complexidade da Causa",
    "Extinção por Indeferimento da Inicial",
    "Extinção por Incompetência Territorial",
    "Extinção do processo por incompetência judicial",
    "Extinção por litispendência ou coisa julgada",
    "Rejeição dos Embargos Declaratórios por Irrelevância",
]

st.set_page_config(
    page_title="Geração Assistida de Minutas — TJMA",
    page_icon="⚖️",
    layout="wide",
)

# --- ESTILO INSTITUCIONAL (TJMA / UEMA) ---
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #0b192c;
    }
    [data-testid="stSidebar"] * {
        color: #f1f5f9;
    }
    /* Garante fundo branco e texto escuro legível no selectbox da barra lateral (modo claro e escuro) */
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] span,
    [data-testid="stSidebar"] div[data-baseweb="select"] div,
    [data-testid="stSidebar"] div[data-baseweb="select"] input,
    [data-testid="stSidebar"] div[data-baseweb="select"] svg {
        color: #0f172a !important;
        fill: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }
    /* Lista suspensa das opções do selectbox */
    div[data-baseweb="popover"] ul[role="listbox"] li,
    div[data-baseweb="popover"] ul[role="listbox"] li * {
        color: #0f172a !important;
        background-color: #ffffff !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"] li:hover {
        background-color: #e2e8f0 !important;
    }
    /* Cabeçalho institucional centralizado */
    .top-bar {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 22px 28px;
        margin-bottom: 16px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        gap: 14px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0b2545 0%, #13315c 100%);
        color: #ffffff;
        padding: 26px 28px;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    .hero-kicker {
        font-size: 11px;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #cbd5e1;
        margin-bottom: 6px;
    }
    .hero-title {
        font-size: 26px;
        font-weight: 700;
        margin: 0 0 8px 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 14px;
        color: #e2e8f0;
        margin: 0;
    }
    .local-badge {
        background-color: #dcfce7;
        color: #166534;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 12px;
        margin-right: 6px;
    }
    .notice-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #0b2545;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 18px;
        font-size: 14px;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- BARRA LATERAL ---
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0;">
            <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"
                 fill="none" stroke="#f1f5f9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>
                <path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>
                <path d="M7 21h10"/>
                <path d="M12 3v18"/>
                <path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>
            </svg>
            <span style="font-size:21px;font-weight:700;color:#f1f5f9;letter-spacing:0.3px;">Minutas TJMA</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("#### Configuração")
    macroclasse = st.selectbox(
        "Macroclasse / Desfecho Alvo *",
        MACROCLASSES,
        index=None,
        placeholder="Selecione o desfecho alvo...",
        help="Obrigatório: filtra os precedentes no banco vetorial e direciona a fundamentação e o dispositivo.",
    )
    limpar_texto = st.toggle(
        "Preparar texto automaticamente",
        value=True,
        help="Remove quebras de linha excessivas e caracteres nulos antes da busca semântica.",
    )
    st.divider()
    st.caption(
        "Processamento local • BumbaLM-4B + Qwen2.5-7B. "
        "Revise integralmente a minuta antes de prosseguir."
    )

# --- CABEÇALHO INSTITUCIONAL ---
logo_uema = carregar_imagem_base64("assets/logo_uema.png")
logo_tjma = carregar_imagem_base64("assets/logo_tjma.png")

if logo_uema and logo_tjma:
    bloco_logos = (
        f'<div style="display:flex;align-items:center;justify-content:center;gap:22px;">'
        f'<img src="{logo_uema}" alt="UEMA" style="height:76px;object-fit:contain;">'
        f'<span style="border-left:1.5px solid #cbd5e1;height:44px;"></span>'
        f'<img src="{logo_tjma}" alt="TJMA" style="height:76px;object-fit:contain;">'
        f'</div>'
    )
else:
    bloco_logos = (
        '<div style="display:flex;align-items:center;justify-content:center;gap:14px;">'
        '<strong style="color:#0b2545;font-size:22px;">UEMA</strong>'
        '<span style="color:#94a3b8;font-size:20px;">|</span>'
        '<strong style="color:#0b2545;font-size:22px;">TJMA</strong>'
        '</div>'
    )

st.markdown(
    f'<div class="top-bar">{bloco_logos}'
    '<div style="text-align:center;">'
    '<div style="font-size:13px;letter-spacing:1.6px;color:#475569;font-weight:700;text-transform:uppercase;">COOPERAÇÃO INSTITUCIONAL</div>'
    '<div style="font-size:18px;color:#0b2545;font-weight:700;margin-top:4px;">Inteligência artificial aplicada à elaboração de minutas judiciais</div>'
    '</div></div>'
    '<div class="hero-banner">'
    '<div class="hero-kicker">TRIBUNAL DE JUSTIÇA DO MARANHÃO</div>'
    '<div class="hero-title">Geração assistida de minutas judiciais</div>'
    '<p class="hero-sub">Recupere precedentes do acervo local com BumbaLM e redija minutas estruturadas mantendo o controle integral sob revisão humana.</p>'
    '</div>'
    '<div class="notice-box">'
    '<span class="local-badge">Processamento local</span>'
    'Insira as peças processuais abaixo. Revise a minuta proposta e verifique as notas de conferência antes de prosseguir.'
    '</div>',
    unsafe_allow_html=True,
)

# --- CONTROLES DE ENTRADA ---
col_titulo, col_limpar = st.columns([5, 1])
with col_titulo:
    st.subheader("Documento de entrada")
with col_limpar:
    if st.button("Limpar", use_container_width=True):
        st.session_state["texto_autos_input"] = ""
        st.session_state.pop("resultado_minuta", None)
        st.rerun()

aba_texto, aba_pdf, aba_txt = st.tabs(["Colar texto", "Enviar PDF", "Enviar TXT"])

with aba_texto:
    texto_entrada = st.text_area(
        "Conteúdo da petição inicial, contestação ou despacho:",
        key="texto_autos_input",
        height=230,
        placeholder="Cole aqui o inteiro teor das peças processuais...",
        label_visibility="collapsed",
    )

with aba_pdf:
    arquivo_pdf = st.file_uploader(
        "Selecione o arquivo PDF dos autos (com camada de texto pesquisável)",
        type=["pdf"],
    )

with aba_txt:
    arquivo_txt = st.file_uploader(
        "Selecione o arquivo TXT dos autos",
        type=["txt"],
    )

if st.button("Gerar minuta de sentença", type="primary"):
    if not macroclasse:
        st.warning("Selecione uma Macroclasse / Desfecho Alvo na barra lateral esquerda antes de gerar a minuta.")
        st.stop()

    if not API_KEY:
        st.error("Variável de ambiente TJMA_API_KEY não configurada no ambiente do Streamlit.")
        st.stop()

    headers = {"X-API-Key": API_KEY}
    arquivo_selecionado = arquivo_pdf or arquivo_txt

    with st.spinner("Consultando banco vetorial (BumbaLM) e redigindo minuta no Qwen2.5-7B..."):
        try:
            if arquivo_selecionado is not None:
                mime = "application/pdf" if arquivo_selecionado.name.lower().endswith(".pdf") else "text/plain"
                resp = requests.post(
                    f"{API_URL}/v1/generate/file",
                    headers=headers,
                    files={"file": (arquivo_selecionado.name, arquivo_selecionado.getvalue(), mime)},
                    data={"macroclasse": macroclasse, "clean": str(limpar_texto).lower()},
                    timeout=300,
                )
            elif texto_entrada.strip():
                resp = requests.post(
                    f"{API_URL}/v1/generate",
                    headers=headers,
                    json={"text": texto_entrada, "macroclasse": macroclasse, "clean": limpar_texto},
                    timeout=300,
                )
            else:
                st.warning("Cole o texto dos autos ou envie um arquivo PDF/TXT antes de gerar.")
                st.stop()

            if resp.status_code != 200:
                detalhe = resp.json().get("detail", "Falha no processamento.")
                st.error(f"Erro ({resp.status_code}): {detalhe}")
            else:
                st.session_state["resultado_minuta"] = resp.json()

        except requests.RequestException as exc:
            st.error(f"Falha de comunicação com a API ({API_URL}): {exc}")

# --- EXIBIÇÃO DA MINUTA E NOTAS DE AUDITORIA ---
if "resultado_minuta" in st.session_state:
    dados = st.session_state["resultado_minuta"]
    st.divider()
    st.success(
        f"Minuta gerada em {dados['tempo_geracao_s']}s • Macroclasse: **{dados['macroclasse']}** • Revisão humana obrigatória"
    )

    col_minuta, col_notas = st.columns([2, 1])

    with col_minuta:
        st.markdown("### Minuta proposta (Padrão PJe)")
        minuta_editada = st.text_area(
            "Revise e ajuste o texto antes de copiar para o PJe:",
            value=dados["minuta"],
            height=480,
        )
        st.download_button(
            label="Baixar minuta (.txt)",
            data=minuta_editada.encode("utf-8"),
            file_name="minuta_sentenca_tjma.txt",
            mime="text/plain",
        )

    with col_notas:
        st.markdown("### Notas de conferência (CNJ 332/2020)")
        st.warning(dados["notas_conferencia"])
