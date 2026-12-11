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
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
        color: #0f172a !important;
    }
    .top-bar {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 22px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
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
    st.markdown("### ⚖️ Minutas TJMA")
    st.divider()
    st.markdown("#### Configuração")
    macroclasse = st.selectbox(
        "Macroclasse / Desfecho Alvo",
        MACROCLASSES,
        help="Filtra os precedentes no banco vetorial e direciona a fundamentação e o dispositivo.",
    )
    limpar_texto = st.toggle(
        "Preparar texto automaticamente",
        value=True,
        help="Remove quebras de linha excessivas e caracteres nulos antes da busca semântica.",
    )
    st.divider()
    st.caption(
        "Processamento local em rede isolada • BumbaLM-4B + Qwen2.5-7B. "
        "Revise integralmente a minuta antes de assinar no PJe (Res. CNJ nº 332/2020)."
    )

# --- CABEÇALHO INSTITUCIONAL ---
# Se você copiou os arquivos uema.png e tjma.png para assets/, pode exibi-los com st.image()
logo_uema = carregar_imagem_base64("assets/logo_uema.png")
logo_tjma = carregar_imagem_base64("assets/logo_tjma.png")

if logo_uema and logo_tjma:
    bloco_logos = (
        f'<div style="display:flex;align-items:center;gap:14px;">'
        f'<img src="{logo_uema}" alt="UEMA" style="height:58px;object-fit:contain;">'
        f'<span style="border-left:1px solid #cbd5e1;height:30px;"></span>'
        f'<img src="{logo_tjma}" alt="TJMA" style="height:58px;object-fit:contain;">'
        f'</div>'
    )
else:
    bloco_logos = (
        '<div>'
        '<strong style="color:#0b2545;font-size:16px;">UEMA</strong>'
        '<span style="color:#94a3b8;margin:0 8px;">|</span>'
        '<strong style="color:#0b2545;font-size:16px;">TJMA</strong>'
        '</div>'
    )

st.markdown(
    f'<div class="top-bar">{bloco_logos}'
    '<div style="text-align:right;">'
    '<div style="font-size:10px;letter-spacing:1px;color:#64748b;font-weight:700;">COOPERAÇÃO INSTITUCIONAL</div>'
    '<div style="font-size:13px;color:#1e293b;font-weight:600;">Inteligência artificial aplicada à elaboração de minutas judiciais</div>'
    '</div></div>'
    '<div class="hero-banner">'
    '<div class="hero-kicker">TRIBUNAL DE JUSTIÇA DO MARANHÃO</div>'
    '<div class="hero-title">Geração assistida de minutas judiciais</div>'
    '<p class="hero-sub">Recupere precedentes do acervo local com BumbaLM e redija minutas estruturadas (Art. 489 do CPC) mantendo o controle integral sob revisão humana.</p>'
    '</div>'
    '<div class="notice-box">'
    '<span class="local-badge">Processamento local</span>'
    'Insira as peças processuais abaixo. Revise a minuta proposta e verifique as notas de conferência antes de juntar ao PJe.'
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