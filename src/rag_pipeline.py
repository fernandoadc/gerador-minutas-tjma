import os
import re
import time
from collections import defaultdict

import chromadb
import numpy as np
import requests
import torch
from sentence_transformers import SentenceTransformer

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "sentencas_consignado_bumbalm")
MODELO_LLM = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
K_DOCUMENTOS_RELEVANTES = 3
USAR_ROTEAMENTO_AUTONOMO = False

MACROCLASSES_VALIDAS = [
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


def load_resources() -> dict:
    device = os.environ.get("EMBEDDING_DEVICE", "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.bfloat16

    modelo_emb = SentenceTransformer(
        "fabricioalmeida/BumbaLM-Embedding-4B-v0.1",
        device=device,
        model_kwargs={"torch_dtype": dtype},
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    colecao = client.get_collection(name=COLLECTION_NAME)
    return {"modelo_emb": modelo_emb, "colecao": colecao}


def fatiar_inteiro_teor(texto: str, tamanho_chunk: int = 1200, overlap: int = 200) -> list[str]:
    texto_limpo = texto.strip()
    if not texto_limpo:
        return [""]
    if len(texto_limpo) <= tamanho_chunk:
        return [texto_limpo]

    chunks = []
    inicio = 0
    passo = max(1, tamanho_chunk - overlap)
    while inicio < len(texto_limpo):
        fim = inicio + tamanho_chunk
        chunks.append(texto_limpo[inicio:fim])
        if fim >= len(texto_limpo):
            break
        inicio += passo
    return chunks


def buscar_rag_com_chunking(
    texto_inteiro_teor: str,
    proc_id: str,
    macroclasse_alvo: str | None,
    modelo_embeddings: SentenceTransformer,
    colecao_chroma,
    k_relevantes: int = K_DOCUMENTOS_RELEVANTES,
    usar_roteamento_autonomo: bool = USAR_ROTEAMENTO_AUTONOMO,
) -> tuple[list[str], str]:
    chunks_entrada = fatiar_inteiro_teor(texto_inteiro_teor)

    vetores_chunks = (
        modelo_embeddings.encode(
            chunks_entrada, batch_size=8, show_progress_bar=False, convert_to_numpy=True
        )
        .astype(np.float32)
        .tolist()
    )

    # Executa busca global apenas se o roteamento autônomo estiver ativo ou sem macroclasse definida
    if usar_roteamento_autonomo or not macroclasse_alvo:
        res_global = colecao_chroma.query(
            query_embeddings=vetores_chunks,
            n_results=5,
            where={"numero_processo": {"$ne": proc_id}},
        )
        votos = defaultdict(float)
        for lista_metas, lista_dists in zip(res_global["metadatas"], res_global["distances"]):
            for meta, dist in zip(lista_metas, lista_dists):
                votos[meta["macroclasse"]] += max(0.0, 1.0 - dist)

        macro_inferida = (
            max(votos.items(), key=lambda x: x[1])[0]
            if votos
            else (macroclasse_alvo or MACROCLASSES_VALIDAS[0])
        )
        classe_filtro = macro_inferida
    else:
        macro_inferida = macroclasse_alvo
        classe_filtro = macroclasse_alvo

    res_filtrada = colecao_chroma.query(
        query_embeddings=vetores_chunks,
        n_results=k_relevantes,
        where={"$and": [{"macroclasse": classe_filtro}, {"numero_processo": {"$ne": proc_id}}]},
    )

    melhores_por_id = {}
    for lista_ids, lista_docs, lista_dists in zip(
        res_filtrada["ids"], res_filtrada["documents"], res_filtrada["distances"]
    ):
        for cid, doc, dist in zip(lista_ids, lista_docs, lista_dists):
            if cid not in melhores_por_id or dist < melhores_por_id[cid][0]:
                melhores_por_id[cid] = (dist, doc)

    top_k_docs = [
        doc for _, doc in sorted(melhores_por_id.values(), key=lambda x: x[0])[:k_relevantes]
    ]
    return top_k_docs, macro_inferida


def preparar_contexto_rag_limpo(chunks_rag: list[str]) -> str:
    mapa_substituicoes = {
        r"\[NOME_REQUERENTE\]": "(nome da parte autora constante nos autos)",
        r"\[NOME_REQUERIDO\]": "(nome da parte ré constante nos autos)",
        r"\[NOME_PARTICIPANTE\]": "(nome do advogado/juiz)",
        r"\[VALOR_MONETARIO\]": "(valor em reais constante nos autos)",
        r"\[NUM_IDENTIFICACAO\]": "(número do documento/ID)",
        r"\[LOCALIZACAO\]": "(comarca/endereço)",
        r"\[ORGANIZACAO\]": "(órgão julgador)",
        r"\[DATA[^\]]*\]": "(data constante nos autos)",
    }
    textos_limpos = []
    for i, trecho in enumerate(chunks_rag, 1):
        t = trecho
        for padrao, substituto in mapa_substituicoes.items():
            t = re.sub(padrao, substituto, t, flags=re.IGNORECASE)
        textos_limpos.append(f"--- Padrão Redacional {i} ---\n{t.strip()}")
    return "\n\n".join(textos_limpos)


def montar_prompt_final_v2(macroclasse: str, chunks_rag: list[str], texto_autos: str) -> str:
    contexto_formatado = preparar_contexto_rag_limpo(chunks_rag)

    return f"""Você atuará como um Juiz de Direito do Tribunal de Justiça do Estado do Maranhão (TJMA), redigindo uma minuta de sentença cível completa, fundamentada e pronta para assinatura. Sua linguagem deve ser técnica, impessoal, erudita e estritamente aderente à norma culta, redigida em prosa jurídica contínua (sem listas numeradas ou tópicos no corpo da sentença).

# REGRAS JURÍDICAS E DE CONTROLE DE ALUCINAÇÃO
1. **Rigor Dogmático e Legislação Vigente:**
   - Utilize exclusivamente normas vigentes (CPC/2015 — Lei nº 13.105/2015, CDC — Lei nº 8.078/1990, Código Civil e Lei nº 9.099/1995), os dispositivos legais pertinentes citados em `# AUTOS DO PROCESSO` e as teses jurídicas dos `# PADRÕES REDACIONAIS DO TJMA`.
   - É proibido citar leis revogadas (como CPC/1973) ou números de Súmulas, Temas Repetitivos e IRDRs que não estejam literalmente escritos em `# PADRÕES REDACIONAIS DO TJMA` ou `# AUTOS DO PROCESSO`.
   - Em ações de empréstimo consignado (CDC), o ônus de comprovar a regularidade da contratação e a disponibilidade do crédito pertence à instituição financeira (art. 373, II, do CPC/2015 e art. 14 do CDC). A improcedência ocorre quando o banco comprova o negócio e o recebimento do valor; a litigância de má-fé (arts. 80, II, e 81 do CPC/2015) decorre exclusivamente da alteração intencional da verdade dos fatos comprovada nos autos.
2. **Aderência Estrita à Macroclasse (`{macroclasse}`):**
   - A fundamentação e o dispositivo devem conduzir obrigatoriamente ao desfecho da categoria acima.
   - Se houver condenação por litigância de má-fé, demonstre o dolo processual com base nas provas dos autos, fixe percentual específico de multa (ex.: 2% ou 5% sobre o valor atualizado da causa, conforme art. 81 do CPC/2015) e esclareça que a gratuidade de justiça não afasta a obrigação de pagar a multa (art. 98, § 4º, do CPC/2015).
3. **Estrutura Forense Obrigatória (Art. 489 do CPC — em prosa jurídica contínua):**
   Organize a minuta exatamente nas três seções abaixo, usando apenas os títulos em negrito e caixa alta (NÃO use símbolos # de Markdown):
- **RELATÓRIO**: síntese objetiva da inicial (incluindo pedidos, valor da causa e justiça gratuita), da contestação, da réplica e das provas documentais.
- **FUNDAMENTAÇÃO**: desenvolvimento jurídico aprofundado em pelo menos 3 parágrafos contínuos, articulando a premissa fática (com base estrita em `# AUTOS DO PROCESSO`) e as normas aplicáveis ao caso.
- **DISPOSITIVO**: contendo explicitamente a fórmula decisória com concordância gramatical correta ("Ante o exposto, JULGO IMPROCEDENTES os pedidos formulados na inicial..." ou fórmula equivalente da macroclasse), o dispositivo legal do julgamento (ex.: **art. 487, I, do CPC/2015** para improcedência de mérito), eventual condenação específica em multa por litigância de má-fé (arts. 80, II, e 81 do CPC/2015), a condenação em custas processuais e honorários advocatícios fixados em percentual concreto (10% a 20% sobre o valor atualizado da causa, art. 85, § 2º, do CPC/2015), a deliberação sobre a justiça gratuita se requerida nos autos (art. 98, §§ 3º e 4º, do CPC/2015), sem expedir ofícios administrativos impertinentes (como ao BACEN), encerrando exatamente com: "Publique-se. Registre-se. Intimem-se."
4. **Isolamento Fático e Proibição de Colchetes:**
   - Utilize `# PADRÕES REDACIONAIS DO TJMA` apenas como inspiração silenciosa de estilo, estrutura e tese; JAMAIS mencione as expressões "Padrão Redacional", "Exemplo de Referência" ou "sentença de referência" no texto da minuta, nem importe fatos, nomes ou contratos deles.
   - Extraia os dados reais de `# AUTOS DO PROCESSO` e JAMAIS utilize etiquetas entre colchetes como [Data da Sentença] ou [NOME_REQUERENTE].
5. **Sem Cabeçalho ou Assinatura:** Não inclua cabeçalho do tribunal no topo nem comarca, data ou assinatura do juiz ao final.
6. **Auditoria Pós-Decisão:** Após "Publique-se. Registre-se. Intimem-se.", insira exatamente `=== NOTAS DE CONFERÊNCIA ===` e liste de 3 a 5 pontos críticos de revisão humana.

# PADRÕES REDACIONAIS DO TJMA (MACROCLASSE: {macroclasse})
{contexto_formatado}

# AUTOS DO PROCESSO (PEÇAS PROCESSUAIS — INTEIRO TEOR):
{texto_autos}

Redija agora a minuta iniciando diretamente por **RELATÓRIO**:"""


def pos_processar_saida_qwen(resposta_bruta: str) -> tuple[str, str]:
    texto = resposta_bruta.strip()

    partes = re.split(
        r"={2,}\s*NOTAS DE CONFER[ÊE]NCIA\s*={2,}|NOTAS DE CONFER[ÊE]NCIA\s*:",
        texto,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    minuta = partes[0].strip()
    notas = partes[1].strip() if len(partes) > 1 else ""

    minuta = re.sub(
        r"(?m)^#*\s*\**\s*RELAT[ÓO]RIO\s*\**\s*:?$",
        "**RELATÓRIO**",
        minuta,
        flags=re.IGNORECASE,
    )
    minuta = re.sub(
        r"(?m)^#*\s*\**\s*(?:FUNDAMENTA[ÇC][ÃA]O|FUNDAMENTO)\s*\**\s*:?$",
        "**FUNDAMENTAÇÃO**",
        minuta,
        flags=re.IGNORECASE,
    )
    minuta = re.sub(
        r"(?m)^#*\s*\**\s*DISPOSITIVO\s*\**\s*:?$",
        "**DISPOSITIVO**",
        minuta,
        flags=re.IGNORECASE,
    )

    minuta = re.sub(
        r"\n+(?:Maranh[ãa]o|S[ãa]o Lu[íi]s|Caxias|Imperatriz|\[LOCALIZACAO\]).*?(?:JUIZ DE DIREITO|VARA C[ÍI]VEL|\[DATA[^\]]*\]).*$",
        "",
        minuta,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    placeholders_residuais = re.findall(r"\[[A-Z0-9_ÁÉÍÓÚÂÊÔÃÕÇ\s]{3,}\]", minuta)
    if placeholders_residuais:
        minuta = re.sub(
            r"\[[A-Z0-9_ÁÉÍÓÚÂÊÔÃÕÇ\s]{3,}\]",
            "[DADO A CONFERIR NOS AUTOS]",
            minuta,
        )
        itens_unicos = ", ".join(sorted(set(placeholders_residuais)))
        alerta = f"ATENÇÃO AUTOMÁTICA: Verificar dado(s) não localizado(s) ({itens_unicos})."
        notas = f"1. {alerta}\n{notas}" if notas else f"1. {alerta}"

    if not notas:
        notas = "1. Conferir qualificação completa das partes, valores monetários e documentos comprobatórios nos autos antes da assinatura."

    return minuta, notas


def gerar_minuta_assistida(texto_autos: str, macroclasse: str, resources: dict) -> dict:
    t0 = time.time()

    chunks, _ = buscar_rag_com_chunking(
        texto_inteiro_teor=texto_autos,
        proc_id="REQ_WEB",
        macroclasse_alvo=macroclasse,
        modelo_embeddings=resources["modelo_emb"],
        colecao_chroma=resources["colecao"],
    )

    prompt_v2 = montar_prompt_final_v2(macroclasse, chunks, texto_autos)

    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODELO_LLM,
            "prompt": prompt_v2,
            "stream": False,
            "options": {
                "temperature": 0.15,
                "num_ctx": 6144,
                "repeat_penalty": 1.1,
            },
        },
        timeout=300,
    )
    resp.raise_for_status()

    minuta, notas = pos_processar_saida_qwen(resp.json().get("response", ""))

    return {
        "macroclasse": macroclasse,
        "minuta": minuta,
        "notas_conferencia": notas,
        "tempo_geracao_s": round(time.time() - t0, 2),
    }
