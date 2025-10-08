# =========================
# Insight.AI — Explorador Inteligente de Dados
# app.py (dark theme + gemini-2.5-flash + Plot Rápido)
# =========================

# --- Imports base ---
import io
import os
import re
import contextlib

# --- Streamlit deve ser importado antes de qualquer uso de st.* ---
import streamlit as st

# ---------- CONFIGURAÇÃO INICIAL (DEVE SER A PRIMEIRA CHAMADA STREAMLIT) ----------
st.set_page_config(
    page_title="Insight.AI — Explorador Inteligente de Dados",
    page_icon="🧠",
    layout="wide"
)

# --- Estilo customizado (CSS interno) ---
st.markdown("""
    <style>
        /* Geral */
        .stApp { background-color: #0E1117; }
        header, footer { visibility: hidden; }

        /* Tipografia */
        h1, h2, h3, h4, h5, h6 { color: #E5E7EB; letter-spacing: .2px; }
        p, span, label, .stTextInput, .stMarkdown, .stMetric { color: #D1D5DB !important; }
        .stCaption { color: #A3A3A3 !important; }

        /* Links */
        a { color: #A78BFA !important; text-decoration: none; }
        a:hover { text-decoration: underline; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #1A1F2B !important;
            border-right: 1px solid rgba(255,255,255,0.06);
        }

        /* Containers e tabelas */
        .st-expander, .stAlert, .stDataFrame {
            background: #111827 !important;
            border: 1px solid rgba(255,255,255,0.06) !important;
            border-radius: 12px !important;
        }

        /* Métricas */
        .stMetric { background: #111827; border-radius: 12px; padding: .8rem; }
        .stMetric label { color: #A5B4FC !important; }

        /* Botões */
        button, .stButton>button {
            background: #8B5CF6 !important;
            color: #FFFFFF !important;
            border: 0 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.5rem 0.9rem !important;
        }
        button:hover, .stButton>button:hover {
            filter: brightness(1.06);
            transform: translateY(-0.5px);
        }

        /* Inputs */
        .stTextInput>div>div>input,
        .stSelectbox>div>div>div>div,
        .stFileUploader label div div {
            background: #0F172A !important;
            color: #E5E7EB !important;
            border: 1px solid rgba(255,255,255,0.08) !important;
            border-radius: 10px !important;
        }

        /* Chat bubbles */
        .stChatMessage.user { background: #0F172A; border-radius: 12px; padding: .75rem; }
        .stChatMessage.assistant { background: #111827; border-radius: 12px; padding: .75rem; }
    </style>
""", unsafe_allow_html=True)

# --- Demais imports (ok ficarem depois do set_page_config) ---
import pandas as pd
import matplotlib.pyplot as plt
plt.style.use("dark_background")  # tema escuro nos gráficos

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents import create_pandas_dataframe_agent


# ---------- CHAVE DA API ----------
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY", None)
if not GOOGLE_API_KEY:
    st.error("⚠️ Chave do Google Gemini não encontrada. Adicione em .streamlit/secrets.toml")
    st.stop()
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY


# ---------- SIDEBAR ----------
st.sidebar.title("📂 Importar Base de Dados")
uploaded = st.sidebar.file_uploader("Selecione um arquivo .csv", type=["csv"])

with st.sidebar.expander("💡 Exemplos de perguntas", expanded=False):
    st.markdown("""
- Quais são os tipos de dados e há valores ausentes?
- Mostre um **histograma** de `Amount`
- Qual a **média**, **mediana** e **desvio padrão** de `Amount`?
- Existe **correlação** entre `Amount` e `Time`?
- Há **outliers** nos dados?
- Quais são as **principais conclusões** sobre o dataset?
""")


# ---------- MEMÓRIA DA SESSÃO ----------
if "df" not in st.session_state:
    st.session_state.df = None
if "history" not in st.session_state:
    st.session_state.history = []
if "agent" not in st.session_state:
    st.session_state.agent = None


# ---------- FUNÇÕES AUXILIARES ----------
def build_agent(df: pd.DataFrame):
    """Cria o agente de análise usando LangChain + Gemini 2.5 Flash."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=False,
        handle_parsing_errors=True,
        allow_dangerous_code=True
    )
    return agent


def show_basic_overview(df: pd.DataFrame):
    """Mostra informações básicas sobre o dataset."""
    st.subheader("📊 Visão Geral dos Dados")
    st.write("Primeiras linhas do arquivo:")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Linhas", len(df))
    with col2:
        st.metric("Colunas", df.shape[1])
    with col3:
        st.metric("Valores ausentes", int(df.isna().sum().sum()))

    with st.expander("Detalhes estatísticos", expanded=False):
        st.write("**Tipos de dados:**")
        st.dataframe(pd.DataFrame(df.dtypes, columns=["dtype"]))
        st.write("**Estatísticas numéricas:**")
        st.dataframe(df.describe(include="number").T)
        try:
            st.write("**Estatísticas categóricas:**")
            st.dataframe(df.describe(include="object").T)
        except Exception:
            st.write("_Nenhuma coluna categórica detectada._")


def _prep_axes(ax, fig):
    """Aplica fundo e grid legíveis no tema escuro."""
    ax.set_facecolor("#0E1117")
    fig.patch.set_facecolor("#0E1117")
    ax.grid(True, alpha=0.15)


def try_plot_from_question(df: pd.DataFrame, question: str) -> bool:
    """Gera gráficos automáticos conforme palavras-chave (chat)."""
    q = question.lower()

    # Detecta nome da coluna citada
    col_name = None
    for col in df.columns:
        if col.lower() in q:
            col_name = col
            break

    def is_numeric(c): return pd.api.types.is_numeric_dtype(df[c])

    # Histograma
    if any(x in q for x in ["histograma", "distribuição", "distribuicao"]):
        if col_name and is_numeric(col_name):
            st.write(f"📈 Histograma de `{col_name}`")
            fig, ax = plt.subplots()
            _prep_axes(ax, fig)
            df[col_name].plot(kind="hist", bins=50, ax=ax)
            ax.set_xlabel(col_name, color="#E5E7EB")
            ax.set_ylabel("Frequência", color="#E5E7EB")
            st.pyplot(fig)
            return True

    # Barras
    if any(x in q for x in ["barras", "frequência", "frequencia", "contagem"]):
        if col_name:
            st.write(f"📊 Gráfico de barras de `{col_name}`")
            fig, ax = plt.subplots()
            _prep_axes(ax, fig)
            df[col_name].value_counts().head(20).plot(kind="bar", ax=ax)
            ax.set_xlabel(col_name, color="#E5E7EB")
            ax.set_ylabel("Contagem", color="#E5E7EB")
            st.pyplot(fig)
            return True

    # Dispersão
    if "dispers" in q or "scatter" in q:
        cols_mention = [c for c in df.columns if c.lower() in q]
        if len(cols_mention) >= 2 and all(is_numeric(c) for c in cols_mention[:2]):
            x_col, y_col = cols_mention[:2]
            st.write(f"🌌 Dispersão entre `{x_col}` e `{y_col}`")
            fig, ax = plt.subplots()
            _prep_axes(ax, fig)
            ax.scatter(df[x_col], df[y_col], s=6, alpha=0.5)
            ax.set_xlabel(x_col, color="#E5E7EB")
            ax.set_ylabel(y_col, color="#E5E7EB")
            st.pyplot(fig)
            return True

    # Boxplot (outliers)
    if "boxplot" in q or "outlier" in q or "outliers" in q:
        num_cols = [c for c in df.columns if is_numeric(c)]
        if num_cols:
            st.write("📦 Boxplot das principais variáveis numéricas")
            fig, ax = plt.subplots()
            _prep_axes(ax, fig)
            df[num_cols[:10]].plot(kind="box", ax=ax, vert=False)
            st.pyplot(fig)
            return True

    return False


def ask_agent(agent, question: str) -> str:
    """Encaminha a pergunta ao agente Gemini e captura a resposta (com tratamento de erro amigável)."""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            answer = agent.run(question)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "quota" in msg.lower():
                return ("❌ Limite da API atingido (429). Troque/renove a chave do Gemini em `.streamlit/secrets.toml` "
                        "ou aguarde alguns minutos e tente novamente.")
            return f"❌ Não consegui responder automaticamente. Erro: {e}"
    return str(answer)


# ---------- INTERFACE PRINCIPAL ----------
st.title("🧠 Insight.AI — Explorador Inteligente de Dados")
st.caption("Carregue um CSV, explore padrões e visualize insights com IA **Gemini 2.5 Flash**.")

if uploaded is not None:
    # Leitura do CSV com fallback de encoding
    try:
        df = pd.read_csv(uploaded)
    except UnicodeDecodeError:
        uploaded.seek(0)
        df = pd.read_csv(uploaded, encoding="latin1")

    st.session_state.df = df
    show_basic_overview(df)

    # --------- PLOT RÁPIDO (UI manual, sem LLM) ---------
    st.markdown("### 🎛️ Plot Rápido (sem IA)")
    cols = list(df.columns)
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        plot_type = st.selectbox("Tipo de gráfico", ["Histograma", "Barras", "Dispersão", "Boxplot"])
    with c2:
        x_col = st.selectbox("Coluna X", options=cols, index=(cols.index("Amount") if "Amount" in cols else 0))
    with c3:
        y_col = st.selectbox("Coluna Y (para Dispersão)", options=num_cols, index=(num_cols.index("Time") if "Time" in num_cols else 0)) if num_cols else None

    if st.button("Gerar gráfico"):
        fig, ax = plt.subplots()
        _prep_axes(ax, fig)

        if plot_type == "Histograma":
            if pd.api.types.is_numeric_dtype(df[x_col]):
                df[x_col].plot(kind="hist", bins=50, ax=ax)
                ax.set_xlabel(x_col, color="#E5E7EB"); ax.set_ylabel("Frequência", color="#E5E7EB")
                st.pyplot(fig)
            else:
                st.warning(f"A coluna `{x_col}` não é numérica.")
        elif plot_type == "Barras":
            df[x_col].value_counts().head(30).plot(kind="bar", ax=ax)
            ax.set_xlabel(x_col, color="#E5E7EB"); ax.set_ylabel("Contagem", color="#E5E7EB")
            st.pyplot(fig)
        elif plot_type == "Dispersão":
            if y_col and pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col]):
                ax.scatter(df[x_col], df[y_col], s=6, alpha=0.5)
                ax.set_xlabel(x_col, color="#E5E7EB"); ax.set_ylabel(y_col, color="#E5E7EB")
                st.pyplot(fig)
            else:
                st.warning("Para dispersão, selecione colunas numéricas em X e Y.")
        elif plot_type == "Boxplot":
            targets = num_cols[:10]
            if targets:
                df[targets].plot(kind="box", ax=ax, vert=False)
                st.pyplot(fig)
            else:
                st.warning("Não há colunas numéricas suficientes para boxplot.")

    # --------- Agente LLM ---------
    if st.session_state.agent is None:
        st.session_state.agent = build_agent(df)

    st.markdown("---")
    st.subheader("💬 Converse com o Insight.AI")

    # Histórico de conversas
    for q, a in st.session_state.history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)

    # Entrada de chat
    user_q = st.chat_input("Digite sua pergunta (ex.: `Mostre um histograma de Amount`)")
    if user_q:
        with st.chat_message("user"):
            st.write(user_q)

        plotted = try_plot_from_question(df, user_q)
        answer = ask_agent(st.session_state.agent, user_q)

        with st.chat_message("assistant"):
            if answer.strip():
                st.write(answer)

        st.session_state.history.append((user_q, answer))

    st.markdown("---")
    if st.button("💡 Gerar Insights Finais"):
        prompt_conc = """
Considere o dataset carregado e todo o histórico de perguntas e respostas.
Produza um resumo estruturado em 5-8 bullets com as principais conclusões:
- Distribuições e estatísticas-chave
- Relações e correlações relevantes
- Tendências temporais (se existirem)
- Outliers e riscos observados
- Sugestões para análises futuras
"""
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
        hist_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in st.session_state.history])
        final_prompt = f"Histórico:\n{hist_text}\n\nColunas: {list(df.columns)}\n\n{prompt_conc}"
        conc = llm.invoke(final_prompt).content
        st.subheader("🔍 Insights Gerados pelo Insight.AI")
        st.write(conc)

else:
    st.info("⬅️ Faça upload de um arquivo CSV na barra lateral para começar.")
