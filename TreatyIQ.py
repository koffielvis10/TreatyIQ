
import os
import tempfile
from typing import List

import streamlit as st
from dotenv import load_dotenv

# Importation des bibliothèques impliquées
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

#____________Développement de l'application___________

st.set_page_config(page_title="TreatyIQ", page_icon="🤖")

st.header("🤖TreatyIQ")
st.subheader("Bienvenue dans mon application Streamlit 🚀")
st.write("Ceci est un copilote pour les souscripteurs en réassurance")

# --- Barre latérale pour les options ---
st.sidebar.header("Options")
use_local = st.sidebar.checkbox("Embeddings locaux (sentence-transformers)", value=False,
                                help="Coche si tu ne veux pas utiliser OpenAI pour les embeddings.")
k = st.sidebar.slider("Nombre de passages (k)", 1, 8, 4)
threshold = st.sidebar.slider("Seuil de similarité", 0.0, 1.0, 0.3, 0.05)
model_name = st.sidebar.selectbox("Modèle LLM", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])
temperature = st.sidebar.slider("Température LLM", 0.0, 1.0, 0.2, 0.05)

# --- Espace pour charger les fichiers---
uploaded_files = st.file_uploader("Charge un ou plusieurs PDF", type=["pdf"], accept_multiple_files=True)

load_dotenv()

# --- Session state pour garder l'index entre les interactions ---
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

def save_uploaded_to_tmp(files) -> List[str]:
    """Sauve les PDFs chargés dans des fichiers temporaires (chemins retournés)."""
    paths = []
    for f in files:
        suffix = ".pdf"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(f.read())
        tmp.flush()
        tmp.close()
        paths.append(tmp.name)
    return paths

#---- Fonction pour la vectorisation -----
def build_index_from_pdfs(pdf_paths: List[str]):
    """Charge, split, embed et crée le vectore Store."""
    # 1) Load
    docs = []
    for p in pdf_paths:
        loader = PyPDFLoader(p)
        pages = loader.load()
        for i, d in enumerate(pages):
            d.metadata = d.metadata or {}
            d.metadata["source"] = os.path.basename(p)
            d.metadata["page"] = i + 1
        docs.extend(pages)

    if not docs:
        raise ValueError("Aucun contenu extrait des PDF.")

    # 2) Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    # 3) Embeddings
    if use_local:
        emb = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    else:
        emb = OpenAIEmbeddings()  

    # 4) création du Vector store 
    vs = FAISS.from_documents(chunks, emb)
    return vs

# --- Construction de l'index ---
col_left, col_right = st.columns([2, 1])
with col_left:
    if st.button("🔎 Indexer les PDF"):
        if not uploaded_files:
            st.warning("Ajoute au moins un PDF.")
        else:
            try:
                with st.spinner("Indexation en cours…"):
                    paths = save_uploaded_to_tmp(uploaded_files)
                    st.session_state.vectorstore = build_index_from_pdfs(paths)
                st.success("Index construit avec succès ✅")
            except Exception as e:
                st.error(f"Erreur d'indexation : {e}")
with col_right:
    if st.session_state.vectorstore is not None:
        st.success("Index prêt ✅")
    else:
        st.info("Aucun index encore créé.")

# --- Réponse aux questions: Interaction Chatbot et utilisateur---
st.markdown("---")
question = st.text_input("Pose ta question :", placeholder="Ex: Quel est le montant de couverture ?")
ask = st.button("Répondre")

if ask:
    if not question.strip():
        st.warning("Écris une question.")
    elif st.session_state.vectorstore is None:
        st.warning("Crée d’abord l’index (clique sur 'Indexer les PDF').")
    else:
        # Retriever configuré
        retriever = st.session_state.vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": float(threshold), "k": int(k)},
        )

        # Prompt + LLM
        prompt = ChatPromptTemplate.from_template(
            """Tu es un assistant spécialisé en assurance/réassurance.
Réponds de manière factuelle UNIQUEMENT à partir du contexte fourni. 
Si l'information n'est pas présente, dis-le clairement.

Question:
{input}

Contexte:
{context}"""
        )
        llm = ChatOpenAI(model=model_name, temperature=temperature)

        # Chaine RAG
        doc_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, doc_chain)

        with st.spinner("Recherche des passages pertinents…"):
            result = rag_chain.invoke({"input": question})

        st.subheader("🧠 Réponse")
        st.write(result["answer"])

        st.subheader("📚 Sources")
        ctx = result.get("context", [])
        if not ctx:
            st.write("_Aucune source retenue (baisse le seuil ou augmente k)._")
        else:
            for i, d in enumerate(ctx, start=1):
                src = d.metadata.get("source", "inconnu")
                page = d.metadata.get("page", "?")
                st.markdown(f"**Source {i} — {src} (p.{page})**")
                st.write(d.page_content[:900] + ("…" if len(d.page_content) > 900 else ""))
                st.markdown("---")