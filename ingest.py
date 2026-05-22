from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import os
import glob

# 1. Carrega todos os PDFs da pasta docs
pdf_files = glob.glob("docs/*.pdf")

if not pdf_files:
    print("❌ Nenhum PDF encontrado na pasta docs/")
    exit()

pages = []
for pdf_path in pdf_files:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    pages.extend(docs)
    print(f"✅ {pdf_path}: {len(docs)} páginas")

print(f"\n📚 Total: {len(pages)} páginas carregadas")

# 2. Divide em chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(pages)

print(f"✅ Chunks criados: {len(chunks)}")

# 3. Cria os embeddings e salva no ChromaDB
print("⏳ Gerando embeddings e salvando no banco...")

embeddings = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print(f"✅ Banco vetorial criado com {db._collection.count()} chunks!")