# Lab 1: Sistema de RAG (Busca Vetorial)

Sistema de perguntas e respostas sobre documentos PDF usando RAG (Retrieval-Augmented Generation), rodando 100% local.

## Tecnologias
- **LangChain** — orquestração do pipeline
- **Ollama** — execução local do LLM (gemma3:1b) e embeddings (nomic-embed-text)
- **ChromaDB** — banco vetorial
- **Python 3.11**

## Como funciona
1. `ingest.py` lê todos os PDFs da pasta `docs/`, divide em chunks e salva os embeddings no ChromaDB
2. `query.py` recebe perguntas, busca os chunks mais relevantes e gera respostas baseadas estritamente nos documentos

## Instalação

```bash
conda create -n lab-rag python=3.11 -y
conda activate lab-rag
pip install langchain langchain-community langchain-ollama langchain-chroma langchain-text-splitters chromadb pypdf
```

Instale o Ollama em [ollama.com](https://ollama.com) e baixe os modelos:

```bash
ollama pull gemma3:1b
ollama pull nomic-embed-text
```

## Uso

```bash
# Indexar os PDFs
python ingest.py

# Fazer perguntas
python query.py
```

## Estrutura
```
lab_rag/
├── docs/          # PDFs a serem indexados
├── chroma_db/     # Banco vetorial (gerado automaticamente)
├── ingest.py      # Pipeline de indexação
└── query.py       # Interface de perguntas
```