import os
# Workaround für OpenMP-Konflikte
#ios.environ["KMP_DUPLICATE_LIB_OK"] = "True"

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import glob
import re
import base64
import PyPDF2
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt

# Embeddings & Suche
from sentence_transformers import SentenceTransformer
import faiss

# OpenAI v1 Interface
from openai import OpenAI

# ------------------- Konfiguration -------------------
# Setze dein OpenAI-API-Key als Umgebungsvariable OPENAI_API_KEY
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("Bitte Umgebungsvariable OPENAI_API_KEY setzen.")
client = OpenAI(api_key=openai_api_key)


TF_ENABLE_ONEDNN_OPTS=0

# ------------------- Textextraktion -------------------

def extract_text_from_pdf(file_path):
    text = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)


def extract_text_from_md(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`{1,3}(.*?)`{1,3}", r"\1", text, flags=re.DOTALL)
    return text


def extract_text_from_html(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    return soup.get_text(separator="\n")

# ------------------- Laden -------------------

def load_documents(folder_path):
    texts, paths = [], []
    patterns = [("**/*.pdf", extract_text_from_pdf),
                ("**/*.md", extract_text_from_md),
                ("**/*.html", extract_text_from_html)]
    for pattern, extractor in patterns:
        for file_path in glob.glob(os.path.join(folder_path, pattern), recursive=True):
            try:
                texts.append(extractor(file_path))
                paths.append(os.path.abspath(file_path))
            except Exception as e:
                print(f"Fehler bei {file_path}: {e}")
    return paths, texts

# ------------------- Embedding-Vektorisierung -------------------

# Bidirektionaler Encoder (BERT)
embed_model = SentenceTransformer('all-mpnet-base-v2')  # oder ein anderes SentenceTransformer-Modell

def vectorize_texts(texts):
    """Erzeuge dichte Embeddings für alle Texte."""
    embeddings = embed_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings

# ------------------- FAISS-Index -------------------

def build_faiss_index(texts):
    embeddings = vectorize_texts(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

# ------------------- Akzeptanzkriterien -------------------

def generate_acceptance_criteria(user_story, texts, index, prompt_template=None):
    # Suche: FAISS.search gibt (distanzen, indices)
    distances, relevant_ids = index.search(
        embed_model.encode([user_story], convert_to_numpy=True, normalize_embeddings=True),1
    )
    relevant_texts = [texts[int(i)] for i in relevant_ids[0]]
    print(len(relevant_texts))
    context = "\n---\n".join(relevant_texts)
    


    with open("C:\GIT\Masterarbeit\context.txt", "w", encoding="utf-8") as f:
        f.write(str(context))

    base = (
        "Du bist ein erfahrener Product Owner. "
        "Basierend auf der folgenden User Story und Projektdokumentation, formuliere klare und testbare Akzeptanzkriterien.\n"
        "User Story:\n{story}\n\n"
        "Kontext (relevante Dokumente):\n{context}\n\n"
        "Akzeptanzkriterien (als stichpunktartige Liste):\n"
    )
    prompt = (
        prompt_template.format(story=user_story, context=context)
        if prompt_template else base.format(story=user_story, context=context)
    )

    resp = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content

# ------------------- Hauptskript -------------------
if __name__ == '__main__':
    folder = r"C:\GIT\Masterarbeit\PDFDocu"
    paths, texts = load_documents(folder)
    embeddings = vectorize_texts(texts)

    # FAISS-Index bauen
    index = build_faiss_index(texts)

    # Beispiel-User Story
    story = input("Enter Your UserStory Descripton:")
    akz = generate_acceptance_criteria(story, texts, index)
    print("\nAkzeptanzkriterien:\n", akz)

    with open(r"C:\GIT\Masterarbeit\Aktzeptanzkriterien.txt", "w", encoding="utf-8") as f:
        f.write(str(akz))

# ------------------- Hinweise -------------------
# • indices und dists in korrekter Reihenfolge entnehmen
# • Nutze int() für sichere Index-Zugriffe auf texts
