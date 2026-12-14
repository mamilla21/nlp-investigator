import pymupdf
import bs4
import numpy
import sklearn
import faiss
import spacy
import streamlit
import torch
from sentence_transformers import SentenceTransformer

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple reported revenue of $94 billion in March 2024.")
print("Entities:", [(e.text, e.label_) for e in doc.ents])

model = SentenceTransformer("all-MiniLM-L6-v2")
vec = model.encode(["profit fell", "earnings dropped"])
print("Embedding shape:", vec.shape)
print("All libraries imported fine")