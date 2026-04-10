from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma

# ✅ Embeddings
class FakeEmbeddings:
    def __call__(self, input):
        return [[float(len(text))] * 5 for text in input]

    def embed_documents(self, texts):
        return [[float(len(text))] * 5 for text in texts]

    def embed_query(self, text):
        return [float(len(text))] * 5


# 1. Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()
print("PDF Loaded ✅")

# 2. Split
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)
print("Chunks:", len(docs))

# 👉 full text for keyword check
full_text = " ".join([doc.page_content.lower() for doc in docs])

# 3. DB
embeddings = FakeEmbeddings()
db = Chroma.from_documents(docs, embedding=embeddings)
print("DB Ready ✅")


# 🔥 ASK LOOP
while True:
    query = input("\nAsk question (or type 'summary'): ").lower()

    # 👉 SUMMARY MODE
    if "summary" in query:
        print("\n📄 PDF Summary:\n")
        for doc in docs[:5]:
            print(doc.page_content)
            print("-"*40)
        continue

    # 🔥 STOPWORDS REMOVE
    stopwords = {"who","is","the","a","an","of","in","on","at","to","for","and"}
    keywords = [word for word in query.split() if word not in stopwords]

    # 👉 agar koi useful keyword hi nahi
    if len(keywords) == 0:
        print("\n❌ Answer: I don't know (no meaningful keywords)\n")
        continue

    # 👉 keyword match count
    match_count = sum(1 for word in keywords if word in full_text)

    # 👉 STRICT CONDITION
    if match_count == 0:
        print("\n❌ Answer: I don't know (not found in PDF)\n")
        continue

    # 👉 similarity search
    results = db.similarity_search(query, k=3)

    print("\n📄 Answer:\n")
    for i, doc in enumerate(results):
        print(f"Result {i+1}:")
        print(doc.page_content)
        print("-"*40)