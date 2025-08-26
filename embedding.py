import os, nest_asyncio
nest_asyncio.apply()

from dotenv import load_dotenv
from PIL import Image
from llama_parse import LlamaParse
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
import uuid

# Load environment variables
load_dotenv()

# Initialize LlamaParse
parser = LlamaParse(
    result_type="markdown",
    api_key="llx-kLncVE0a8YT6EUJsPrzTN4U2lvVmDQKPr375ZBrrc9He0xge",
    num_workers=4,
    verbose=True,
    language="en"
)

# Initialize embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim

# Connect to OpenSearch
client = OpenSearch(
    hosts=[{'host': 'localhost', 'port': 9200}],
    http_auth=('admin', 'YourStrongPassword123!'),
    use_ssl=True,
    verify_certs=False,
    ssl_show_warn=False
)

# Create index with knn_vector mapping
index_name = "image_chunks_vector"
if not client.indices.exists(index=index_name):
    client.indices.create(
        index=index_name,
        body={
            "settings": {
                "index": {
                    "knn": True
                }
            },
            "mappings": {
                "properties": {
                    "chunk_text": {"type": "text"},
                    "filename": {"type": "keyword"},
                    "chunk_id": {"type": "integer"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": 384,
                        "method": {
                            "name": "hnsw",
                            "space_type": "l2",
                            "engine": "lucene"
                        }
                    }
                }
            }
        }
    )

# Directories
image_dir = "images"
supported_formats = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    return chunks

# Process each image
for filename in os.listdir(image_dir):
    if filename.lower().endswith(supported_formats):
        image_path = os.path.join(image_dir, filename)
        print(f"\n🔍 Processing: {filename}")

        try:
            documents = parser.load_data(image_path)
            if not documents:
                print("No text extracted.")
                continue

            extracted_text = documents[0].text
            chunks = chunk_text(extracted_text)

            for i, chunk in enumerate(chunks):
                embedding = embedder.encode(chunk).tolist()

                doc = {
                    "filename": filename,
                    "chunk_id": i + 1,
                    "chunk_text": chunk,
                    "embedding": embedding
                }

                client.index(index=index_name, body=doc, id=str(uuid.uuid4()))
                print(f"✅ Indexed chunk {i+1} of {filename}")

        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
