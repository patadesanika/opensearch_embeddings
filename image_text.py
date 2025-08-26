import nest_asyncio, os
nest_asyncio.apply()

from llama_parse import LlamaParse
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

# Initialize parser
parser = LlamaParse(
    result_type="markdown",
    api_key="llx-kLncVE0a8YT6EUJsPrzTN4U2lvVmDQKPr375ZBrrc9He0xge",  
    num_workers=4,
    verbose=True,
    language="en"
)

image_dir = "images"
supported_formats = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

output_dir = "extracted_texts"
chunk_dir = "chunked_texts"
os.makedirs(output_dir, exist_ok=True)
os.makedirs(chunk_dir, exist_ok=True)

for filename in os.listdir(image_dir):
    if filename.lower().endswith(supported_formats):
        image_path = os.path.join(image_dir, filename)
        print(f"\n Processing: {filename}")

        try:
            documents = parser.load_data(image_path)

            if not documents:
                print("No documents returned.")
                continue

            extracted_text = documents[0].text

            def chunk_text(text, chunk_size=500, overlap=50):
                chunks = []
                start = 0
                while start < len(text):
                    end = start + chunk_size
                    chunk = text[start:end]
                    chunks.append(chunk.strip())
                    start = end - overlap  # maintain overlap for context
                return chunks

            chunks = chunk_text(extracted_text)

            for i, chunk in enumerate(chunks):
                chunk_filename = f"{os.path.splitext(filename)[0]}_chunk{i+1}.txt"
                chunk_path = os.path.join(chunk_dir, chunk_filename)
                with open(chunk_path, "w", encoding="utf-8") as f:
                    f.write(chunk)
                print(f"Chunk {i+1} saved to: {chunk_path}")

            # Save to file
            output_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(extracted_text)

            print(f"Text saved to: {output_path}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")
