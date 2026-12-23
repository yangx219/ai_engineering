import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()


model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    closest_idx = 0
    closets_score = -1

    for idx, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity > closets_score:
            closets_score = similarity
            closest_idx = idx

    return sentences[closest_idx]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = "That is a happy person"

    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)
    results = util.semantic_search(query_embedding, embeddings, top_k=2)
    print(results)


if __name__ == "__main__":
    main()
