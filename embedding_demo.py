from embedding import create_embedding_model
from vector_math import cosine_similarity


def main():
    model = create_embedding_model()

    texts = [
        "Microcontrollers control electronic devices.",
        "Embedded processors manage connected hardware.",
        "A chocolate cake contains flour and sugar."
    ]

    embeddings = list(model.embed(texts))

    a = embeddings[0].tolist()
    b = embeddings[1].tolist()
    c = embeddings[2].tolist()

    print("A vs A:", cosine_similarity(a, a))
    print("A vs B:", cosine_similarity(a, b))
    print("A vs C:", cosine_similarity(a, c))
    print("B vs C:", cosine_similarity(b, c))


if __name__ == "__main__":
    main()