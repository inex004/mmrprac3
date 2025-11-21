import json
import torch
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
import os
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class BasicSemanticSearch:
    def __init__(self, model_name="Qwen/Qwen3-Embedding-0.6B"):
        self.bi_encoder = SentenceTransformer(model_name)
        self.cross_encoder = None
        self.cross_tokenizer = None
        self.movies = []
        self.embeddings = None
        self.movie_texts = []

    def load_movies(self, jsonl_path="movie_dataset.jsonl", max_movies=1000):
        """Load movie data from JSONL file"""
        movies = []
        print(f"Loading movies from {jsonl_path}...")
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= max_movies:
                        break
                    try:
                        movie_data = json.loads(line)
                        movies.append(movie_data)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line {i}: {e}")
                        continue
        except FileNotFoundError:
            print(f"Error: File {jsonl_path} not found.")
            print("Please make sure movie_dataset.jsonl is in the same directory as this script.")
            return []

        self.movies = movies
        print(f"Loaded {len(movies)} movies")
        return movies

    def prepare_movie_text(self, movie_data):
        """Combine relevant movie information into a single text string"""
        text_parts = []

        # Title
        if movie_data.get('title'):
            text_parts.append(f"Title: {movie_data['title']}")

        # Overview/Summary
        if movie_data.get('overview'):
            text_parts.append(f"Summary: {movie_data['overview']}")

        # Genres
        if movie_data.get('genres'):
            if isinstance(movie_data['genres'], list):
                genres = movie_data['genres']
                if genres:
                    text_parts.append(f"Genres: {', '.join(genres)}")

        # Cast
        if movie_data.get('cast'):
            if isinstance(movie_data['cast'], str):
                # Handle string format like "Tom Hanks as Woody (voice), Wallace Shawn as Rex (voice)"
                cast_text = movie_data['cast']
                # Take first 150 characters of cast to avoid too long text
                if len(cast_text) > 150:
                    cast_text = cast_text[:150] + "..."
                text_parts.append(f"Cast: {cast_text}")

        # Year
        if movie_data.get('year'):
            text_parts.append(f"Year: {movie_data['year']}")

        return " | ".join(text_parts)

    def generate_embeddings(self, save_path="./embeddings.pt"):
        """Generate and save embeddings for all movies"""
        if not self.movies:
            raise ValueError("No movies loaded. Call load_movies() first.")

        # Prepare texts for embedding
        self.movie_texts = []
        for movie in tqdm(self.movies, desc="Preparing movie texts"):
            movie_text = self.prepare_movie_text(movie)
            self.movie_texts.append(movie_text)

        # Generate embeddings
        print("Generating embeddings...")
        self.embeddings = self.bi_encoder.encode(
            self.movie_texts,
            show_progress_bar=True,
            convert_to_tensor=True,
            prompt_name="document"
        )

        # Save embeddings
        torch.save({
            'embeddings': self.embeddings,
            'movie_texts': self.movie_texts
        }, save_path)
        print(f"Embeddings saved to {save_path}")

        return self.embeddings

    def load_embeddings(self, embeddings_path):
        """Load precomputed embeddings"""
        if not os.path.exists(embeddings_path):
            print(f"Embeddings file {embeddings_path} not found. Generating new embeddings...")
            self.generate_embeddings(embeddings_path)
            return self.embeddings

        data = torch.load(embeddings_path)
        self.embeddings = data['embeddings']
        self.movie_texts = data.get('movie_texts', [])
        print(f"Loaded embeddings with shape: {self.embeddings.shape}")
        return self.embeddings

    def basic_semantic_search(self, query, top_k=10):
        """Perform semantic search using bi-encoder only"""
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call generate_embeddings() or load_embeddings() first.")

        # Encode query
        query_embedding = self.bi_encoder.encode(
            query,
            convert_to_tensor=True,
            prompt_name="query"
        )

        # Perform search
        hits = util.semantic_search(query_embedding, self.embeddings, top_k=top_k)

        # Format results
        results = []
        for hit in hits[0]:
            movie_idx = hit['corpus_id']
            score = hit['score']
            movie = self.movies[movie_idx]

            # Extract genres
            genres = movie.get('genres', [])
            if isinstance(genres, list):
                genres_display = ', '.join(genres)
            else:
                genres_display = str(genres)

            results.append({
                'rank': len(results) + 1,
                'score': score,
                'title': movie.get('title', 'Unknown'),
                'overview': movie.get('overview', ''),
                'genres': genres_display,
                'year': movie.get('year', 'Unknown'),
                'rating': movie.get('rating', 'N/A'),
                'movie_idx': movie_idx
            })

        return results

    def load_reranker(self, model_name="Qwen/Qwen3-Reranker-0.6B"):
        """Load the cross-encoder model for reranking"""
        try:
            self.cross_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.cross_encoder = AutoModelForSequenceClassification.from_pretrained(model_name)
            print("Cross-encoder reranker loaded successfully")
        except Exception as e:
            print(f"Error loading reranker: {e}")
            print("Continuing without reranking capability...")

    def search_with_reranking(self, query, top_k=10, rerank_top_k=20):
        """Two-stage search: bi-encoder + cross-encoder reranking"""
        if self.cross_encoder is None:
            self.load_reranker()
            if self.cross_encoder is None:
                print("Reranker not available, using basic search only")
                return self.basic_semantic_search(query, top_k)

        # First stage: bi-encoder retrieval
        initial_results = self.basic_semantic_search(query, top_k=rerank_top_k)

        # Prepare pairs for cross-encoding
        pairs = []
        for result in initial_results:
            movie_idx = result['movie_idx']
            movie_text = self.movie_texts[movie_idx]
            pairs.append((query, movie_text))

        # Score pairs using cross-encoder
        features = self.cross_tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        )

        with torch.no_grad():
            scores = self.cross_encoder(**features).logits

        # Update scores and rerank
        for i, result in enumerate(initial_results):
            result['rerank_score'] = float(scores[i])

        # Sort by rerank score
        reranked = sorted(initial_results, key=lambda x: x['rerank_score'], reverse=True)

        return reranked[:top_k]


def main():
    # Initialize search system
    search_system = BasicSemanticSearch()

    # Use the movie_dataset.jsonl in the same directory
    jsonl_path = "movie_dataset.jsonl"

    # Check if embeddings already exist
    embeddings_path = "./movie_embeddings.pt"

    # Load movies first
    movies_loaded = search_system.load_movies(jsonl_path, max_movies=1000)
    if not movies_loaded:
        return

    if os.path.exists(embeddings_path):
        print("Loading precomputed embeddings...")
        search_system.load_embeddings(embeddings_path)
    else:
        print("Generating new embeddings...")
        search_system.generate_embeddings(embeddings_path)

    # Interactive search loop
    while True:
        print("\n" + "=" * 60)
        print("SEMANTIC SEARCH SYSTEM")
        print("1. Basic semantic search")
        print("2. Search with reranking")
        print("3. Exit")

        choice = input("Choose option (1-3): ").strip()

        if choice == '3':
            break

        if choice not in ['1', '2']:
            print("Invalid choice. Please try again.")
            continue

        query = input("Enter your movie search query: ").strip()

        if not query:
            print("Query cannot be empty.")
            continue

        print(f"\nSearching for: '{query}'")

        if choice == '1':
            results = search_system.basic_semantic_search(query, top_k=5)
            print(f"\nBasic Semantic Search Results:")
        else:
            results = search_system.search_with_reranking(query, top_k=5)
            print(f"\nReranked Search Results:")

        for i, result in enumerate(results):
            print(f"\n{i + 1}. {result['title']}")
            if 'rerank_score' in result:
                print(f"   Rerank Score: {result['rerank_score']:.4f}")
            print(f"   Similarity Score: {result['score']:.4f}")
            print(f"   Genres: {result['genres']}")
            print(f"   Year: {result['year']}")
            print(f"   Rating: {result['rating']}")
            if result['overview']:
                overview = result['overview'][:100] + "..." if len(result['overview']) > 100 else result['overview']
                print(f"   Overview: {overview}")


if __name__ == "__main__":
    main()