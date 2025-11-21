import json
import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
import os
import faiss
import pickle

class VectorSearchEngine:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print("Loading model...")
        self.bi_encoder = SentenceTransformer(model_name)
        self.movies = []
        self.movie_texts = []
        self.index = None
        self.metadata = []
        
    def load_movies(self, jsonl_path="movie_dataset.jsonl", max_movies=500):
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
            print("Please make sure movie_dataset.jsonl is in the same directory.")
            return []
        
        self.movies = movies
        print(f"Loaded {len(movies)} movies")
        return movies
    
    def prepare_movie_text(self, movie_data):
        """Combine relevant movie information into a single text string"""
        text_parts = []
        
        if movie_data.get('title'):
            text_parts.append(f"Title: {movie_data['title']}")
        if movie_data.get('overview'):
            text_parts.append(f"Summary: {movie_data['overview']}")
        if movie_data.get('genres'):
            if isinstance(movie_data['genres'], list):
                genres = movie_data['genres']
                if genres:
                    text_parts.append(f"Genres: {', '.join(genres)}")
        if movie_data.get('cast'):
            if isinstance(movie_data['cast'], str):
                cast_text = movie_data['cast']
                if len(cast_text) > 150:
                    cast_text = cast_text[:150] + "..."
                text_parts.append(f"Cast: {cast_text}")
        
        return " | ".join(text_parts)
    
    def build_faiss_index(self, index_path="./faiss_index"):
        """Build FAISS index from embeddings"""
        if not self.movies:
            raise ValueError("No movies loaded. Call load_movies() first.")
        
        # Prepare texts and metadata
        self.movie_texts = []
        self.metadata = []
        
        print("Preparing movie data...")
        for movie in tqdm(self.movies, desc="Processing movies"):
            movie_text = self.prepare_movie_text(movie)
            self.movie_texts.append(movie_text)
            
            # Extract metadata for filtering
            genres = movie.get('genres', [])
            if not isinstance(genres, list):
                genres = []
            
            release_year = movie.get('year')
            rating = movie.get('rating', 0)
            
            self.metadata.append({
                'title': movie.get('title', ''),
                'genres': genres,
                'release_year': release_year,
                'rating': rating
            })
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.bi_encoder.encode(
            self.movie_texts, 
            show_progress_bar=True,
            convert_to_tensor=True
        )
        
        # Convert to numpy array for FAISS
        embeddings_np = embeddings.cpu().numpy().astype('float32')
        
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(embeddings_np)
        
        # Create FAISS index
        dimension = embeddings_np.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.index.add(embeddings_np)
        
        # Save index and metadata
        faiss.write_index(self.index, f"{index_path}.faiss")
        with open(f"{index_path}_metadata.pkl", 'wb') as f:
            pickle.dump({
                'movie_texts': self.movie_texts,
                'metadata': self.metadata
            }, f)
        
        print(f"FAISS index built with {self.index.ntotal} vectors")
        return self.index
    
    def load_faiss_index(self, index_path="./faiss_index"):
        """Load prebuilt FAISS index"""
        if not os.path.exists(f"{index_path}.faiss"):
            print(f"FAISS index not found at {index_path}.faiss")
            return None
            
        self.index = faiss.read_index(f"{index_path}.faiss")
        with open(f"{index_path}_metadata.pkl", 'rb') as f:
            data = pickle.load(f)
            self.movie_texts = data['movie_texts']
            self.metadata = data['metadata']
        
        print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        return self.index
    
    def vector_search(self, query, top_k=10, filters=None):
        """Perform vector search with optional metadata filters"""
        if self.index is None:
            raise ValueError("No FAISS index loaded. Call build_faiss_index() or load_faiss_index() first.")
        
        # Encode query
        query_embedding = self.bi_encoder.encode(query, convert_to_tensor=True)
        
        # Convert to numpy and ensure correct shape
        query_embedding_np = query_embedding.cpu().numpy().astype('float32')
        
        # Reshape to 2D if it's 1D
        if len(query_embedding_np.shape) == 1:
            query_embedding_np = query_embedding_np.reshape(1, -1)
        
        # Normalize the query vector
        faiss.normalize_L2(query_embedding_np)
        
        # Perform search (get more results for filtering)
        distances, indices = self.index.search(query_embedding_np, top_k * 3)
        
        # Apply metadata filters if provided
        filtered_results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx >= len(self.metadata) or idx < 0:  # Safety check
                continue
                
            movie_metadata = self.metadata[idx]
            movie_data = self.movies[idx]
            
            # Check filters
            if filters and not self._passes_filters(movie_metadata, filters):
                continue
                
            filtered_results.append({
                'rank': len(filtered_results) + 1,
                'score': float(distance),
                'index': int(idx),
                'title': movie_data.get('title', 'Unknown'),
                'overview': movie_data.get('overview', ''),
                'genres': ', '.join(movie_metadata['genres']) if movie_metadata['genres'] else 'Unknown',
                'year': movie_metadata['release_year'],
                'rating': movie_metadata['rating']
            })
            
            if len(filtered_results) >= top_k:
                break
        
        return filtered_results
    
    def _passes_filters(self, metadata, filters):
        """Check if movie passes all metadata filters"""
        for field, condition in filters.items():
            value = metadata.get(field)
            
            if value is None:
                return False
                
            if field == 'genres':
                # Check if any of the filter genres matches any of the movie's genres
                if not any(genre.lower() in [g.lower() for g in metadata['genres']] for genre in condition):
                    return False
            elif field == 'year_range':
                min_year, max_year = condition
                if metadata['release_year'] is None or metadata['release_year'] < min_year or metadata['release_year'] > max_year:
                    return False
            elif field == 'rating_range':
                min_rating, max_rating = condition
                if metadata['rating'] is None or metadata['rating'] < min_rating or metadata['rating'] > max_rating:
                    return False
        
        return True

def main():
    print("=== Vector Search Engine ===\n")
    
    # Initialize vector search engine
    search_engine = VectorSearchEngine("all-MiniLM-L6-v2")
    
    # Load movies
    movies_loaded = search_engine.load_movies("movie_dataset.jsonl", max_movies=500)
    if not movies_loaded:
        return
    
    # Check if FAISS index exists
    index_path = "./movie_faiss_index"
    
    if os.path.exists(f"{index_path}.faiss"):
        print("Loading existing FAISS index...")
        search_engine.load_faiss_index(index_path)
    else:
        print("Building new FAISS index...")
        search_engine.build_faiss_index(index_path=index_path)
    
    print("\n" + "="*50)
    print("Vector search engine ready!")
    print("="*50)
    
    # Interactive search
    while True:
        print("\nOptions:")
        print("1. Basic vector search")
        print("2. Vector search with filters")
        print("3. Exit")
        
        choice = input("\nChoose option (1-3): ").strip()
        
        if choice == '3':
            print("Goodbye!")
            break
            
        if choice not in ['1', '2']:
            print("Invalid choice. Please try again.")
            continue
            
        query = input("\nEnter your movie search query: ").strip()
        
        if not query:
            print("Query cannot be empty.")
            continue
            
        filters = None
        if choice == '2':
            filters = {}
            print("\nAdd filters (press enter to skip):")
            
            # Genre filter
            genres_input = input("Genres (comma-separated, e.g., Animation,Comedy): ").strip()
            if genres_input:
                filters['genres'] = [g.strip() for g in genres_input.split(',')]
            
            # Year range filter
            year_input = input("Release years (min,max e.g., 2000,2020): ").strip()
            if year_input:
                try:
                    min_year, max_year = map(int, year_input.split(','))
                    filters['year_range'] = (min_year, max_year)
                except:
                    print("Invalid year format. Skipping year filter.")
            
            # Rating filter
            rating_input = input("Rating range (min,max e.g., 7.0,10.0): ").strip()
            if rating_input:
                try:
                    min_rating, max_rating = map(float, rating_input.split(','))
                    filters['rating_range'] = (min_rating, max_rating)
                except:
                    print("Invalid rating format. Skipping rating filter.")
        
        print(f"\nSearching for: '{query}'")
        if filters:
            print(f"With filters: {filters}")
        
        try:
            results = search_engine.vector_search(query, top_k=5, filters=filters)
            
            if not results:
                print("No results found.")
                continue
                
            print(f"\nSearch Results:")
            for result in results:
                print(f"\n{result['rank']}. {result['title']} (Score: {result['score']:.4f})")
                print(f"   Genres: {result['genres']}")
                if result['year']:
                    print(f"   Year: {result['year']}")
                print(f"   Rating: {result['rating']}")
                if result['overview']:
                    overview = result['overview'][:100] + "..." if len(result['overview']) > 100 else result['overview']
                    print(f"   Overview: {overview}")
        except Exception as e:
            print(f"Error during search: {e}")
            print("Try rebuilding the FAISS index by deleting the .faiss and .pkl files")

if __name__ == "__main__":
    main()