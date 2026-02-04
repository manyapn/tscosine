import json
import glob
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import numpy as np
import re
import plotly.express as px
import pandas as pd

# <-- Load all cleaned albums -->
all_songs = []

for filename in glob.glob("clean_albums/ts_*_clean.json"):
    with open(filename) as f:
        album_data = json.load(f)
        for song in album_data['songs']:
            all_songs.append({
                'title': song['title'],
                'lyrics': song['lyrics'],
                'album': album_data['album'],
                'year': album_data['release_year']
            })
    print(filename)

print(f"Total songs: {len(all_songs)}")

# <-- Create Bag-of-Words Vectors -->

def clean_lyrics(lyrics):
    # clean whitespace, section headings
    lyrics = re.sub(r"\[.*?\]", "", lyrics)
    lyrics = re.sub(r"\s+", " ", lyrics)
    return lyrics.lower().strip()

lyrics_list = [clean_lyrics(song['lyrics']) for song in all_songs]

configs = [
    {'max_features': 250, 'min_df': 3, 'max_df': 0.8},
    {'max_features': 500, 'min_df': 2, 'max_df': 0.8},
    {'max_features': 1000, 'min_df': 2, 'max_df': 0.9},
]

vectorizer = CountVectorizer(stop_words='english', **configs[0])
bow_matrix = vectorizer.fit_transform(lyrics_list)
print(f"Vector shape: {bow_matrix.shape}") 

# <-- Calculate Cosine Distances -->
similarity_matrix = cosine_similarity(bow_matrix)
print(f"Similarity matrix shape: {similarity_matrix.shape}") #comparison between every pair of songs


# <-- Create 2D with t-SNE -->
bow_dense = bow_matrix.toarray()

#reduce to 2D, arrange so small cosine => close and large cosine => far
tsne = TSNE(
    n_components=2, # dimensions
    random_state=42, #arbitrary
    perplexity = 30, #200songs/4 = 5-50 range
)

coords = tsne.fit_transform(bow_dense)
print(f"2d coordinates shape: {coords.shape}")

# <-- Create Visualization -->
df = pd.DataFrame({
    'x': coords[:, 0],
    'y': coords[:, 1],
    'song': [s['title'] for s in all_songs],
    'album': [s['album'] for s in all_songs],
    'year': [s['year'] for s in all_songs]
})

album_colors = {
    'Taylor Swift': '#7FC8A9',
    'Fearless': '#D5B942',
    'Speak Now': '#8B4789',
    'Red': '#B8312F',
    '1989': '#9DC5E1',
    'reputation': '#1C1C1C',
    'Lover': '#F4B5D1',
    'folklore': '#B5B5B3',
    'evermore': '#B85D25',
    'Midnights': '#8696BC',
    'The Tortured Poets Department': '#7C7470'
}

#create plot
fig = px.scatter(
    df,
    x='x',
    y='y',
    color='album',
    hover_data={
        'song': True,
        'album' : True,
        'year': True,
        'x': False,
        'y': False
    },
    color_discrete_map=album_colors,
    title="Taylor Swift Across Eras",
    labels={'x': 'Dimension 1', 'y': 'Dimension 2'}
)

fig.update_traces(marker=dict(size=8, opacity=0.7))
fig.update_layout(
    width = 1000,
    height = 700,
    plot_bgcolor = '#FAFAFA',
    font = dict(size=12)
)

# Save as HTML
fig.write_html('taylor_swift_lyrics_map.html')
print("✓ Saved interactive visualization!")

# Also show it
fig.show()
