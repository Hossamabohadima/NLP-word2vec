import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import gensim.downloader as api
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

FILE_NAME = 'twitter_emotion.csv'
MAX_WORDS = 100000
MAX_SEQUENCE_LENGTH = 70

df = pd.read_csv(FILE_NAME, encoding='cp1252')
df = df.drop(columns=[df.columns[0]])

tweets = df['text'].values
n_labels = df['label'].nunique()
labels = df['label'].values

lbl_encoder = LabelEncoder()
labels_IDs = lbl_encoder.fit_transform(df['label'])

print("Starting tokenization...")
tokenizer = Tokenizer(num_words=MAX_WORDS)
tokenizer.fit_on_texts(tweets)

word_index = tokenizer.word_index
print('FOUND ', len(word_index), ' unique tokens')

sequences = tokenizer.texts_to_sequences(tweets)
tweet_to_seq = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH)
print('Shape of samples: ', tweet_to_seq.shape)
print(tweet_to_seq[0])


print("\nDownloading GloVe Twitter embeddings...")
glove_vectors = api.load("glove-twitter-50")

EMBEDDING_DIMENSION = 50

embed_matrix = np.zeros((len(word_index) + 1, EMBEDDING_DIMENSION))

for word, i in word_index.items():
      embedding_vector = glove_vectors[word]
      if embedding_vector is not None:
          embed_matrix[i] = embedding_vector

print('Shape of GloVe Embedding Matrix: ', embed_matrix.shape)

print("\nTraining Word2Vec model...")
tokenized_tweets = [simple_preprocess(tweet) for tweet in tweets]

EMBEDDING_DIM_W2V = 50
w2v_model = Word2Vec(sentences=tokenized_tweets, vector_size=EMBEDDING_DIM_W2V, window=5, min_count=1, sg=1)


embedding_matrix_w2v = np.zeros((len(word_index) + 1, EMBEDDING_DIM_W2V))
for word, i in word_index.items():
    if word in w2v_model.wv:
        embedding_matrix_w2v[i] = w2v_model.wv[word]

print('Shape of Word2Vec Embedding Matrix: ', embedding_matrix_w2v.shape)