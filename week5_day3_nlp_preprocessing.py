import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text=str(text).lower();text=re.sub(r'https?://\S+|www\.\S+',' ',text);text=re.sub(r'@\w+',' ',text);text=re.sub(r'\d+',' ',text);return re.sub(r'\s+',' ',re.sub(r'[^a-z\s]',' ',text)).strip()
def tokenize(text): return clean_text(text).split()
def remove_stopwords(tokens,stopwords=None):
    if stopwords is None:stopwords=set('a an and are as at be by for from has he in is it of on that the to was were will with'.split())
    return [t.lower() for t in tokens if t.lower() not in stopwords]
def simple_stem(word):
    for suffix in ('ing','ed','ly','s'):
        if word.endswith(suffix) and len(word)>len(suffix):return word[:-len(suffix)]
    return word
def build_vocabulary(token_lists): return {token:i for i,token in enumerate(sorted(set(t for tokens in token_lists for t in tokens)))}
def bag_of_words(tokens,vocab):
    out=np.zeros(len(vocab),dtype=int)
    for t in tokens:
        if t in vocab:out[vocab[t]]+=1
    return out
def texts_to_sequences(token_lists,vocab): return [[vocab.get(t,-1)+1 for t in tokens] for tokens in token_lists]
def pad_sequences(sequences,maxlen,pad_value=0):
    out=np.full((len(sequences),maxlen),pad_value,dtype=int)
    for i,seq in enumerate(sequences):out[i,:min(maxlen,len(seq))]=seq[:maxlen]
    return out
def fit_tfidf(corpus,max_features=None):return TfidfVectorizer(max_features=max_features).fit(corpus)
