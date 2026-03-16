import streamlit as st
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

with open('python_buddy.pkl', 'rb') as f:
    data = pickle.load(f)

tfidf        = data['tfidf']
tfidf_matrix = data['tfidf_matrix']
df           = data['df']

def find_answer(question):
    query_vec  = tfidf.transform([question])
    scores     = cosine_similarity(query_vec, tfidf_matrix)[0]
    best_idx   = np.argmax(scores)
    return df['output'].iloc[best_idx]

st.set_page_config(page_title='Python Buddy')

st.title('Python Buddy')
st.write('Ask me any Python question and I will find the best answer!')
st.divider()

question = st.text_input('Type your Python question here:')

search_button = st.button('Get Answer', type='primary', use_container_width=True)

if search_button and question.strip():

    answer = find_answer(question)
    st.divider()  
    st.subheader('Answer:')
    st.code(answer, language='python')

elif search_button and not question.strip():
    
    st.warning('Please type a question first!')





