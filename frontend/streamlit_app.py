import requests
import streamlit as st

st.set_page_config(page_title='Advanced RAG Platform', page_icon='📚', layout='wide')
st.title('📚 Advanced RAG Platform')
st.caption('Upload your documents and ask questions grounded in their content.')
api_url = st.sidebar.text_input('API URL', 'http://localhost:8000').rstrip('/')

upload_tab, ask_tab = st.tabs(['Add documents', 'Ask a question'])
with upload_tab:
    uploaded = st.file_uploader('Choose PDF, DOCX, TXT, or CSV', type=['pdf', 'docx', 'txt', 'csv'])
    if st.button('Index document', disabled=uploaded is None):
        try:
            response = requests.post(f'{api_url}/documents', files={'file': (uploaded.name, uploaded.getvalue(), uploaded.type)}, timeout=180)
            response.raise_for_status()
            st.success(f"Indexed {response.json()['chunks_added']} chunks.")
        except requests.RequestException as exc:
            st.error(f'Upload failed: {exc}')
with ask_tab:
    question = st.text_area('Your question')
    use_reranker = st.checkbox('Use cross-encoder reranking', value=True)
    if st.button('Ask', disabled=not question.strip()):
        try:
            response = requests.post(f'{api_url}/ask', json={'question': question, 'use_reranker': use_reranker}, timeout=240)
            response.raise_for_status()
            result = response.json()
            st.markdown(result['answer'])
            with st.expander('Retrieved sources'):
                for source in result['sources']:
                    st.markdown(f"**{source['source']}**")
                    st.write(source['content'])
        except requests.RequestException as exc:
            st.error(f'Question failed: {exc}')
