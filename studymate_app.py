import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import glob
import random
import re

# Configure Streamlit
st.set_page_config(
    page_title="StudyMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
}
.quiz-question {
    background-color: #f8f9fa;
    padding: 1.5rem;
    border-radius: 10px;
    border-left: 4px solid #667eea;
    margin: 1rem 0;
}
.score-display {
    background: linear-gradient(45deg, #56ab2f, #a8e6cf);
    padding: 1rem;
    border-radius: 10px;
    text-align: center;
    color: white;
    font-size: 1.2em;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the sentence transformer model"""
    with st.spinner("Loading AI model..."):
        return SentenceTransformer('all-MiniLM-L6-v2')

def load_pdfs():
    """Load and process PDF files"""
    pdf_files = glob.glob("/content/pdfs/*.pdf")
    
    if not pdf_files:
        return "", [], 0
    
    all_text = ""
    file_names = []
    total_pages = 0
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, pdf_path in enumerate(pdf_files):
        filename = os.path.basename(pdf_path)
        status_text.text(f"Processing: {filename}")
        
        try:
            doc = fitz.open(pdf_path)
            file_text = ""
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                file_text += page.get_text() + "\n"
                total_pages += 1
            
            all_text += f"\n\n=== {filename} ===\n\n" + file_text
            file_names.append(filename)
            doc.close()
            
        except Exception as e:
            st.error(f"Error processing {filename}: {str(e)}")
        
        progress_bar.progress((i + 1) / len(pdf_files))
    
    progress_bar.empty()
    status_text.empty()
    
    return all_text, file_names, total_pages

def create_chunks(text, chunk_size=200, overlap=50):
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 100:  # Only keep substantial chunks
            chunks.append(chunk.strip())
    
    return chunks

def build_search_index(chunks, model):
    """Create FAISS search index"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    embeddings = []
    for i, chunk in enumerate(chunks):
        status_text.text(f"Encoding chunk {i+1}/{len(chunks)}")
        embedding = model.encode(chunk)
        embeddings.append(embedding)
        progress_bar.progress((i + 1) / len(chunks))
    
    progress_bar.empty()
    status_text.empty()
    
    embeddings_array = np.array(embeddings).astype('float32')
    index = faiss.IndexFlatL2(embeddings_array.shape[1])
    index.add(embeddings_array)
    
    return index

def search_content(query, index, chunks, model, top_k=3):
    """Search for relevant content"""
    query_embedding = model.encode(query).reshape(1, -1).astype('float32')
    distances, indices = index.search(query_embedding, top_k)
    
    results = []
    for idx in indices[0]:
        if idx < len(chunks):
            results.append(chunks[idx])
    
    return results

def generate_quiz(chunks, num_questions=5):
    """Generate quiz questions from content"""
    if len(chunks) < num_questions:
        num_questions = len(chunks)
    
    selected_chunks = random.sample(chunks, num_questions)
    questions = []
    
    for i, chunk in enumerate(selected_chunks):
        # Split into sentences
        sentences = [s.strip() for s in chunk.split('.') if len(s.strip()) > 20]
        if not sentences:
            continue
        
        # Pick the longest sentence as the base
        base_sentence = max(sentences, key=len)
        words = base_sentence.split()
        
        if len(words) < 10:
            continue
        
        # Create a fill-in-the-blank question
        # Remove 2-4 consecutive words from the middle
        start_pos = random.randint(3, len(words) - 6)
        end_pos = min(start_pos + random.randint(2, 4), len(words) - 2)
        
        correct_answer = " ".join(words[start_pos:end_pos])
        question_text = " ".join(words[:start_pos]) + " ______ " + " ".join(words[end_pos:])
        
        # Generate wrong options
        wrong_options = generate_wrong_options(correct_answer, chunks)
        
        # Create final options list
        all_options = [correct_answer] + wrong_options[:3]
        random.shuffle(all_options)
        
        questions.append({
            'id': i + 1,
            'question': f"Fill in the blank: {question_text}",
            'options': all_options,
            'correct': correct_answer,
            'context': chunk[:300] + "..." if len(chunk) > 300 else chunk,
            'explanation': base_sentence
        })
    
    return questions

def generate_wrong_options(correct, chunks):
    """Generate plausible wrong answers"""
    wrong_options = []
    correct_words = correct.lower().split()
    
    # Look for similar phrases in other chunks
    for chunk in random.sample(chunks, min(50, len(chunks))):
        words = chunk.split()
        for i in range(len(words) - len(correct_words) + 1):
            candidate = " ".join(words[i:i + len(correct_words)])
            if (candidate.lower() != correct.lower() and 
                len(candidate.split()) == len(correct_words) and
                any(word in correct.lower() for word in candidate.lower().split())):
                wrong_options.append(candidate)
                if len(wrong_options) >= 6:
                    break
        if len(wrong_options) >= 6:
            break
    
    # Add some generic options if needed
    generic_options = [
        "not specified", "various methods", "multiple factors", 
        "different approaches", "several options", "alternative solutions"
    ]
    
    while len(wrong_options) < 3:
        wrong_options.append(random.choice(generic_options))
    
    return wrong_options[:3]

# ===== MAIN APP =====
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎓 StudyMate AI Assistant</h1>
        <p>Your intelligent study companion powered by AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📚 Document Status")
        
        # Load documents
        text_content, file_names, total_pages = load_pdfs()
        
        if file_names:
            st.success(f"✅ Loaded {len(file_names)} files")
            st.info(f"📄 Total pages: {total_pages}")
            
            for filename in file_names:
                st.write(f"• {filename}")
        else:
            st.warning("No PDF files found! Please upload PDFs first.")
            return
    
    # Initialize session state
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    
    # Process documents button
    if not st.session_state.processed:
        if st.button("🔄 Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                model = load_model()
                chunks = create_chunks(text_content)
                index = build_search_index(chunks, model)
                
                # Store in session state
                st.session_state.model = model
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.processed = True
                
                st.success(f"✅ Processed {len(chunks)} content chunks!")
                st.rerun()
    
    if st.session_state.processed:
        # Main interface with tabs
        tab1, tab2, tab3 = st.tabs(["🔍 Ask Questions", "🎴 Study Cards", "🎯 Quiz Mode"])
        
        with tab1:
            st.subheader("Ask any question about your documents")
            
            question = st.text_input("What would you like to know?", placeholder="e.g., What are the main concepts discussed?")
            
            if question:
                if st.button("Get Answer", type="primary"):
                    results = search_content(question, st.session_state.index, 
                                           st.session_state.chunks, st.session_state.model)
                    
                    if results:
                        st.markdown("### 📝 Answer")
                        st.write(results[0])
                        
                        if len(results) > 1:
                            with st.expander("📖 Additional Context"):
                                for i, result in enumerate(results[1:], 1):
                                    st.write(f"**Context {i}:** {result[:300]}...")
        
        with tab2:
            st.subheader("Create interactive study cards")
            
            topic = st.text_input("Enter your study topic:", placeholder="e.g., Key definitions")
            
            if topic:
                if st.button("Create Study Card", type="primary"):
                    results = search_content(topic, st.session_state.index, 
                                           st.session_state.chunks, st.session_state.model)
                    
                    if results:
                        content = results[0]
                        words = content.split()
                        
                        st.markdown(f"### 🎴 Study Card: {topic}")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            with st.expander("💡 Hint 1 - First clue"):
                                st.write(" ".join(words[:20]) + "...")
                            
                            with st.expander("💡 Hint 2 - More details"):
                                st.write(" ".join(words[:40]) + "...")
                        
                        with col2:
                            with st.expander("✅ Complete Answer"):
                                st.write(content)
        
        with tab3:
            st.subheader("Test your knowledge with AI-generated quizzes")
            
            # Quiz controls
            col1, col2 = st.columns([1, 2])
            
            with col1:
                num_q = st.selectbox("Number of questions:", [3, 5, 7, 10], index=1)
                
                if st.button("🎲 Generate Quiz", type="primary"):
                    with st.spinner("Generating quiz..."):
                        quiz_questions = generate_quiz(st.session_state.chunks, num_q)
                        
                        if quiz_questions:
                            st.session_state.quiz = quiz_questions
                            st.session_state.current_q = 0
                            st.session_state.user_answers = {}
                            st.session_state.quiz_completed = False
                            st.success(f"✅ Generated {len(quiz_questions)} questions!")
                            st.rerun()
            
            # Quiz interface
            if 'quiz' in st.session_state and st.session_state.quiz:
                if not st.session_state.get('quiz_completed', False):
                    # Current question
                    current = st.session_state.current_q
                    total = len(st.session_state.quiz)
                    question_data = st.session_state.quiz[current]
                    
                    # Progress
                    progress = (current + 1) / total
                    st.progress(progress)
                    st.write(f"**Question {current + 1} of {total}**")
                    
                    # Question display
                    st.markdown(f"""
                    <div class="quiz-question">
                        <h4>{question_data['question']}</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Options
                    selected = st.radio(
                        "Choose your answer:",
                        question_data['options'],
                        key=f"q_{current}"
                    )
                    
                    # Buttons
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        if st.button("💡 Hint"):
                            st.info(f"**Context:** {question_data['explanation']}")
                    
                    with col2:
                        if current > 0 and st.button("◀ Previous"):
                            st.session_state.current_q -= 1
                            st.rerun()
                    
                    with col3:
                        if st.button("💾 Save Answer"):
                            st.session_state.user_answers[current] = selected
                            
                            if selected == question_data['correct']:
                                st.success("✅ Correct!")
                            else:
                                st.error("❌ Incorrect!")
                                st.write(f"**Correct answer:** {question_data['correct']}")
                    
                    with col4:
                        if current < total - 1:
                            if st.button("Next ▶"):
                                st.session_state.current_q += 1
                                st.rerun()
                        else:
                            if st.button("🏁 Finish"):
                                st.session_state.quiz_completed = True
                                st.rerun()
                
                else:
                    # Results
                    correct_count = 0
                    total_questions = len(st.session_state.quiz)
                    
                    for i, q in enumerate(st.session_state.quiz):
                        if st.session_state.user_answers.get(i) == q['correct']:
                            correct_count += 1
                    
                    score_percent = (correct_count / total_questions) * 100
                    
                    st.markdown(f"""
                    <div class="score-display">
                        <h2>🏆 Quiz Complete!</h2>
                        <h3>Score: {correct_count}/{total_questions} ({score_percent:.1f}%)</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if score_percent >= 80:
                        st.balloons()
                        st.success("🌟 Excellent! You've mastered this material!")
                    elif score_percent >= 60:
                        st.success("👍 Good job! Keep it up!")
                    else:
                        st.warning("📚 Keep studying! You'll get it next time!")
                    
                    # Detailed results
                    with st.expander("📊 View Detailed Results"):
                        for i, q in enumerate(st.session_state.quiz):
                            user_ans = st.session_state.user_answers.get(i, "No answer")
                            is_correct = user_ans == q['correct']
                            
                            st.write(f"**Q{i+1}:** {q['question']}")
                            st.write(f"Your answer: {user_ans} {'✅' if is_correct else '❌'}")
                            if not is_correct:
                                st.write(f"Correct: {q['correct']}")
                            st.write("---")
                    
                    if st.button("🔄 New Quiz"):
                        del st.session_state.quiz
                        del st.session_state.current_q
                        del st.session_state.user_answers
                        del st.session_state.quiz_completed
                        st.rerun()

if __name__ == "__main__":
    main()
