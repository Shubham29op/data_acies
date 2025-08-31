#!/usr/bin/env python3
"""
Flask API for RAG Pipeline - Incident Resolution System
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from datetime import datetime
import logging
import os
import torch
from dotenv import load_dotenv


# Import our RAG pipeline components
# Assuming these custom modules exist in the project structure
from rag_pipeline import RAGPipeline
from llm_integration import GeminiLLM
from summarize_shubham import IncidentSummarizer

# Load environment variables from a .env file
load_dotenv()

# Configure logging to provide informative output
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing for all routes

# Global variables to hold the initialized services
rag_pipeline = None
llm = None
summarizer = None

def initialize_services():
    """
    Initialize RAG pipeline, LLM, and Summarizer services.
    This function is called once at startup.
    """
    global rag_pipeline, llm, summarizer
    
    try:
        # Initialize RAG pipeline for classification and article retrieval
        logger.info("Initializing RAG Pipeline...")
        rag_pipeline = RAGPipeline()
        logger.info("✅ RAG Pipeline initialized successfully")
        
        # Initialize Gemini LLM for generating intelligent responses
        logger.info("Initializing Gemini LLM...")
        llm = GeminiLLM()
        logger.info("✅ Gemini LLM initialized successfully")
        
        # Initialize Incident Summarizer with proper error handling
        logger.info("Initializing Incident Summarizer...")
        model_path = os.path.join(os.getcwd(), 'models', 'incident_summarizer')
        
        if os.path.exists(model_path):
            try:
                summarizer = IncidentSummarizer(model_path)
                logger.info("✅ Incident Summarizer initialized successfully")
            except Exception as e:
                logger.error(f"❌ Error initializing summarizer from model path: {e}")
                summarizer = None
        else:
            # Fallback for CPU-specific model name from the second script
            cpu_model_path = "models/incident_summarizer_cpu"
            if os.path.exists(cpu_model_path):
                 try:
                    summarizer = IncidentSummarizer(cpu_model_path)
                    logger.info(f"✅ Incident Summarizer initialized successfully from fallback path: {cpu_model_path}")
                 except Exception as e:
                    logger.error(f"❌ Error initializing summarizer from fallback model path: {e}")
                    summarizer = None
            else:
                 logger.warning("⚠️ Summarizer model not found at primary or fallback paths.")
                 summarizer = None
        
        return True
    except Exception as e:
        logger.error(f"❌ A critical error occurred during service initialization: {e}")
        return False

@app.route('/', methods=['GET'])
def index():
    """Serve the main HTML frontend for the application."""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint to verify the status of the server and its services.
    """
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "rag_pipeline": rag_pipeline is not None,
            "llm": llm is not None,
            "summarizer": summarizer is not None
        }
    })

@app.route('/classify', methods=['POST'])
def classify_incident():
    """Classify an incident based on its description."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        classification = rag_pipeline.classify_incident(incident_text)
        
        return jsonify({
            "incident_text": incident_text,
            "classification": classification,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in /classify endpoint: {e}")
        return jsonify({"error": "An internal error occurred during classification."}), 500

@app.route('/search', methods=['POST'])
def search_articles():
    """Search for relevant knowledge articles based on an incident description."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        category = data.get('category')
        top_k = data.get('top_k', 5)
        
        # If a category is not provided, classify the incident first
        if not category:
            classification = rag_pipeline.classify_incident(incident_text)
            category = classification['category']
        
        articles = rag_pipeline.retrieve_relevant_articles(incident_text, category, top_k)
        
        return jsonify({
            "incident_text": incident_text,
            "category": category,
            "articles": articles,
            "count": len(articles),
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in /search endpoint: {e}")
        return jsonify({"error": "An internal error occurred during article search."}), 500

@app.route('/resolve', methods=['POST'])
def resolve_incident():
    """Resolve an incident using the full RAG pipeline."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        data = request.get_json()
        if not data or 'incident_text' not in data:
            return jsonify({"error": "incident_text is required"}), 400
        
        incident_text = data['incident_text']
        top_k = data.get('top_k', 5)
        use_llm = data.get('use_llm', True) if llm else False
        
        # Step 1: Classify the incident
        classification = rag_pipeline.classify_incident(incident_text)
        
        # Step 2: Retrieve relevant knowledge articles
        articles = rag_pipeline.retrieve_relevant_articles(
            incident_text,
            classification['category'],
            top_k
        )
        
        # Step 3: Generate a resolution, using the LLM if available and requested
        resolution, response_method = "", "fallback"
        if use_llm and articles:
            try:
                solution = llm.generate_response(
                    incident_description=incident_text,
                    classification=classification,
                    relevant_articles=articles
                )
                resolution = solution.get('response', '')
                response_method = "gemini_llm"
            except Exception as e:
                logger.warning(f"LLM generation failed, using fallback: {e}")
                resolution = _generate_fallback_response(incident_text, classification, articles)
        else:
            resolution = _generate_fallback_response(incident_text, classification, articles)

        return jsonify({
            "incident_text": incident_text,
            "classification": classification,
            "relevant_articles": articles,
            "resolution": resolution,
            "response_method": response_method,
            "llm_available": llm is not None,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in /resolve endpoint: {e}")
        return jsonify({"error": "An internal error occurred during resolution."}), 500

def _generate_fallback_response(incident_text, classification, articles):
    """Generate a structured fallback response when the LLM is not used."""
    if not articles:
        return f"Incident classified as {classification['category']} - {classification['subcategory']}. No relevant knowledge articles found. Please escalate to the appropriate support team."
    
    best_article = articles[0]
    summary = best_article['metadata'].get('summary', 'No summary available.')
    resolution_steps = best_article['metadata'].get('resolution_steps', 'No specific steps are available.')
    
    return (
        f"Subject: Re: {incident_text}\n\n"
        "Dear User,\n\n"
        f"Thank you for reporting this incident. Your issue has been classified as {classification['category']} - {classification['subcategory']}.\n\n"
        "Based on our knowledge base, here is the most relevant information:\n\n"
        f"**Summary:** {summary}\n\n"
        f"**Suggested Resolution Steps:** {resolution_steps}\n\n"
        "If these steps do not resolve your issue, please reply for further assistance.\n\n"
        "Best regards,\nIT Support Team"
    )

@app.route('/articles', methods=['GET'])
def get_articles_info():
    """Get metadata about the knowledge base, such as the total article count."""
    if not rag_pipeline:
        return jsonify({"error": "RAG Pipeline not initialized"}), 503
    
    try:
        count = rag_pipeline.collection.count()
        return jsonify({
            "total_articles": count,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error getting articles info: {e}")
        return jsonify({"error": "An internal error occurred while fetching article info."}), 500

@app.route('/summarize', methods=['POST'])
def summarize_incident():
    """Summarize the provided incident text."""
    if not summarizer:
        return jsonify({'error': 'Summarizer service is not initialized or available'}), 503
        
    try:
        data = request.get_json()
        incident_text = data.get("incident_text") or data.get("text")
        
        if not incident_text or not incident_text.strip():
            return jsonify({'error': 'Missing or empty text/incident_text in request body'}), 400
            
        summary = summarizer.summarize(incident_text)
        if not summary or not summary.strip():
            return jsonify({'error': 'Failed to generate a valid summary'}), 500
            
        return jsonify({
            'original_text': incident_text,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        })
        
    except torch.cuda.OutOfMemoryError:
        logger.error("GPU out of memory while summarizing incident.")
        return jsonify({'error': 'Server is temporarily unable to process this request due to resource constraints'}), 503
        
    except Exception as e:
        logger.error(f"Error in /summarize endpoint: {e}")
        return jsonify({'error': 'An internal server error occurred during summarization'}), 500

# Custom error handlers for a consistent API response format
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    # Initialize all services before starting the server
    if initialize_services():
        logger.info("🚀 Starting Flask API server...")
        logger.info("📋 Available endpoints:")
        logger.info("  GET  /           - Web frontend")
        logger.info("  GET  /health     - Health check")
        logger.info("  POST /classify   - Classify incident")
        logger.info("  POST /search     - Search knowledge articles")
        logger.info("  POST /resolve    - Full incident resolution")
        logger.info("  GET  /articles   - Knowledge base info")
        logger.info("  POST /summarize  - Summarize incident text")
        
        # Get port from environment variable or use 5000 as a default
        port = int(os.environ.get('PORT', 5000))
        
        # Run the Flask application
        app.run(
            host='0.0.0.0',
            port=port,
            debug=False  # Set to True only for development
        )
    else:
        logger.error("❌ Failed to initialize critical services. Server will not start.")
        exit(1)
