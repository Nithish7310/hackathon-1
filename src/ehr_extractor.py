"""
EHR/EMR Document Extraction Module
Extracts structured medical history data from uploaded PDF documents.
"""

import re
from pathlib import Path

try:
    import PyPDF2
    PDF_LIBRARY = 'PyPDF2'
except ImportError:
    try:
        import pdfplumber
        PDF_LIBRARY = 'pdfplumber'
    except ImportError:
        PDF_LIBRARY = None

from src.config import HISTORY_OPTIONS

def extract_text_from_pdf(file_path):
    """Extract raw text from PDF file."""
    if PDF_LIBRARY is None:
        return "PDF extraction library not available. Install PyPDF2 or pdfplumber."
    
    text = ""
    
    if PDF_LIBRARY == 'PyPDF2':
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"
    
    elif PDF_LIBRARY == 'pdfplumber':
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"
    
    return text.lower()  # Convert to lowercase for easier matching

def parse_medical_history(text):
    """
    Parse medical history from extracted text using pattern matching.
    Returns a list of detected conditions from HISTORY_OPTIONS.
    """
    detected_conditions = []
    
    # Define patterns for each condition
    patterns = {
        'diabetes': r'\b(diabetes|diabetic|dm|type\s*[12]|hyperglycemia|insulin|glucose)\b',
        'hypertension': r'\b(hypertension|htn|high\s*blood\s*pressure|elevated\s*bp)\b',
        'asthma': r'\b(asthma|bronchial|wheezing|inhaler)\b',
        'heart_disease': r'\b(heart\s*disease|cardiac|coronary|chd|cad|myocardial|angina|heart\s*attack|mi)\b',
        'kidney_disease': r'\b(kidney|renal|nephro|ckd|dialysis|esrd)\b',
        'copd': r'\b(copd|chronic\s*obstructive|emphysema|chronic\s*bronchitis)\b',
        'cancer': r'\b(cancer|carcinoma|malignancy|tumor|oncology|chemo|radiation\s*therapy|metastasis)\b',
        'stroke': r'\b(stroke|cva|cerebrovascular|tia|brain\s*attack)\b',
        'thyroid_disorder': r'\b(thyroid|hypothyroid|hyperthyroid|tsh|goiter|graves|hashimoto)\b',
        'liver_disease': r'\b(liver|hepatic|cirrhosis|hepatitis|jaundice)\b',
        'depression': r'\b(depression|depressive|major\s*depressive|mdd)\b',
        'anxiety_disorder': r'\b(anxiety\s*disorder|gad|panic\s*disorder|phobia|ocd)\b',
        'arthritis': r'\b(arthritis|arthritic|joint\s*inflammation|rheumatoid|osteoarthritis|ra)\b',
        'obesity': r'\b(obesity|obese|bmi\s*[3-9][0-9]|overweight|morbid\s*obesity)\b',
        'smoking': r'\b(smok|tobacco|cigarette|nicotine|pack\s*year)\b',
        'alcohol_use': r'\b(alcohol|ethanol|drinking|etoh|alcoholism|substance\s*abuse)\b'
    }
    
    # Check each pattern against the text
    for condition, pattern in patterns.items():
        if condition in HISTORY_OPTIONS and re.search(pattern, text):
            detected_conditions.append(condition)
    
    return detected_conditions

def extract_and_parse_ehr(file_path):
    """
    Main function to extract and parse EHR/EMR document.
    Returns:
        tuple: (list of detected medical history conditions, error_message or None)
    """
    # Extract text from PDF
    text = extract_text_from_pdf(file_path)
    
    if text.startswith("Error") or text.startswith("PDF extraction"):
        return [], text
    
    if not text.strip():
        return [], "Document is empty or no readable text found."
    
    # Parse medical history
    conditions = parse_medical_history(text)
    
    return conditions, None
