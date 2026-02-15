from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from pathlib import Path

def create_sample_ehr(output_path):
    c = canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "METROPOLITAN MEDICAL CENTER - PATIENT CLINICAL SUMMARY")
    
    # Patient Info
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 80, "PATIENT INFORMATION")
    c.setFont("Helvetica", 10)
    c.drawString(50, height - 95, "Name: Sarah Miller")
    c.drawString(50, height - 110, "DOB: 05/12/1978")
    c.drawString(50, height - 125, "Patient ID: MMC-992384")
    
    # Clinical History Section
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 160, "CLINICAL HISTORY & DIAGNOSES")
    
    history_text = [
        "Primary Diagnosis: Type 2 Diabetes Mellitus with related neuropathy.",
        "Cardiovascular: Patient has a history of uncontrolled Hypertension (HTN) and",
        "chronic high blood pressure. Recent cardiac evaluation suggests stable CHD.",
        "Respiratory: Diagnosed with bronchial asthma since childhood; uses an albuterol inhaler.",
        "Neurological: No history of stroke or seizures noted.",
        "Surgical: Appendectomy in 1995.",
        "Social History: Former smoker (10 pack-year history). Occasional alcohol use.",
        "Obesity: BMI currently 32.5 kg/m2 (Obese Class I)."
    ]
    
    y = height - 180
    c.setFont("Helvetica", 10)
    for line in history_text:
        c.drawString(50, y, line)
        y -= 15
        
    # Lab Results
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y - 20, "RECENT LABS")
    y -= 40
    c.setFont("Helvetica", 10)
    c.drawString(50, y, "HbA1c: 7.8% (Elevated glucose control)")
    c.drawString(50, y - 15, "Serum Creatinine: 0.9 mg/dL")
    
    # Medications
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y - 50, "ACTIVE MEDICATIONS")
    y -= 70
    c.setFont("Helvetica", 10)
    c.drawString(50, y, "- Metformin 1000mg BID")
    c.drawString(50, y - 15, "- Lisinopril 20mg Daily (for htn)")
    c.drawString(50, y - 30, "- Salbutamol / Albuterol Inhaler (for asthma)")
    
    c.showPage()
    c.save()
    print(f"Sample EHR PDF generated at: {output_path}")

if __name__ == "__main__":
    sample_dir = Path("data/samples")
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_file = sample_dir / "sample_ehr_sarah_miller.pdf"
    create_sample_ehr(out_file)
