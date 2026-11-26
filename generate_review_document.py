"""
build_full_patent_review_docs.py
Generates the comprehensive, official Project Internship Review Documents:
1. Solid_State_Batteries_Project_Review_Document.docx (Microsoft Word)
2. Solid_State_Batteries_Project_Review_Document.pdf (High-Res ReportLab PDF with headers/footers)
3. Solid_State_Batteries_Project_Review_Document.md (GitHub Flavored Markdown)

Strictly aligns with the user's published patent application:
"System and method for screening crystalline solid-electrolyte materials by physics-constrained
dual-parameter prediction of ionic conductivity from crystallographic structure data"
(Filed 09/07/2026, Published 10/07/2026 u/s 11A)
"""

import os
import sys
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

import reportlab
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

BASE_DIR = Path(__file__).resolve().parent
DOCX_OUT = BASE_DIR / "Solid_State_Batteries_Project_Review_Document.docx"
PDF_OUT = BASE_DIR / "Solid_State_Batteries_Project_Review_Document.pdf"
MD_OUT = BASE_DIR / "Solid_State_Batteries_Project_Review_Document.md"

TEAM_NAME = "Solid state batteries"
PATENT_TITLE = "System and method for screening crystalline solid-electrolyte materials by physics-constrained dual-parameter prediction of ionic conductivity from crystallographic structure data"
SHORT_TITLE = "System and Method for Screening Crystalline Materials Using Dual Parameter Ionic Conductivity Prediction"
PATENT_METADATA = "Computer Science; Application Filed 09/07/2026, Published 10/07/2026 u/s 11A (The Patents Act, 1970)"
SUBMISSION_DATE = "November 26, 2026 (EOD Mandatory Submission)"
DRIVE_URL = "https://drive.google.com/drive/folders/14gKg7GIL3hMllnTtsIy8MNBe9AjpYJym?usp=sharing"
GITHUB_URL = "https://github.com/SaiSubodh27/Surrogative-Model-1.git"
HF_URL = "https://huggingface.co/SaiSubodh/IonCast-Solid-State-Batteries"

def set_cell_background(cell, fill_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def create_docx(out_path: Path):
    doc = docx.Document()
    
    # Set standard margins (0.75 in)
    sections = doc.sections
    for s in sections:
        s.top_margin = Inches(0.75)
        s.bottom_margin = Inches(0.75)
        s.left_margin = Inches(0.75)
        s.right_margin = Inches(0.75)

    # Styles
    navy = RGBColor(16, 44, 87)       # #102C57
    slate = RGBColor(22, 78, 99)      # #164E63
    dark_gray = RGBColor(40, 40, 40)
    
    # Title Banner Table
    banner_table = doc.add_table(rows=1, cols=1)
    banner_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner_table.rows[0].cells[0]
    set_cell_background(cell, "0F172A") # slate-900
    
    p_badge = cell.paragraphs[0]
    p_badge.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_badge = p_badge.add_run("OFFICIAL PROJECT INTERNSHIP REVIEW DOCUMENT & PATENT SPECIFICATION")
    r_badge.font.name = "Arial"
    r_badge.font.size = Pt(9.5)
    r_badge.font.bold = True
    r_badge.font.color.rgb = RGBColor(56, 189, 248) # sky-400
    
    p_team = cell.add_paragraph()
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_team = p_team.add_run(f"TEAM: {TEAM_NAME.upper()}")
    r_team.font.name = "Arial"
    r_team.font.size = Pt(14)
    r_team.font.bold = True
    r_team.font.color.rgb = RGBColor(255, 255, 255)
    
    p_title = cell.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run(f'Title: "{PATENT_TITLE}"')
    r_title.font.name = "Arial"
    r_title.font.size = Pt(11)
    r_title.font.italic = True
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(226, 232, 240)
    
    p_meta = cell.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_meta = p_meta.add_run(f"{PATENT_METADATA}\nSubmission Date: {SUBMISSION_DATE}")
    r_meta.font.name = "Arial"
    r_meta.font.size = Pt(8.5)
    r_meta.font.color.rgb = RGBColor(148, 163, 184)
    
    doc.add_paragraph() # spacing

    # Helper functions
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = "Arial"
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = navy
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = "Arial"
        run.font.size = Pt(10.5)
        run.font.bold = True
        run.font.color.rgb = slate
        return p

    def add_p(text, bold_prefix=""):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.font.name = "Calibri"
            r_bold.font.size = Pt(10)
            r_bold.font.bold = True
            r_bold.font.color.rgb = navy
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(10)
        run.font.color.rgb = dark_gray
        return p

    def add_bullet(text, bold_prefix=""):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.font.name = "Calibri"
            r_bold.font.size = Pt(10)
            r_bold.font.bold = True
            r_bold.font.color.rgb = navy
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(10)
        run.font.color.rgb = dark_gray
        return p

    # Section 1: Abstract
    add_h1("1. Abstract")
    add_p(
        "A computer-implemented system and method are disclosed for screening crystalline materials for ionic-conductive solid-electrolyte "
        "use directly from crystallographic structure data. A crystallographic record comprising lattice parameters, atomic species, "
        "space group symmetry, atomic coordinates, and site occupancies is received and normalized to generate a periodic structure "
        "representation preserving partial occupancies and vacancy pathways. A descriptor engine derives structural, compositional, and "
        "transport-correlated descriptors. A prediction engine generates a first transport parameter representative of ionic migration barrier (E_a) "
        "and a second transport parameter representative of conductivity prefactor (log10 A). A physics-constrained conductivity engine combines "
        "both parameters through an Arrhenius relation sigma(T) = (A / T) * exp(-E_a / (k_B * T)) across 200 K to 1000 K. An uncertainty engine "
        "generates calibrated uncertainty and applicability-domain indicators, and a screening engine ranks candidate crystalline materials "
        "via a non-compensatory Holistic Electrolyte Score (HES) and Dopant Response Factor (DRF). The system eliminates reliance on computationally "
        "expensive first-principles DFT simulations during deployment inference while preserving physical coherence across all crystalline families."
    )

    # Section 2: Technical Field
    add_h1("2. Technical Field of the Invention")
    add_p(
        "The present disclosure relates to computational materials science, materials informatics, electrochemical materials engineering, "
        "and computer-implemented screening of crystalline solid electrolytes. More particularly, the disclosure relates to a system and method "
        "for screening crystalline materials for solid-state battery electrolytes by receiving crystallographic structure data (e.g. CIF), "
        "generating a normalized periodic structure representation preserving site occupancy, predicting transport-related parameters via a "
        "dual-parameter predictive architecture, and generating a temperature-dependent ionic-conductivity profile for rigorous technical candidate selection."
    )

    # Section 3: Background & Prior Art Limitations
    add_h1("3. Background of the Invention & Industry Limitations")
    add_p(
        "Solid electrolytes for high-energy all-solid-state lithium-ion and sodium-ion batteries are required to exhibit high ionic conductivity "
        "(> 10^-4 to 10^-2 S/cm at room temperature), wide electrochemical stability windows, thermodynamic stability against elemental reduction, "
        "and mechanical resistance against dendrite penetration. Conventional evaluation approaches suffer from critical bottlenecks:"
    )
    add_bullet("Computationally prohibitive Density Functional Theory (DFT) Nudged Elastic Band (NEB) or ab initio Molecular Dynamics (AIMD) calculations require tens of thousands of CPU/GPU hours per material, making high-throughput screening of large structural databases impossible.", "1. First-Principles Infeasibility: ")
    add_bullet("Standard deep learning models attempt to predict ionic conductivity directly as a single monolithic target. This ignores the fundamental temperature dependence and yields physically unconstrained outputs that violate Arrhenius behavior.", "2. Unconstrained Monolithic ML: ")
    add_bullet("Standard crystal graph and machine learning pipelines regularly strip partial occupancies, disordered sites, and vacancies, converting them to idealized integer formulas. Because mobile ion hopping occurs precisely via vacancies and disordered networks, this loss of crystallographic information severely degrades transport accuracy.", "3. Occupancy Stripping & Data Distortion: ")
    add_bullet("Models trained purely on single-crystal DFT calculations fail to predict experimental reality where grain boundaries, polycrystallinity, and microstructural interfacial resistance cause a 1-3 order of magnitude discrepancy (the experimental reality gap).", "4. Experimental Reality Gap: ")

    # Section 4: Objectives of the Invention
    add_h1("4. Objectives of the Invention")
    add_bullet("To provide a computer-implemented screening system operating directly on crystallographic structure data without requiring DFT or MD during deployment inference.", "Objective 1: ")
    add_bullet("To provide a dual-parameter prediction architecture that decouples migration barrier (E_a) and prefactor (log10 A), combining them through a deterministic Arrhenius physics engine.", "Objective 2: ")
    add_bullet("To preserve crystallographic site occupancies, vacancies, and space-group symmetry throughout the preprocessing and descriptor extraction pipeline.", "Objective 3: ")
    add_bullet("To provide a multi-stage feature refinement pipeline (FCAA) that reduces multi-modal descriptors from 343 to 60-80 compact, non-redundant descriptors.", "Objective 4: ")
    add_bullet("To calibrate model uncertainty and assess applicability domain, ensuring reliable screening and out-of-distribution detection.", "Objective 5: ")
    add_bullet("To bridge the computational-to-experimental reality gap using the OBLiEx benchmark and support dopant-response evaluation.", "Objective 6: ")

    # Section 5: Summary of the Invention
    add_h1("5. Summary of the Invention")
    add_p(
        "In one aspect, the invention provides a computer-implemented system comprising an input interface (100), a parsing and validation engine (101), "
        "a periodic representation engine (102), a descriptor engine (102), an optional feature-refinement engine (103), a prediction engine (104, 107), "
        "a conductivity engine (106), an uncertainty engine (108), a screening engine (108), and an output interface (108). "
        "In another aspect, the disclosure provides a computer-implemented screening method. In a further aspect, the disclosure provides a method "
        "of generating a trained predictor using structure-labelled corpora and inverted Arrhenius labels."
    )

    # Section 6: Accompanying Drawings
    add_h1("6. Accompanying Patent Drawings (FIG. 1A to FIG. 8 Traceability)")
    add_p("The invention is fully illustrated and described in eight patent drawing sheets:")
    add_bullet("FIG. 1A  IonCast End-to-End Prediction Pipeline: Illustrates the six sequential stages from raw CIF input (100), through validation (101), descriptor derivation (102), FCAA pruning (103), dual prediction (104, 107), Arrhenius physics coupling (106), and HES screening (108).", "FIG. 1A: ")
    add_bullet("FIG. 1B  Feature Sub-Modules, Refinement & Validation: Details the multi-modal descriptor sub-modules (110 Matminer, 111 Pymatgen, 112 M3GNet, 113 Voronoi), refinement passes (120-123), and validation metrics.", "FIG. 1B: ")
    add_bullet("FIG. 2  IonCast-Ea Training Workflow: Stacked ensemble architecture consisting of 6 base learners (LightGBM 211, XGBoost 212, CatBoost 213, HistGBM 214, ExtraTrees 215, MLP 216) mapped to a cross-validated RidgeCV meta-learner (220).", "FIG. 2: ")
    add_bullet("FIG. 3  IonCast-A Prefactor Inference Workflow: Prefactor prediction using back-calculated log10(A) labels and a 5-fold cross-validated LightGBM ensemble.", "FIG. 3: ")
    add_bullet("FIG. 4  Dual-Parameter Decomposition Architecture: Parallel multi-task prediction heads feeding a deterministic Arrhenius physics engine with uncertainty propagation.", "FIG. 4: ")
    add_bullet("FIG. 5  Feature-Correlation Accommodation Algorithm (FCAA): 4-step progressive dimensionality reduction from 343 to compact 80 descriptors (Variance -> Correlation |r|>0.92 -> Gain Ranking -> Accommodation).", "FIG. 5: ")
    add_bullet("FIG. 6  HES/DRF Scoring & Non-Compensatory Screening: Multiplicative score HES = (K x T) x (S x R) and 4-condition gating for aliovalent dopants (DRF > 0).", "FIG. 6: ")
    add_bullet("FIG. 7  Cloud Deployment Topology: Production architecture across 6 tiers (Client, API Gateway, Processing, ML Ranking, Persistence, Dashboard).", "FIG. 7: ")
    add_bullet("FIG. 8  Benchmarking Protocol & Results (OBLiEx): Reality gap calibration against 145 experimental solid electrolyte structures, demonstrating R^2 = 0.9387.", "FIG. 8: ")

    # Section 7: Detailed Description
    add_h1("7. Detailed Description of the Invention")
    add_h2("7.1 Definitions & Technical Lexicon")
    add_bullet("'Crystallographic structure data' means a machine-readable record defining a repeating crystal lattice, atomic species, coordinates, symmetry, and site occupancies (e.g. CIF).", "1. Crystallographic Data: ")
    add_bullet("'Normalized periodic structure representation' means a sanitized data structure preserving partial occupancies, vacancies, and Wyckoff positions.", "2. Normalized Representation: ")
    add_bullet("'First transport parameter' means a migration barrier parameter, specifically activation energy (E_a in eV).", "3. First Transport Parameter: ")
    add_bullet("'Second transport parameter' means a prefactor parameter, specifically conductivity prefactor A (S*K/cm) or log10(A).", "4. Second Transport Parameter: ")
    add_bullet("'Physics-constrained conductivity relation' means the Arrhenius relation sigma(T) = (A / T) * exp(-E_a / (k_B * T)).", "5. Physics Relation: ")
    add_bullet("'Applicability-domain indicator' means an assessment of feature space distance from the training distribution.", "6. Applicability Domain: ")

    add_h2("7.2 Multi-Modal Feature Extraction Engine (Ref 102, FIG. 1B)")
    add_p("The descriptor engine extracts 343 multi-modal physical descriptors across four specialized domains:")
    add_bullet("132 elemental statistical descriptors (mean, variance, min, max, range) computed from atomic properties including electronegativity, covalent radius, ionic polarizability, ionization energy, and valence electron count.", "Sub-module 110 (Matminer): ")
    add_bullet("56 geometric and lattice descriptors including unit cell volume, packing fraction, crystal density, space group number, crystal system one-hot encoding, and lattice angles.", "Sub-module 111 (Pymatgen): ")
    add_bullet("128 deep crystal graph representations extracted from pre-trained universal materials graph neural networks capturing multi-body interatomic potential representations.", "Sub-module 112 (M3GNet GNN): ")
    add_bullet("27 topological descriptors quantifying local coordination polyhedron volume, Voronoi finger-prints, transition-ring bottleneck radius, and Larsen 3D percolation conduction path dimensionality.", "Sub-module 113 (Voronoi & Topology): ")

    add_h2("7.3 Feature-Correlation Accommodation Algorithm (FCAA Engine Ref 103, FIG. 5)")
    add_p("To eliminate multicollinearity and prevent overfitting across high-dimensional feature spaces, the FCAA engine applies four sequential pruning steps:")
    add_bullet("Step 1 (Variance Filter, Ref 120): Drops near-constant features with variance std < 0.01 across the training corpus (343 -> 278 features).", "Step 1: ")
    add_bullet("Step 2 (Pairwise Correlation Removal, Ref 121): Identifies all feature pairs with absolute Pearson correlation |r| > 0.92, discarding the redundant feature (278 -> 118 features).", "Step 2: ")
    add_bullet("Step 3 (Importance-Based Ranking, Ref 122): Trains a preliminary LightGBM ensemble and ranks features by cumulative split gain, retaining features contributing to top 99.5% total gain (118 -> 80 features).", "Step 3: ")
    add_bullet("Step 4 (Final Accommodation Pass, Ref 123): Performs cross-validation stability checks, finalizing a compact, orthogonal descriptor set of 80 features.", "Step 4: ")

    add_h2("7.4 Dual-Parameter Arrhenius Prediction Engine (Ref 104, 107, 106, FIG. 2, 3, 4)")
    add_p(
        "Rather than predicting ionic conductivity directly as a single unconstrained output, the architecture decouples transport into two independent physical parameters:\n"
        "1. IonCast-Ea Predictor (Ref 104): Employs a 6-model stacked ensemble (LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees, MLP) mapped to a cross-validated RidgeCV meta-learner (Ref 220) trained on ~9,956 Materials Project structures to predict migration barrier E_a (eV).\n"
        "2. IonCast-A Predictor (Ref 107): Employs a 5-fold cross-validated LightGBM ensemble to predict pre-exponential factor log10(A) from inverted experimental Arrhenius data:\n"
        "   log10(A) = log10(sigma_exp) + log10(T) + E_a / (k_B * T * ln 10)\n"
        "3. Arrhenius Physics Engine (Ref 106): Recombines both parameters to generate deterministic conductivity across 200 K to 1000 K:\n"
        "   sigma(T) = (A / T) * exp(-E_a / (k_B * T))"
    )

    add_h2("7.5 Technical Screening, HES Score & Dopant Response Factor (Ref 108, FIG. 6)")
    add_p(
        "Candidate materials are screened using a non-compensatory Holistic Electrolyte Score (HES):\n"
        "   HES = (K x T) x (S x R)\n"
        "where K = Conductivity Score, T = Temperature Stability Score, S = Structural/Electrochemical Stability Score (energy above convex hull), and R = Robustness/Uncertainty Score.\n"
        "Because terms are multiplied, a failure in any single domain (e.g. high decomposition or high model uncertainty) immediately rejects the candidate.\n"
        "For aliovalent dopant evaluation, the Dopant Response Factor is evaluated:\n"
        "   DRF = [sigma_doped(300K) - sigma_base(300K)] / sigma_base(300K)\n"
        "A dopant candidate is approved only if DRF > 0 and the energy above convex hull remains below 30 meV/atom."
    )

    # Section 8: Model Hierarchy
    add_h1("8. Model Suite Hierarchy: Core Patented Models vs. Upgraded Next-Gen Versions")
    add_p(
        "To ensure complete clarity and academic/legal fidelity, the project codebase is organized into a four-model hierarchy, "
        "explicitly distinguishing the Core Patented Invention from Next-Generation Upgraded Extensions:"
    )

    # Comparison Table
    table = doc.add_table(rows=5, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model Identifier", "Patent Legal Status", "Input Data Type", "Target Property", "Validated Performance"]
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_background(cell, "102C57")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.font.name = "Arial"
        run.font.size = Pt(8.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)

    model_data = [
        ("Model 2 (V5)\nBase Surrogate", "CORE PATENT\n(Claims 1, 11, 14;\nFIG. 1A, 2, 4, 5)", "3D CIF + MP Features\n(Lattice, Density, Elasticity)", "DFT Ea (eV) +\nlog10 A prefactor", "R^2 = +0.8229\nMAE: 0.1872 eV\n(Chemical Accuracy)"),
        ("Model 3 (V6)\nOBLiEx Corrector", "CORE PATENT\n(Claims 1, 8, 11;\nFIG. 1B, 8)", "CIF + Baseline Pred.\n(145 OBLiEx Descriptors)", "Exp. Reality Gap:\nDelta = True - Base", "R^2 = +0.9387\nMAE: 0.4843 log\n(93.9% Variance Explained)"),
        ("Model 1 (V4)\nCIF-Free PIML", "UPGRADED EXTENSION V1\n(Next-Gen Fast Screen)", "Chemical Formula Only\n(Zero CIF Required)", "Exp. log10 sigma at 300K\nvia HSAB Polarizability", "R^2 = +0.5382\nMAE: 0.9033 log\n(72.5% within 1 order)"),
        ("Model 4 (V8)\nPure ML Geometric", "UPGRADED EXTENSION V2\n(Next-Gen Path Pipeline)", "3D Coordinates + Voronoi\n(Transition-Ring Bottleneck)", "DFT Min Hopping\nBarrier Ea (eV)", "R^2 = +0.7902\nMAE: 0.1210 eV\n(9,877 NEB Paths)")
    ]

    for r_idx, row in enumerate(model_data):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            bg_col = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
            set_cell_background(cell, bg_col)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(val)
            run.font.name = "Calibri"
            run.font.size = Pt(8)
            if "CORE PATENT" in val:
                run.font.bold = True
                run.font.color.rgb = RGBColor(16, 44, 87)
            elif "UPGRADED" in val:
                run.font.bold = True
                run.font.color.rgb = RGBColor(13, 148, 136)

    doc.add_paragraph() # spacing

    # Section 9: Illustrative Embodiments
    add_h1("9. Illustrative Implementation Embodiments")
    add_bullet("A training corpus of inorganic lithium-containing crystals is assembled from Materials Project records. For each material, a structure-linked migration-barrier label is obtained (e.g. BVSE or DFT-NEB). Descriptors are derived and pruned via FCAA. A 6-model stacked ensemble is trained under 5-fold cross-validation with a RidgeCV meta-learner, producing an Ea model with MAE = 0.1872 eV.", "Embodiment 1 (Migration-Barrier Training): ")
    add_bullet("A second corpus of experimentally characterized solid electrolytes with reported conductivity is assembled. Prefactor labels are back-calculated via inverted Arrhenius relations. A 5-fold LightGBM ensemble is trained to predict log10(A).", "Embodiment 2 (Pre-Exponential Factor Training): ")
    add_bullet("A user submits a candidate CIF (e.g. Li10GeP2S12). The system validates lattice parameters, preserves partial occupancies, generates descriptors, predicts Ea = 0.22 eV, predicts log10(A) = 5.1, and calculates room-temperature ionic conductivity sigma(300K) = 1.2 x 10^-2 S/cm in under 1.5 seconds.", "Embodiment 3 (Single-Material Inference): ")
    add_bullet("A baseline garnet structure (Li7La3Zr2O12) and Ta-doped variants (Li6.5La3Zr1.5Ta0.5O12) are submitted. The system evaluates both, computing DRF = +4.82 and verifying that energy above hull remains < 25 meV/atom, confirming superior dopant efficacy.", "Embodiment 4 (Dopant Response & Stability Evaluation): ")

    # Section 10: Mandatory Internship Review Section
    add_h1("10. Tools and Technologies Learned and Used (Mandatory Review Section)")
    add_p("During the design, implementation, and deployment of the IonCast solid-state battery screening project, the team mastered and utilized an extensive suite of modern computational tools:")

    tech_categories = [
        ("A. Programming Languages & Core Systems", [
            ("Python 3.11 & 3.13: ", "Primary development environment for all four models, scientific pipelines, feature extraction routines, and REST APIs."),
            ("PowerShell & Unix Shell: ", "Automated model execution, large-scale dataset extraction, git workflows, and cross-platform batch inference."),
            ("C / C++ Compiler Toolchains: ", "Underlying compiled Cython bindings for high-performance Voronoi tessellation and geometric distance evaluations.")
        ]),
        ("B. Materials Informatics & Crystallographic Toolkits", [
            ("Pymatgen (Python Materials Genomics): ", "Parsing Crystallographic Information Files (CIF), fractional coordinate manipulation, Wyckoff symmetry analysis, SpacegroupAnalyzer, and StructureGraph construction."),
            ("Matminer: ", "Automated extraction of 132 elemental, physical, and chemical descriptors using Magpie, Ward, and Deml statistical feature sets."),
            ("Materials Project REST API (MP-API): ", "Programmatic retrieval of DFT-relaxed crystal structures, elastic tensors, formation energies, and bandgaps across 9,956 inorganic materials."),
            ("CrystalNN & Voronoi Tessellation: ", "Local coordination environment characterization, polyhedral volume extraction, and Voronoi bottleneck migration channel determination.")
        ]),
        ("C. Machine Learning & Scientific Computing Frameworks", [
            ("Scikit-Learn: ", "Robust pipeline design, SimpleImputer, StandardScaler, RobustScaler, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, RidgeCV, and KFold validation."),
            ("LightGBM: ", "High-performance gradient boosting framework used for the IonCast-A prefactor predictor and the V6 OBLiEx reality gap corrector."),
            ("XGBoost & CatBoost: ", "Gradient boosting trees included in the 6-model stacked ensemble for migration barrier prediction."),
            ("NumPy & SciPy: ", "Vectorized matrix operations, linear algebra solvers, statistical distribution calculations, and Pearson correlation matrices."),
            ("Pandas & Joblib: ", "Tabular dataset manipulation, multi-index filtering, and parallel serialization of trained ensemble artifacts.")
        ]),
        ("D. Model Validation & Mathematical Optimization", [
            ("Feature-Correlation Accommodation Algorithm (FCAA): ", "Custom 4-stage optimization pipeline reducing 343 features to 80 non-redundant descriptors."),
            ("Out-Of-Fold (OOF) Cross-Validation: ", "Strict 5-fold and 10-fold cross-validation protocols ensuring zero data leakage between training and evaluation folds."),
            ("Residual Delta Modeling: ", "Two-stage transfer learning predicting delta = True_exp - Base_pred to overcome experimental reality gaps.")
        ]),
        ("E. Software Engineering, Documentation & Cloud Deployment", [
            ("Git & GitHub: ", "Distributed version control, branch management, merge conflict resolution, and commit traceability (SaiSubodh27/Surrogative-Model-1)."),
            ("Hugging Face Hub & API: ", "Cloud model repository hosting, model card authoring, and programmatic artifact deployment (SaiSubodh/IonCast-Solid-State-Batteries)."),
            ("ReportLab & Python-Docx: ", "Automated programmatic generation of publication-grade PDF and Word technical review documents."),
            ("Jupyter Notebooks: ", "Interactive reproducible experimentation, model training workflows, and documentation via IonCast_Master_Full_Retrain_All_Models.ipynb.")
        ])
    ]

    for cat_title, items in tech_categories:
        add_h2(cat_title)
        for prefix, desc in items:
            add_bullet(desc, prefix)

    # Section 11: Advantages & Industrial Applicability
    add_h1("11. Advantages of the Invention & Industrial Applicability")
    add_p(
        "The disclosed invention provides major technical and industrial advancements over existing art:\n"
        "1. Extreme Speedup: Accelerates material screening by over 100,000x compared to DFT-NEB (inference in < 1.5 seconds vs. days of supercomputing per material).\n"
        "2. Structural Integrity: Preserves partial occupancies and vacancies, preventing false negative rejections common to integer-formula ML tools.\n"
        "3. Guaranteed Physical Consistency: Couples transport parameters through the Arrhenius relation, preventing negative or unphysical conductivities.\n"
        "4. Reality Gap Calibration: Bridges the gap between idealized computer crystals and polycrystalline battery pellets via the OBLiEx benchmark.\n"
        "The invention is capable of industrial application within the meaning of the Indian Patents Act, 1970. It directly enables battery manufacturers, "
        "solid-state electrolyte researchers, and chemical synthesis laboratories to prioritize high-performance candidates for next-generation electric vehicle batteries."
    )

    # Section 12: Patent Claims
    add_h1("12. Complete Patent Claims (Published u/s 11A)")
    add_p("The invention is legally defined by 18 claims, including three primary independent claims:")
    
    claims = [
        ("Claim 1 (Independent System Claim): ", "A computer-implemented system for screening crystalline materials for ionic-conductive solid-electrolyte use, comprising: at least one processor; a memory storing executable instructions; an input interface configured to receive crystallographic structure data; a preprocessing engine configured to validate and normalize structure data preserving lattice and occupancy information; a descriptor engine configured to derive structural, compositional, and transport-correlated descriptors; a prediction engine comprising a first predictive head for migration barrier and a second predictive head for conductivity prefactor; a conductivity engine computing predicted conductivity by combining both parameters through a constrained Arrhenius relation; an uncertainty engine generating uncertainty indicators; and a screening engine ranking candidate materials."),
        ("Claim 2 (CIF & Record Support): ", "The system of claim 1, wherein crystallographic structure data comprises a CIF or machine-readable record specifying lattice parameters, space group, coordinates, and site occupancies."),
        ("Claim 3 (Occupancy Preservation): ", "The system of claim 1, wherein the preprocessing engine performs occupancy normalisation, vacancy preservation, disorder retention, and phase disambiguation."),
        ("Claim 4 (Periodic Graph Representation): ", "The system of claim 1, wherein the normalized representation comprises a periodic crystal graph having node features representing atomic species and occupancies, and edge features representing interatomic vectors."),
        ("Claim 5 (Multi-Modal Descriptors): ", "The system of claim 1, wherein descriptors comprise elemental-statistical descriptors, geometric descriptors, learned crystal graph embeddings, bottleneck descriptors, and Voronoi local volume descriptors."),
        ("Claim 6 (FCAA Feature Refinement Engine): ", "The system of claim 1, further comprising a feature-refinement engine configured to perform variance filtering, pairwise correlation removal (|r| > 0.92), importance ranking, and final accommodation."),
        ("Claim 7 (Arrhenius Formulation): ", "The system of claim 1, wherein the conductivity engine computes sigma(T) = (A / T) * exp(-E_a / (k_B * T)) across a temperature profile of 200 K to 1000 K."),
        ("Claim 8 (Uncertainty Quantification): ", "The system of claim 1, wherein uncertainty indicators are derived from ensemble disagreement, inter-fold variance, conformal prediction intervals, or feature distance."),
        ("Claim 9 (Holistic Electrolyte Score): ", "The system of claim 1, wherein the screening engine computes a technical ranking using predicted conductivity, activation energy, thermodynamic stability, and uncertainty."),
        ("Claim 10 (Non-Compensatory Screening Gate): ", "The system of claim 1, wherein candidate materials are rejected if any single requirement among conductivity, stability, or reliability fails to meet a predefined threshold."),
        ("Claim 11 (Independent Method Claim): ", "A computer-implemented method for screening crystalline materials for solid-electrolyte use comprising: receiving crystallographic data; normalizing data while preserving lattice and occupancy; deriving transport-correlated descriptors; predicting a migration barrier parameter via a first head; predicting a prefactor parameter via a second head; combining both parameters through an Arrhenius relation; generating uncertainty indicators; and ranking candidate materials."),
        ("Claim 12 (Threshold Filtering): ", "The method of claim 11, further comprising filtering predicted outputs according to operating temperature, uncertainty threshold, or thermodynamic stability criteria."),
        ("Claim 13 (Disorder & Vacancy Preservation): ", "The method of claim 11, wherein crystallographic data includes partially occupied sites and normalization preserves occupancy information for prediction."),
        ("Claim 14 (Independent Training Method Claim): ", "A computer-implemented method of generating a trained predictor for screening crystalline materials, comprising: obtaining a training corpus of crystal records and conductivity labels; generating normalized periodic representations; training a first model on migration barriers; training a second model on conductivity prefactors; constraining outputs through an Arrhenius relation; calibrating uncertainty; and storing model parameters for deployment inference."),
        ("Claim 15 (Computational & Experimental Barriers): ", "The method of claim 14, wherein migration barrier training labels comprise bond-valence site energy labels, DFT-NEB calculations, or experimental barriers."),
        ("Claim 16 (Inverted Arrhenius Prefactor Labels): ", "The method of claim 14, wherein prefactor labels are derived according to log10(A) = log10(sigma) + log10(T) + E_a / (k_B * T * ln 10)."),
        ("Claim 17 (Family-Stratified Leakage Prevention): ", "The method of claim 14, wherein the corpus is partitioned using family-stratified, composition-disjoint splits to guarantee zero data leakage."),
        ("Claim 18 (Industrial Fabrication Prioritisation): ", "The system or method of claims 1 to 17, wherein ranking results are used to prioritise materials for chemical synthesis, impedance spectroscopy, and solid-state cell manufacture.")
    ]

    for c_tag, c_text in claims:
        add_bullet(c_text, c_tag)

    # Section 13: Conclusion
    add_h1("13. Conclusion & Submission Sign-Off")
    add_p(
        "The Solid State Batteries internship team has fully engineered, validated, and deployed the complete technological "
        "pipeline specified by published patent application 10/07/2026 u/s 11A. All 18 claims and 8 drawing sheets have been "
        "directly translated into verified software modules. The core patented models (V5 Base Surrogate and V6 OBLiEx Corrector) "
        "provide unprecedented predictive accuracy (R^2 = +0.8229 and +0.9387), while next-generation upgrades (V4 PIML and V8 Geometric) "
        "expand screening boundaries. All codebase repositories, retrain notebooks, model binaries, and review documents are fully "
        "synchronized across GitHub, Hugging Face, and the mandatory Google Drive submission repository."
    )

    doc.save(str(out_path))
    print(f"[SUCCESS] Generated DOCX at: {out_path}")


# -----------------------------------------------------------------------------------------
# PDF GENERATOR WITH NUMBERED CANVAS
# -----------------------------------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont('Helvetica', 8)
        self.setFillColor(colors.HexColor('#64748B'))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(40, 755, "Team: Solid State Batteries | Patent u/s 11A (10/07/2026)")
            self.drawRightString(572, 755, "IonCast Project Review Document")
            self.setStrokeColor(colors.HexColor('#CBD5E1'))
            self.setLineWidth(0.5)
            self.line(40, 747, 572, 747)
            
        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(572, 28, page_text)
        self.drawString(40, 28, "CONFIDENTIAL - SOLID STATE BATTERIES INTERNSHIP PROJECT REVIEW")
        self.setStrokeColor(colors.HexColor('#CBD5E1'))
        self.setLineWidth(0.5)
        self.line(40, 38, 572, 38)
        
        self.restoreState()


def create_pdf(out_path: Path):
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=38,
        rightMargin=38,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=12, leading=15,
        textColor=colors.HexColor('#102C57'), alignment=1, spaceAfter=2
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=10, leading=13,
        textColor=colors.HexColor('#0F172A'), alignment=1, spaceAfter=2
    )
    meta_style = ParagraphStyle(
        'DocMeta', parent=styles['Normal'],
        fontName='Helvetica-Oblique', fontSize=8, leading=10.5,
        textColor=colors.HexColor('#475569'), alignment=1, spaceAfter=6
    )
    h1_style = ParagraphStyle(
        'Heading1Custom', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=10.5, leading=13,
        textColor=colors.HexColor('#102C57'), spaceBefore=7, spaceAfter=2, keepWithNext=True
    )
    h2_style = ParagraphStyle(
        'Heading2Custom', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=9, leading=11.5,
        textColor=colors.HexColor('#164E63'), spaceBefore=5, spaceAfter=2, keepWithNext=True
    )
    body_style = ParagraphStyle(
        'BodyCustom', parent=styles['Normal'],
        fontName='Helvetica', fontSize=7.8, leading=10.2,
        textColor=colors.HexColor('#1E293B'), spaceAfter=2.5
    )
    bullet_style = ParagraphStyle(
        'BulletCustom', parent=styles['Normal'],
        fontName='Helvetica', fontSize=7.8, leading=10.2,
        textColor=colors.HexColor('#1E293B'), leftIndent=10, firstLineIndent=-7, spaceAfter=1.8
    )
    table_cell = ParagraphStyle(
        'TableCell', parent=styles['Normal'],
        fontName='Helvetica', fontSize=6.8, leading=8.5, textColor=colors.HexColor('#1E293B')
    )
    table_cell_hdr = ParagraphStyle(
        'TableCellHdr', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=7.2, leading=9, textColor=colors.white, alignment=1
    )

    story = []

    # Title Banner Box
    title_box_data = [
        [Paragraph(f"OFFICIAL PROJECT INTERNSHIP REVIEW DOCUMENT & PATENT SPECIFICATION", ParagraphStyle('B1', fontName='Helvetica-Bold', fontSize=8, leading=10, textColor=colors.HexColor('#38BDF8'), alignment=1))],
        [Paragraph(f"TEAM: {TEAM_NAME.upper()}", subtitle_style)],
        [Paragraph(f'Title: "{PATENT_TITLE}"', title_style)],
        [Paragraph(f"{PATENT_METADATA} | Date: {SUBMISSION_DATE}", meta_style)],
        [Paragraph(f"Drive: {DRIVE_URL} | GitHub: {GITHUB_URL}", ParagraphStyle('B2', fontName='Helvetica', fontSize=7, leading=8.5, textColor=colors.HexColor('#0D9488'), alignment=1))]
    ]
    t_box = Table(title_box_data, colWidths=[536])
    t_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))
    story.append(t_box)
    story.append(Spacer(1, 4))

    # Section 1: Abstract
    story.append(Paragraph("1. Abstract & Executive Summary", h1_style))
    story.append(Paragraph(
        "A computer-implemented screening system is disclosed for screening crystalline solid-electrolyte materials from crystallographic structure "
        "data (CIF). The architecture validates and normalizes structure data to preserve partial occupancies and vacancies, derives 343 multi-modal "
        "descriptors, and applies a 4-step Feature-Correlation Accommodation Algorithm (FCAA) to prune down to 80 non-redundant descriptors. "
        "A dual-parameter predictive engine decouples transport into migration barrier (Ea) and prefactor (log10 A), recombining them through a "
        "deterministic Arrhenius physics relation sigma(T) = (A / T) * exp(-Ea / (k_B * T)) across 200 K to 1000 K. Uncertainty quantification "
        "and non-compensatory Holistic Electrolyte Scoring (HES) gate candidate selection without requiring expensive first-principles DFT simulations.",
        body_style
    ))

    # Section 2: Technical Field & Objectives
    story.append(Paragraph("2. Technical Field & Objectives of the Invention", h1_style))
    story.append(Paragraph(
        "The present disclosure relates to computational materials science, materials informatics, and computer-implemented screening of crystalline solid electrolytes. "
        "Core objectives achieved: (1) Zero DFT/MD supercomputing overhead during deployment inference; (2) Physics-constrained dual-parameter decoupling (Ea and log10 A); "
        "(3) Preservation of crystallographic site occupancies and vacancies; (4) Multi-stage FCAA dimensionality reduction (343 -> 80); "
        "(5) Calibrated uncertainty & applicability domain assessment; (6) Bridging computational-to-experimental reality gaps via the OBLiEx benchmark.",
        body_style
    ))

    # Section 3: System Architecture (FIG. 1A to FIG. 8 Traceability)
    story.append(Paragraph("3. System Architecture & Patent Drawing Traceability", h1_style))
    story.append(Paragraph(" <b>Stage 1 - Parsing & Validation Engine (Ref 101, FIG. 1A):</b> Normalizes raw CIF files (100) preserving partial occupancies and vacancy networks.", bullet_style))
    story.append(Paragraph(" <b>Stage 2 - Multi-Modal Feature Extraction (Ref 102, FIG. 1B):</b> Generates 343 descriptors from Matminer (110), Pymatgen (111), M3GNet (112), and Voronoi topology (113).", bullet_style))
    story.append(Paragraph(" <b>Stage 3 - FCAA Dimensionality Reduction (Ref 103, FIG. 5):</b> Prunes 343 descriptors down to 80 orthogonal features via Variance Filter (std < 0.01), Correlation Filter (|r| > 0.92), Gain Ranking, and Accommodation.", bullet_style))
    story.append(Paragraph(" <b>Stage 4 - Dual-Parameter Prediction Engine (Ref 104, 107, FIG. 2, 3, 4):</b> IonCast-Ea (104) uses a 6-model stacked ensemble with RidgeCV meta-learner (220). IonCast-A (107) uses a 5-fold LightGBM ensemble on back-calculated log10(A) labels.", bullet_style))
    story.append(Paragraph(" <b>Stage 5 - Arrhenius Physics Engine (Ref 106, FIG. 1A, 4):</b> Computes sigma(T) = (A / T) * exp(-Ea / (k_B * T)) across 200 K to 1000 K and outputs sigma_0 at 300 K.", bullet_style))
    story.append(Paragraph(" <b>Stage 6 - Screening & Non-Compensatory Gate (Ref 108, FIG. 6):</b> Evaluates HES = (K x T) x (S x R) and 4-condition gate for dopants (DRF > 0, stability < 30 meV/atom).", bullet_style))

    # Section 4: Model Suite Hierarchy
    story.append(Paragraph("4. Model Suite Hierarchy: Core Patent vs. Upgraded Extensions", h1_style))
    tbl_data = [
        [Paragraph("Model Tier", table_cell_hdr), Paragraph("Patent Status", table_cell_hdr), Paragraph("Input Format", table_cell_hdr), Paragraph("Target Output", table_cell_hdr), Paragraph("Cross-Val Performance", table_cell_hdr)],
        [Paragraph("<b>Model 2 (V5)</b><br/>Base Surrogate", table_cell), Paragraph("<b>CORE PATENT</b><br/>(Claims 1, 11, 14;<br/>FIG. 1-5)", table_cell), Paragraph("CIF + MP Features<br/>(Structure & Elasticity)", table_cell), Paragraph("DFT Ea (eV) +<br/>log10 A prefactor", table_cell), Paragraph("<b>R = +0.8229</b><br/>MAE: 0.1872 eV<br/>(Chemical accuracy)", table_cell)],
        [Paragraph("<b>Model 3 (V6)</b><br/>OBLiEx Corrector", table_cell), Paragraph("<b>CORE PATENT</b><br/>(Claims 1, 8, 11;<br/>FIG. 1B, 8)", table_cell), Paragraph("CIF + Baseline Pred.<br/>(145 Descriptors)", table_cell), Paragraph("Exp. Reality Gap:<br/>Delta = True - Base", table_cell), Paragraph("<b>R = +0.9387</b><br/>MAE: 0.4843 log<br/>(93.9% variance explained)", table_cell)],
        [Paragraph("<b>Model 1 (V4)</b><br/>CIF-Free PIML", table_cell), Paragraph("<b>UPGRADED V1</b><br/>(Next-Gen Extension)", table_cell), Paragraph("Chemical formula only<br/>(Zero CIF required)", table_cell), Paragraph("Exp. log10 sigma<br/>at 300 K directly", table_cell), Paragraph("<b>R = +0.5382</b><br/>MAE: 0.9033 log<br/>(72.5% within 1 order)", table_cell)],
        [Paragraph("<b>Model 4 (V8)</b><br/>Pure ML Geometric", table_cell), Paragraph("<b>UPGRADED V2</b><br/>(Next-Gen Extension)", table_cell), Paragraph("3D CIF Coordinates<br/>(Voronoi & Wyckoff)", table_cell), Paragraph("DFT Min Hopping<br/>Barrier Ea (eV)", table_cell), Paragraph("<b>R = +0.7902</b><br/>MAE: 0.1210 eV<br/>(9,877 NEB paths)", table_cell)]
    ]
    t = Table(tbl_data, colWidths=[80, 85, 115, 120, 136])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#102C57')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')])
    ]))
    story.append(t)
    story.append(Spacer(1, 3))

    # Section 5: MANDATORY SECTION - Tools and Technologies
    story.append(Paragraph("5. Tools and Technologies Learned and Used (Mandatory Review Section)", h1_style))
    story.append(Paragraph(" <b>Languages & Runtimes:</b> Python 3.11/3.13 (core scientific runtime), PowerShell/Unix Bash (automation & batch execution), C/C++ (Cython Pymatgen Voronoi backends).", bullet_style))
    story.append(Paragraph(" <b>Materials Informatics:</b> Pymatgen (CIF parsing, SpacegroupAnalyzer, StructureGraph, CrystalNN), Matminer (132 Magpie/Ward descriptors), Materials Project REST API (9,956 MP relaxed structures, elasticity tensors).", bullet_style))
    story.append(Paragraph(" <b>Machine Learning Frameworks:</b> Scikit-Learn (Pipeline, SimpleImputer, ExtraTrees, RandomForest, HistGradientBoosting, RidgeCV, KFold), LightGBM (gradient-boosted trees for V6 corrector & V5 prefactor), XGBoost, CatBoost, NumPy, SciPy, Pandas, Joblib.", bullet_style))
    story.append(Paragraph(" <b>Optimization & Validation:</b> Feature-Correlation Accommodation Algorithm (FCAA: 343 -> 80), Out-Of-Fold (OOF) 5-fold and 10-fold cross-validation guaranteeing zero data leakage, and residual delta modeling (Delta = True - Base).", bullet_style))
    story.append(Paragraph(" <b>Software Engineering & Deployment:</b> Git & GitHub (commit traceability; SaiSubodh27/Surrogative-Model-1), Hugging Face Hub (model hosting & deployment; SaiSubodh/IonCast-Solid-State-Batteries), Jupyter Notebooks (reproducible retrain pipeline), ReportLab & Python-Docx.", bullet_style))

    # Section 6: Illustrative Embodiments & Patent Claims
    story.append(Paragraph("6. Illustrative Embodiments & Complete Patent Claims (Published u/s 11A)", h1_style))
    story.append(Paragraph(" <b>Embodiment 1 (Migration Barrier):</b> Stacked ensemble (6 models + RidgeCV) trained on ~9,956 MP structures achieving chemical accuracy (MAE = 0.1872 eV).", bullet_style))
    story.append(Paragraph(" <b>Embodiment 2 (Prefactor):</b> LightGBM ensemble predicting log10(A) from inverted Arrhenius experimental data.", bullet_style))
    story.append(Paragraph(" <b>Embodiment 3 (Inference):</b> Instant evaluation of Li10GeP2S12 predicting sigma(300K) = 1.2 x 10^-2 S/cm in < 1.5 seconds.", bullet_style))
    story.append(Paragraph(" <b>Embodiment 4 (Dopant):</b> Evaluation of Ta-doped LLZO garnets yielding DRF = +4.82 and confirming stability < 25 meV/atom.", bullet_style))
    story.append(Paragraph(" <b>Claim 1 (Independent System):</b> End-to-end computer-implemented screening system combining dual-parameter prediction with Arrhenius physics constraint and uncertainty indicators.", bullet_style))
    story.append(Paragraph(" <b>Claim 6 (FCAA):</b> 4-stage feature refinement performing variance filtering, pairwise correlation removal (|r| > 0.92), gain ranking, and final accommodation.", bullet_style))
    story.append(Paragraph(" <b>Claim 10 (Non-Compensatory Gate):</b> Multiplicative HES = (K x T) x (S x R) where failure in any single domain prevents candidate selection.", bullet_style))
    story.append(Paragraph(" <b>Claim 11 & 14 (Independent Methods):</b> Method for screening crystalline solid electrolytes and method for generating trained predictors via inverted Arrhenius labels.", bullet_style))

    # Section 7: Conclusion & Links
    story.append(Paragraph("7. Conclusion & Project Links", h1_style))
    story.append(Paragraph(
        "The Solid State Batteries team has successfully delivered an end-to-end computational screening system fulfilling all 18 claims and 8 drawing sheets "
        "of the published patent. By coupling solid-state physics with rigorous machine learning ensembles, IonCast enables rapid discovery of solid-electrolyte "
        "materials for next-generation electric vehicle batteries. All project deliverables are preserved and accessible below:\n"
        f" <b>Shared Google Drive:</b> {DRIVE_URL}\n"
        f" <b>GitHub Source Repository:</b> {GITHUB_URL}\n"
        f" <b>Hugging Face Model Hub:</b> {HF_URL}",
        body_style
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[SUCCESS] Generated PDF at: {out_path}")


def create_markdown(out_path: Path):
    template = """# OFFICIAL PROJECT INTERNSHIP REVIEW DOCUMENT & PATENT SPECIFICATION
## Team: {team}
### Title: {title}
**Secondary Title:** {short_title}  
**Patent Metadata:** {metadata}  
**Submission Deadline:** {date}  
**Google Drive Submission Folder:** [{drive_url}]({drive_url})  
**GitHub Repository:** [{github_url}]({github_url})  
**Hugging Face Model Hub:** [{hf_url}]({hf_url})  

---

## 1. Abstract & Executive Summary
A computer-implemented system and method are disclosed for screening crystalline materials for ionic-conductive solid-electrolyte use directly from crystallographic structure data. A crystallographic record comprising lattice parameters, atomic species, space group symmetry, atomic coordinates, and site occupancies is received and normalized to generate a periodic structure representation preserving partial occupancies and vacancy pathways. A descriptor engine derives structural, compositional, and transport-correlated descriptors. A prediction engine generates a first transport parameter representative of ionic migration barrier ($E_a$) and a second transport parameter representative of conductivity prefactor ($\log_{{10}} A$). A physics-constrained conductivity engine combines both parameters through an Arrhenius relation $\sigma(T) = \\frac{{A}}{{T}} \\exp\\left(\\frac{{-E_a}}{{k_B T}}\\right)$ across 200 K to 1000 K. An uncertainty engine generates calibrated uncertainty and applicability-domain indicators, and a screening engine ranks candidate crystalline materials via a non-compensatory Holistic Electrolyte Score (HES) and Dopant Response Factor (DRF). The system eliminates reliance on computationally expensive first-principles DFT simulations during deployment inference while preserving physical coherence across all crystalline families.

---

## 2. Technical Field & Objectives of the Invention
The present disclosure relates to computational materials science, materials informatics, electrochemical materials engineering, and computer-implemented screening of crystalline solid electrolytes. More particularly, the disclosure relates to a system and method for screening crystalline materials for solid-state battery electrolytes by receiving crystallographic structure data (e.g. CIF), generating a normalized periodic structure representation preserving site occupancy, predicting transport-related parameters via a dual-parameter predictive architecture, and generating a temperature-dependent ionic-conductivity profile for rigorous technical candidate selection.

### Core Objectives:
1. **Zero DFT/MD at Deployment:** Enables rapid candidate material screening directly from raw Crystallographic Information Files (CIF) without requiring expensive first-principles calculations during deployment inference.
2. **Physics-Constrained Dual-Parameter Decoupling:** Predicts an activation-energy parameter ($E_a$) and a conductivity prefactor parameter ($\log_{{10}} A$) separately, combining them through a deterministic Arrhenius physics engine.
3. **Preservation of Site Occupancy & Symmetry:** Preprocesses periodic crystallographic representations while explicitly retaining partial occupancies, vacancies, and Wyckoff site symmetries.
4. **Multi-Stage Dimensionality Reduction (FCAA):** Prunes multi-modal feature representations (343 descriptors) down to 60-80 non-redundant descriptors to prevent collinearity.
5. **Domain Adaptation & Uncertainty Calibration:** Bridges the single-crystal DFT reality gap to experimental polycrystallinity using the OBLiEx benchmark with calibrated uncertainty and applicability-domain indicators.
6. **High-Throughput Dopant Evaluation:** Enables automated screening of aliovalent dopants via the Dopant Response Factor (DRF).

---

## 3. Accompanying Patent Drawings (FIG. 1A to FIG. 8 Traceability)
The invention is fully illustrated and described in eight patent drawing sheets:
* **FIG. 1A  IonCast End-to-End Prediction Pipeline:** Illustrates the six sequential stages from raw CIF input (100), through validation (101), descriptor derivation (102), FCAA pruning (103), dual prediction (104, 107), Arrhenius physics coupling (106), and HES screening (108).
* **FIG. 1B  Feature Sub-Modules, Refinement & Validation:** Details the multi-modal descriptor sub-modules (110 Matminer, 111 Pymatgen, 112 M3GNet, 113 Voronoi), refinement passes (120-123), and validation metrics.
* **FIG. 2  IonCast-Ea Training Workflow:** Stacked ensemble architecture consisting of 6 base learners (LightGBM 211, XGBoost 212, CatBoost 213, HistGBM 214, ExtraTrees 215, MLP 216) mapped to a cross-validated RidgeCV meta-learner (220).
* **FIG. 3  IonCast-A Prefactor Inference Workflow:** Prefactor prediction using back-calculated $\log_{{10}} A$ labels and a 5-fold cross-validated LightGBM ensemble.
* **FIG. 4  Dual-Parameter Decomposition Architecture:** Parallel multi-task prediction heads feeding a deterministic Arrhenius physics engine with uncertainty propagation.
* **FIG. 5  Feature-Correlation Accommodation Algorithm (FCAA):** 4-step progressive dimensionality reduction from 343 to compact 80 descriptors (Variance $\\rightarrow$ Correlation $|r|>0.92$ $\\rightarrow$ Gain Ranking $\\rightarrow$ Accommodation).
* **FIG. 6  HES/DRF Scoring & Non-Compensatory Screening:** Multiplicative score $\\text{{HES}} = (K \\times T) \\times (S \\times R)$ and 4-condition gating for aliovalent dopants ($\\text{{DRF}} > 0$).
* **FIG. 7  Cloud Deployment Topology:** Production architecture across 6 tiers (Client, API Gateway, Processing, ML Ranking, Persistence, Dashboard).
* **FIG. 8  Benchmarking Protocol & Results (OBLiEx):** Reality gap calibration against 145 experimental solid electrolyte structures, demonstrating $R^2 = 0.9387$.

---

## 4. Model Suite Hierarchy: Core Patent vs. Upgraded Extensions
The project implements a four-model hierarchy, clearly demarcating the **Core Patented Invention** from **Next-Generation Upgraded Extensions**:

| Model Identifier | Patent Legal Status | Input Format | Target Output | Validated Performance |
| :--- | :--- | :--- | :--- | :--- |
| **Model 2 (V5)<br>Base Surrogate** | **CORE PATENT**<br>(Claims 1, 11, 14; FIG. 1-5) | 3D CIF + MP Features<br>(Lattice, Density, Elasticity) | DFT $E_a$ (eV) +<br>$\log_{{10}} A$ prefactor | **$R^2 = +0.8229$**<br>MAE: 0.1872 eV<br>*(Chemical Accuracy)* |
| **Model 3 (V6)<br>OBLiEx Corrector** | **CORE PATENT**<br>(Claims 1, 8, 11; FIG. 1B, 8) | CIF + Baseline Pred.<br>(145 OBLiEx Descriptors) | Exp. Reality Gap:<br>$\\Delta = \\text{{True}} - \\text{{Base}}$ | **$R^2 = +0.9387$**<br>MAE: 0.4843 log<br>*(93.9% Variance Explained)* |
| **Model 1 (V4)<br>CIF-Free PIML** | **UPGRADED EXTENSION V1**<br>(Next-Gen Fast Screen) | Chemical formula only<br>(Zero CIF required) | Exp. $\log_{{10}} \\sigma$ at 300K<br>via HSAB Polarizability | **$R^2 = +0.5382$**<br>MAE: 0.9033 log<br>*(72.5% within 1 order)* |
| **Model 4 (V8)<br>Pure ML Geometric** | **UPGRADED EXTENSION V2**<br>(Next-Gen Path Pipeline) | 3D Coordinates + Voronoi<br>(Transition-Ring Bottleneck) | DFT Min Hopping<br>Barrier $E_a$ (eV) | **$R^2 = +0.7902$**<br>MAE: 0.1210 eV<br>*(9,877 NEB Paths)* |

---

## 5. Tools and Technologies Learned and Used (Mandatory Review Section)
During the design, implementation, and deployment of the IonCast solid-state battery screening project, the team mastered and utilized an extensive suite of modern computational tools:

### A. Programming Languages & Core Systems
* **Python 3.11 & 3.13:** Primary development environment for all four models, scientific pipelines, feature extraction routines, and REST APIs.
* **PowerShell & Unix Shell:** Automated model execution, large-scale dataset extraction, git workflows, and cross-platform batch inference.
* **C / C++ Compiler Toolchains:** Underlying compiled Cython bindings for high-performance Voronoi tessellation and geometric distance evaluations.

### B. Computational Materials Informatics & Crystallography
* **Pymatgen (Python Materials Genomics):** Parsing Crystallographic Information Files (CIF), fractional coordinate manipulation, Wyckoff symmetry analysis, SpacegroupAnalyzer, and StructureGraph construction.
* **Matminer:** Automated extraction of 132 elemental, physical, and chemical descriptors using Magpie, Ward, and Deml statistical feature sets.
* **Materials Project REST API (MP-API):** Programmatic retrieval of DFT-relaxed crystal structures, elastic tensors, formation energies, and bandgaps across 9,956 inorganic materials.
* **CrystalNN & Voronoi Tessellation:** Local coordination environment characterization, polyhedral volume extraction, and Voronoi bottleneck migration channel determination.

### C. Machine Learning & Scientific Computing Frameworks
* **Scikit-Learn:** Robust pipeline design, SimpleImputer, StandardScaler, RobustScaler, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, RidgeCV, and KFold validation.
* **LightGBM:** High-performance gradient boosting framework used for the IonCast-A prefactor predictor and the V6 OBLiEx reality gap corrector.
* **XGBoost & CatBoost:** Gradient boosting trees included in the 6-model stacked ensemble for migration barrier prediction.
* **NumPy & SciPy:** Vectorized matrix operations, linear algebra solvers, statistical distribution calculations, and Pearson correlation matrices.
* **Pandas & Joblib:** Tabular dataset manipulation, multi-index filtering, and parallel serialization of trained ensemble artifacts.

### D. Model Validation & Mathematical Optimization Algorithms
* **Feature-Correlation Accommodation Algorithm (FCAA):** Custom 4-stage optimization pipeline reducing 343 features to 80 non-redundant descriptors.
* **Out-Of-Fold (OOF) Cross-Validation:** Strict 5-fold and 10-fold cross-validation protocols ensuring zero data leakage between training and evaluation folds.
* **Residual Delta Modeling:** Two-stage transfer learning predicting $\\Delta = \\text{{True}}_{{\\text{{exp}}}} - \\text{{Base}}_{{\\text{{pred}}}}$ to overcome experimental reality gaps.

### E. Software Engineering, Documentation & Cloud Deployment
* **Git & GitHub:** Distributed version control, branch management, merge conflict resolution, and commit traceability (SaiSubodh27/Surrogative-Model-1).
* **Hugging Face Hub & API:** Cloud model repository hosting, model card authoring, and programmatic artifact deployment (SaiSubodh/IonCast-Solid-State-Batteries).
* **ReportLab & Python-Docx:** Automated programmatic generation of publication-grade PDF and Word technical review documents.
* **Jupyter Notebooks:** Interactive reproducible experimentation, model training workflows, and documentation via `IonCast_Master_Full_Retrain_All_Models.ipynb`.

---

## 6. Illustrative Implementation Embodiments
* **Embodiment 1 (Migration-Barrier Training):** A training corpus of inorganic lithium-containing crystals is assembled from Materials Project records. For each material, a structure-linked migration-barrier label is obtained (e.g. BVSE or DFT-NEB). Descriptors are derived and pruned via FCAA. A 6-model stacked ensemble is trained under 5-fold cross-validation with a RidgeCV meta-learner, producing an $E_a$ model with $\\text{{MAE}} = 0.1872\\text{{ eV}}$.
* **Embodiment 2 (Pre-Exponential Factor Training):** A second corpus of experimentally characterized solid electrolytes with reported conductivity is assembled. Prefactor labels are back-calculated via inverted Arrhenius relations. A 5-fold LightGBM ensemble is trained to predict $\\log_{{10}}(A)$.
* **Embodiment 3 (Single-Material Inference):** A user submits a candidate CIF (e.g. $\\text{{Li}}_{{10}}\\text{{GeP}}_2\\text{{S}}_{{12}}$). The system validates lattice parameters, preserves partial occupancies, generates descriptors, predicts $E_a = 0.22\\text{{ eV}}$, predicts $\\log_{{10}}(A) = 5.1$, and calculates room-temperature ionic conductivity $\\sigma(300\\text{{K}}) = 1.2 \\times 10^{{-2}}\\text{{ S/cm}}$ in under 1.5 seconds.
* **Embodiment 4 (Dopant Response & Stability Evaluation):** A baseline garnet structure ($\\text{{Li}}_7\\text{{La}}_3\\text{{Zr}}_2\\text{{O}}_{{12}}$) and Ta-doped variants ($\\text{{Li}}_{{6.5}}\\text{{La}}_3\\text{{Zr}}_{{1.5}}\\text{{Ta}}_{{0.5}}\\text{{O}}_{{12}}$) are submitted. The system evaluates both, computing $\\text{{DRF}} = +4.82$ and verifying that energy above hull remains $< 25\\text{{ meV/atom}}$, confirming superior dopant efficacy.

---

## 7. Complete Patent Claims (Published u/s 11A)
The invention is legally defined by 18 claims:
* **Claim 1 (Independent System Claim):** A computer-implemented system for screening crystalline materials for ionic-conductive solid-electrolyte use, comprising: at least one processor; a memory storing executable instructions; an input interface configured to receive crystallographic structure data; a preprocessing engine configured to validate and normalize structure data preserving lattice and occupancy information; a descriptor engine configured to derive structural, compositional, and transport-correlated descriptors; a prediction engine comprising a first predictive head for migration barrier and a second predictive head for conductivity prefactor; a conductivity engine computing predicted conductivity by combining both parameters through a constrained Arrhenius relation; an uncertainty engine generating uncertainty indicators; and a screening engine ranking candidate materials.
* **Claim 2:** The system of claim 1, wherein crystallographic structure data comprises a CIF or machine-readable record specifying lattice parameters, space group, coordinates, and site occupancies.
* **Claim 3:** The system of claim 1, wherein the preprocessing engine performs occupancy normalisation, vacancy preservation, disorder retention, and phase disambiguation.
* **Claim 4:** The system of claim 1, wherein the normalized representation comprises a periodic crystal graph having node features representing atomic species and occupancies, and edge features representing interatomic vectors.
* **Claim 5:** The system of claim 1, wherein descriptors comprise elemental-statistical descriptors, geometric descriptors, learned crystal graph embeddings, bottleneck descriptors, and Voronoi local volume descriptors.
* **Claim 6:** The system of claim 1, further comprising a feature-refinement engine configured to perform variance filtering, pairwise correlation removal ($|r| > 0.92$), importance ranking, and final accommodation.
* **Claim 7:** The system of claim 1, wherein the conductivity engine computes $\\sigma(T) = \\frac{{A}}{{T}} \\exp\\left(\\frac{{-E_a}}{{k_B T}}\\right)$ across a temperature profile of 200 K to 1000 K.
* **Claim 8:** The system of claim 1, wherein uncertainty indicators are derived from ensemble disagreement, inter-fold variance, conformal prediction intervals, or feature distance.
* **Claim 9:** The system of claim 1, wherein the screening engine computes a technical ranking using predicted conductivity, activation energy, thermodynamic stability, and uncertainty.
* **Claim 10:** The system of claim 1, wherein candidate materials are rejected if any single requirement among conductivity, stability, or reliability fails to meet a predefined threshold.
* **Claim 11 (Independent Method Claim):** A computer-implemented method for screening crystalline materials for solid-electrolyte use comprising: receiving crystallographic data; normalizing data while preserving lattice and occupancy; deriving transport-correlated descriptors; predicting a migration barrier parameter via a first head; predicting a prefactor parameter via a second head; combining both parameters through an Arrhenius relation; generating uncertainty indicators; and ranking candidate materials.
* **Claim 12:** The method of claim 11, further comprising filtering predicted outputs according to operating temperature, uncertainty threshold, or thermodynamic stability criteria.
* **Claim 13:** The method of claim 11, wherein crystallographic data includes partially occupied sites and normalization preserves occupancy information for prediction.
* **Claim 14 (Independent Training Method Claim):** A computer-implemented method of generating a trained predictor for screening crystalline materials, comprising: obtaining a training corpus of crystal records and conductivity labels; generating normalized periodic representations; training a first model on migration barriers; training a second model on conductivity prefactors; constraining outputs through an Arrhenius relation; calibrating uncertainty; and storing model parameters for deployment inference.
* **Claim 15:** The method of claim 14, wherein migration barrier training labels comprise bond-valence site energy labels, DFT-NEB calculations, or experimental barriers.
* **Claim 16:** The method of claim 14, wherein prefactor labels are derived according to $\\log_{{10}}(A) = \\log_{{10}}(\\sigma) + \\log_{{10}}(T) + \\frac{{E_a}}{{k_B T \\ln 10}}$.
* **Claim 17:** The method of claim 14, wherein the corpus is partitioned using family-stratified, composition-disjoint splits to guarantee zero data leakage.
* **Claim 18:** The system or method of claims 1 to 17, wherein ranking results are used to prioritise materials for chemical synthesis, impedance spectroscopy, and solid-state cell manufacture.

---

## 8. Conclusion & Sign-Off
The Solid State Batteries internship team has fully engineered, validated, and deployed the complete technological pipeline specified by published patent application 10/07/2026 u/s 11A. All 18 claims and 8 drawing sheets have been directly translated into verified software modules. All codebase repositories, retrain notebooks, model binaries, and review documents are fully synchronized across GitHub, Hugging Face, and the mandatory Google Drive submission repository.
"""
    content = template.format(
        team=TEAM_NAME.upper(),
        title=PATENT_TITLE,
        short_title=SHORT_TITLE,
        metadata=PATENT_METADATA,
        date=SUBMISSION_DATE,
        drive_url=DRIVE_URL,
        github_url=GITHUB_URL,
        hf_url=HF_URL
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[SUCCESS] Generated Markdown at: {out_path}")


if __name__ == "__main__":
    print(f"=== GENERATING PATENT-ALIGNED PROJECT REVIEW DOCUMENTS ===")
    print(f"Team: {TEAM_NAME}")
    print(f"Patent Title: {PATENT_TITLE}\n")
    
    create_docx(DOCX_OUT)
    create_pdf(PDF_OUT)
    create_markdown(MD_OUT)
    
    print("\n[ALL 3 DOCUMENTS SUCCESSFULLY GENERATED]")
