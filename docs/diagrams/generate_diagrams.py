import os
import subprocess

DIAGRAMS = {
    "system_architecture": """flowchart TD
    %% Custom styles
    classDef inputCol fill:#d4e5f7,stroke:#9fbfe0,stroke-width:2px,color:#000
    classDef processCol fill:#d5e8d4,stroke:#82b366,stroke-width:2px,color:#000
    classDef outputCol fill:#ffe6cc,stroke:#d79b00,stroke-width:2px,color:#000
    classDef innerBox fill:#ffffff,stroke:#000000,stroke-width:1px,color:#000

    subgraph INPUT [INPUT]
        direction TB
        InputDocs["PDF, Email,<br>& Image<br>Documents"]:::innerBox
    end

    subgraph PROCESSING [PROCESSING]
        direction TB
        Parser["<b>Document Parser & Text Extraction<br>(PDF, EML, Images, OCR)</b><br>Extracts body text, metadata, and performs OCR"]:::innerBox
        
        subgraph ClassExt [ ]
            direction TB
            Classifier["<b>Classifier<br>(RoBERTa - 15 Categories)</b><br>Model: roberta-base"]:::innerBox
            Extractor["<b>Entity Extractor<br>Rule-Based Entity Extractor<br>(Regex & Pattern Matching)</b><br>Dates, Amounts, Emails, Phones,<br>Document-Specific Fields,<br>Invoice Total, Resume Skills..."]:::innerBox
            Classifier --> Extractor
        end

        subgraph RAG [RAG Pipeline]
            direction TB
            Emb["<b>Embeddings</b><br>all-MiniLM-L6-v2<br>sentence-transformers 384d"]:::innerBox
            FAISS["<b>FAISS</b><br>Vector DB<br>CPU-only Index"]:::innerBox
            LLM["<b>LLM</b><br>Ollama (Qwen2:1.5b)<br>4-bit GGUF inference"]:::innerBox
            Emb --> FAISS --> LLM
        end

        Parser --> Classifier
        Parser --> RAG
        Extractor -.-> RAG
    end

    subgraph OUTPUT [OUTPUT]
        direction TB
        OutClass["Document Classification Summary<br>Type: Invoice (98.5% confidence)"]:::innerBox
        OutEnt["Extracted Entities Table<br><br>Date: 2024-01-15<br>Invoice #: INV-2024-001<br>Total Amount: $1,500.00<br>Email: user@example.com"]:::innerBox
        OutQA["RAG Q&A Answers<br>Retrieval Augmented Q&A<br><br><b>Q:</b> What is the total amount?<br><b>A:</b> $1,500.00.<br><b>Q:</b> What are the resume skills?<br><b>A:</b> Python, NLP, PyTorch.<br><b>Q:</b> Who is the sender?<br><b>A:</b> ACME Corp."]:::innerBox
        UI["<b>Streamlit Web Interface /<br>Offline Inference</b>"]:::innerBox
    end

    InputDocs --> Parser
    Classifier --> OutClass
    Extractor --> OutEnt
    LLM --> OutQA
    
    OutClass --> UI
    OutEnt --> UI
    OutQA --> UI

    class INPUT inputCol
    class PROCESSING processCol
    class OUTPUT outputCol
    style ClassExt fill:none,stroke:none
""",
    
    "use_case": """%%{init: {'flowchart': {'curve': 'linear'}}}%%
flowchart LR
    %% Black and white styling for a purely structural view
    classDef plain fill:#ffffff,stroke:#000000,stroke-width:1.5px,color:#000000
    classDef actorBox fill:none,stroke:none,color:#000000

    %% Main Actors
    User["<div style='font-size:3.5em'>👤</div><br/><b>System User</b>"]:::actorBox
    Admin["<div style='font-size:3.5em'>👤</div><br/><b>System Admin</b>"]:::actorBox

    subgraph System [DocuMind Intelligence System]
        direction TB
        
        %% Main Document processing Use Cases (Left side of System)
        UC1([Upload & Parse Document]):::plain
        UC2([Classify Document Category]):::plain
        UC3([Extract Named Entities]):::plain
        UC4([Query Document via RAG]):::plain
        UC5([Train Classification Model]):::plain
        
        %% Included technical components (Right side of System)
        Inc1([Extract Text via OCR]):::plain
        Inc2([Run RoBERTa Classifier Inference]):::plain
        Inc3([Apply Rule-Based Regex Patterns]):::plain
        Inc4([Search FAISS Vector DB]):::plain
        Inc5([Generate Qwen2 LLM Answer]):::plain
        Inc6([Process Image Dataset]):::plain

        %% Relationships (Includes)
        UC1 -. "«include»" .-> Inc1
        UC2 -. "«include»" .-> Inc2
        UC3 -. "«include»" .-> Inc3
        UC4 -. "«include»" .-> Inc4
        UC4 -. "«include»" .-> Inc5
        UC5 -. "«include»" .-> Inc6
    end

    %% Actor Connections (Solid Stiff Lines)
    User --- UC1
    User --- UC2
    User --- UC3
    User --- UC4

    Admin --- UC5

    %% Box styling
    style System fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000
""",
    
    "class_diagram": """classDiagram
    class StreamlitApp {
        +run()
        +render_ui()
        -manage_session_state()
    }
    class FastAPIApp {
        +classify_endpoint()
        +extract_endpoint()
        +ask_question_endpoint()
        +health_check()
    }
    class DocumentParser {
        +parse_pdf(file) String
        +parse_image(file) String
        +parse_docx(file) String
        -run_tesseract_ocr(image) String
    }
    class Classifier {
        -roberta_model
        -tokenizer
        +predict_category(text) String
        +train_model(dataset_path)
    }
    class EntityExtractor {
        -regex_patterns
        +extract_entities(text) Dict
    }
    class RAGPipeline {
        -faiss_vector_store
        -ollama_qwen_llm
        -embedding_model
        +create_index(text_chunks)
        +query_context(question) String
    }
    StreamlitApp --> FastAPIApp : Uses via HTTP
    FastAPIApp --> DocumentParser : Depends on
    FastAPIApp --> Classifier : Depends on
    FastAPIApp --> EntityExtractor : Depends on
    FastAPIApp --> RAGPipeline : Depends on
""",

    "activity_diagram": """stateDiagram-v2
    [*] --> Document_Uploaded
    Document_Uploaded --> Parse_Document
    Parse_Document --> Check_File_Type
    state Check_File_Type {
        [*] --> ImageOrPDF
        ImageOrPDF --> Run_OCR_Engine: Requires Visual Parsing
        ImageOrPDF --> Extract_Text_Directly: Text Based File
    }
    Check_File_Type --> NLP_Processing
    state NLP_Processing {
        [*] --> Classify_Doc
        [*] --> Extract_Entities
        [*] --> Generate_Embeddings
    }
    NLP_Processing --> Aggregate_Pipeline_Results
    Aggregate_Pipeline_Results --> Render_Streamlit_UI
    Render_Streamlit_UI --> [*]
""",

    "state_chart": """stateDiagram-v2
    [*] --> New
    New --> Parsing: Sent to Parser
    Parsing --> Parsed: Text Extracted Successfully
    Parsed --> Classifying: Sent to NLP Model
    Classifying --> Classified: Category Ascertained
    Classified --> Extracting_NER: Entity Analysis
    Extracting_NER --> Indexing: FAISS Operations
    Indexing --> Ready_For_RAG: Embeddings Saved
    Ready_For_RAG --> [*]
    Parsing --> Error: Corrupted/Unsupported File
    Error --> [*]
""",

    "sequence_diagram": """sequenceDiagram
    actor User
    participant App as Streamlit UI
    participant API as FastAPI Backend
    participant Pipe as Document Parser
    participant RAG as RAG Environment

    User->>App: Uploads PDF Document
    App->>API: POST /api/process (File)
    API->>Pipe: extract_text()
    Pipe-->>API: Extracted Text
    API->>RAG: Index_Chunks(Text)
    RAG-->>API: FAISS Index Ready
    API-->>App: UI Updates (Ready to Query)
    
    User->>App: Submits Question "What is the total amount?"
    App->>API: POST /api/ask (Question)
    API->>RAG: query(Question)
    RAG->>RAG: Vector Similarity Search (FAISS)
    RAG->>RAG: Context+Prompt given to Ollama LLM
    RAG-->>API: Natural language answer
    API-->>App: Answer Payload
    App-->>User: Displays Answer clearly
""",

    "component_diagram": """flowchart TD
    subgraph Client Tier
        UI[Streamlit Web Client]
    end
    subgraph Service Tier
        API[FastAPI Endpoints]
    end
    subgraph Processing Tier
        Parser[Text/OCR Extractor]
        Classifier[RoBERTa Classifier Module]
        NER[Rule-based NER Module]
        RAG[Qwen LLM Generative Module]
    end
    subgraph Storage Tier
        VDB[(FAISS Vector DB)]
        Model[(Model Weights - Local)]
    end
    UI -->|REST/JSON| API
    API --> Parser
    API --> Classifier
    API --> NER
    API --> RAG
    Classifier -.-> Model
    RAG <--> VDB
""",

    "deployment_diagram": """flowchart TD
    subgraph User Local Machine / Edge Device
        subgraph Streamlit Web Process
            S[Streamlit :8501]
        end
        subgraph Uvicorn Main Process
            A[FastAPI :8000]
        end
        subgraph Local Inference Engine
            O[Ollama Server :11434]
            M((Qwen 1.5b Model))
        end
        subgraph Local File System
            T[Tesseract OCR Binary]
            F[(Files & FAISS Indices)]
            P((RoBERTa Weights))
        end
        S -->|HTTP Calls| A
        A -->|Binary Execution| T
        A -->|File I/O| F
        A -->|Loads| P
        A -->|REST API| O
        O --> M
    end
"""
}

def generate_images():
    output_dir = "docs/diagrams"
    os.makedirs(output_dir, exist_ok=True)
    
    for name, content in DIAGRAMS.items():
        if name != "use_case": continue
        mmd_path = os.path.join(output_dir, f"{name}.mmd")
        png_path = os.path.join(output_dir, f"{name}.png")
        
        # Write the .mmd file
        with open(mmd_path, "w") as f:
            f.write(content)
            
        print(f"Rendering {name}...")
        # Run mermaid-cli via npx
        # -s 3 scales the image up for high resolution suitable for Word
        # -b white adds a white background so text is readable if document is dark
        cmd = ["npx", "-y", "@mermaid-js/mermaid-cli", "-i", mmd_path, "-o", png_path, "-s", "3", "-b", "white"]
        subprocess.run(cmd, check=True)
        print(f"Successfully generated {png_path}!")

if __name__ == "__main__":
    generate_images()
