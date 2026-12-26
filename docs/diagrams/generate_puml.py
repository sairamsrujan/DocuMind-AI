import urllib.request
import os

plantuml_code = """@startuml
scale 3
skinparam usecase {
    BackgroundColor white
    BorderColor black
    ArrowColor black
}
skinparam actor {
    BackgroundColor white
    BorderColor black
}
skinparam rectangle {
    BorderColor black
}
skinparam linetype ortho
skinparam defaultFontName sans-serif
skinparam shadowing false

left to right direction

actor "System User" as User
actor "System Admin" as Admin

rectangle "DocuMind Intelligence System" {
    usecase "Upload & Parse Document" as UC1
    usecase "Classify Document Category" as UC2
    usecase "Extract Named Entities" as UC3
    usecase "Query Document via RAG" as UC4
    usecase "Train Classification Model" as UC5
    
    usecase "Extract Text via OCR" as Inc1
    usecase "Run RoBERTa Classifier Inference" as Inc2
    usecase "Apply Rule-Based Regex Patterns" as Inc3
    usecase "Search FAISS Vector DB" as Inc4
    usecase "Generate Qwen2 LLM Answer" as Inc5
    usecase "Process Image Dataset" as Inc6
    
    UC1 .> Inc1 : <<include>>
    UC2 .> Inc2 : <<include>>
    UC3 .> Inc3 : <<include>>
    UC4 .> Inc4 : <<include>>
    UC4 .> Inc5 : <<include>>
    UC5 .> Inc6 : <<include>>
}

User -- UC1
User -- UC2
User -- UC3
User -- UC4
Admin -- UC5

@enduml
"""

def generate():
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    print("Generating true PlantUML diagram with perfect Ovals and Orthogonal L-lines...")
    try:
        os.makedirs("docs/diagrams", exist_ok=True)
        req = urllib.request.Request(
            "https://kroki.io/plantuml/png",
            data=plantuml_code.encode('utf-8'),
            headers={"Content-Type": "text/plain", "User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, context=ctx) as response:
            with open("docs/diagrams/use_case.png", "wb") as f:
                f.write(response.read())
        print("Successfully saved into docs/diagrams/use_case.png!")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    generate()
