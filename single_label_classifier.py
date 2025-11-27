import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16")
backbone = AutoModel.from_pretrained("kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16").to(device)

class BinaryDiseaseClassifier(nn.Module):
    def __init__(self, backbone, hidden_size=512):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.LayerNorm(hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 4, 2)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids)
        hidden = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        pooled = torch.sum(hidden * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
        return self.classifier(self.dropout(pooled))

model = BinaryDiseaseClassifier(backbone).to(device)
model.load_state_dict(torch.load('caduceus_binary_final.pth', map_location=device))
model.eval()

def predict(sequence):
    encoding = tokenizer(sequence[:512], truncation=True, padding='max_length', max_length=512, return_tensors='pt')
    input_ids = encoding['input_ids'].to(device)
    attention_mask = (input_ids != 0).long()
    
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        prob = torch.softmax(logits, dim=1)[0, 1].item()
        pred = 1 if prob > 0.5 else 0
    return "POSITIVE" if pred == 1 else "NEGATIVE", f"{prob*100:.1f}%"

sequence = input("Enter DNA sequence: ")
result, confidence = predict(sequence)
print(f"\nResult: {result} (Confidence: {confidence})")