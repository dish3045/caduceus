import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16")
backbone = AutoModel.from_pretrained("kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16").to(device)

checkpoint = torch.load('dna_disease_classifier_final.pth', map_location=device)
num_labels = checkpoint['model_config']['num_labels']
actual_hidden_size = checkpoint['model_config']['actual_hidden_size']
backbone_call_method = checkpoint['model_config']['backbone_call_method']

class DiseaseClassifier(nn.Module):
    def __init__(self, backbone, num_labels, actual_hidden_size, backbone_call_method, dropout_rate=0.3):
        super().__init__()
        self.backbone = backbone
        self.backbone_call_method = backbone_call_method
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(actual_hidden_size, actual_hidden_size // 2),
            nn.LayerNorm(actual_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(actual_hidden_size // 2, actual_hidden_size // 4),
            nn.LayerNorm(actual_hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(actual_hidden_size // 4, num_labels)
        )
    
    def forward(self, input_ids, attention_mask=None):
        if self.backbone_call_method == "keyword_args":
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        elif self.backbone_call_method == "input_ids_only":
            outputs = self.backbone(input_ids)
        else:
            outputs = self.backbone(input_ids, attention_mask)
        
        if hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state
        elif isinstance(outputs, tuple):
            hidden = outputs[0]
        else:
            hidden = outputs
        
        if attention_mask is not None and self.backbone_call_method != "input_ids_only":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
        else:
            pooled = hidden.mean(dim=1)
        
        return self.classifier(self.dropout(pooled))

model = DiseaseClassifier(backbone, num_labels, actual_hidden_size, backbone_call_method).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

def predict(sequence, threshold=0.5):
    encoding = tokenizer(sequence[:512], truncation=True, padding='max_length', max_length=512, return_tensors='pt')
    input_ids = encoding['input_ids'].to(device)
    attention_mask = (input_ids != 0).long()
    
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
    
    return (probs >= threshold).astype(int)

sequence = input("Enter DNA sequence: ")
predictions = predict(sequence)
print(f"\nPredictions: {predictions}")
print(f"Detected diseases at positions: {[i for i, p in enumerate(predictions) if p == 1]}")