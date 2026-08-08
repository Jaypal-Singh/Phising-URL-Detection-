import torch
import torch.nn as nn
from transformers import BertModel

class BERTLSTMFusionClassifier(nn.Module):
    """
    BERT + LSTM Sequence and Tabular Feature Fusion Classifier
    ========================================================
    Processes:
    1. Raw URL text via BERT (yielding sequence embeddings of 768 dims)
    2. Sequence embeddings via a BiLSTM (yielding context/sequential representation)
    3. Tabular features (lexical & anomaly features) concatenated with BiLSTM output
    4. Dense classifier layers to predict phishing probability
    """
    def __init__(self, tabular_dim: int, lstm_hidden_size: int = 64, lstm_layers: int = 1, freeze_bert: bool = True):
        super().__init__()
        # 1. Load pretrained BERT
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        # Optionally freeze BERT parameters to speed up training
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
                
        # 2. LSTM Layer
        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # 3. Classifier Head
        # Bidirectional LSTM yields 2 * lstm_hidden_size dimensions
        fused_dim = (2 * lstm_hidden_size) + tabular_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)  # Logits (sigmoid is applied via BCEWithLogitsLoss during training)
        )

    def forward(self, input_ids, attention_mask, tabular_features):
        # 1. Forward pass through BERT
        # bert_outputs.last_hidden_state: (batch_size, sequence_length, 768)
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_outputs.last_hidden_state
        
        # 2. Forward pass through LSTM
        # lstm_out: (batch_size, sequence_length, 2 * lstm_hidden_size)
        lstm_out, _ = self.lstm(sequence_output)
        
        # Mean pooling over the token sequence length dimension
        seq_embedding = torch.mean(lstm_out, dim=1)
        
        # 3. Feature Fusion: concatenate sequence embedding with tabular features
        fused_features = torch.cat([seq_embedding, tabular_features], dim=1)
        
        # 4. Final Classification logits
        logits = self.classifier(fused_features)
        return logits
