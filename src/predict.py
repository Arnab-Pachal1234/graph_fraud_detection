import torch
from src.dataset import FraudDataset
from src.model import GraphGuard
from src.config import Config

def predict():
    print("📂 Loading dataset for inference...")
    # Load cached data
    dataset = FraudDataset(root='data') 
    data = dataset[0]
    
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. Re-Initialize Model (FORCE 2 CLASSES to match saved file)
    print("🧠 Loading saved model weights...")
    
    # FIX: We explicitly set out_channels=2 here
    model = GraphGuard(in_channels=data.num_node_features, 
                       hidden_channels=64, 
                       out_channels=2).to(device)
    
    # 3. Load Weights (weights_only=False fix included)
    model.load_state_dict(torch.load("saved_models/graphguard_v1.pth", map_location=device, weights_only=False))
    model.eval()
    
    # 4. Make Predictions
    print("🔮 Scanning network for fraud...")
    data = data.to(device)
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        
        # Calculate Probability of Class 1 (Fraud) using Softmax
        probs = torch.softmax(out, dim=1)[:, 1] 
        
    # 5. Show Top Suspicious Accounts
    top_fraud_indices = probs.argsort(descending=True)[:15]
    
    print("\n" + "="*60)
    print(f"{'NODE ID':<10} | {'FRAUD PROBABILITY':<20} | {'ACTUAL STATUS'}")
    print("="*60)
    
    caught_count = 0
    for idx in top_fraud_indices:
        prob = probs[idx].item()
        actual_label = data.y[idx].item()
        
        # Determine status
        if actual_label == 1:
            status = "✅ CAUGHT! (Actual Fraud)"
            caught_count += 1
        elif prob > 0.5:
            status = "⚠️ Suspicious (False Alarm)"
        else:
            status = "OK"
            
        print(f"{idx.item():<10} | {prob:.4f} ({prob*100:.1f}%)   | {status}")
    
    print("="*60)
    print(f"Summary: The model successfully flagged {caught_count} actual fraudsters in the top 15 list.")

if __name__ == "__main__":
    predict()