import torch
import torch.nn.functional as F
from src.dataset import FraudDataset
from src.model import GraphGuard
from src.config import Config
from src.utils import get_device, ensure_dir  # Imported your helper functions
import os

def train():
    # 1. Ensure the saved_models directory exists using utils
    ensure_dir("saved_models")

    # 2. Load the Dataset
    print("📂 Loading dataset...")
    dataset = FraudDataset(root='data')
    data = dataset[0]

    # 3. Setup Device using utils
    device = get_device()
    data = data.to(device)
    
    print(f"🧠 Initializing Model (Classes: {dataset.num_classes})...")
    
    # Initialize Model
    model = GraphGuard(in_channels=dataset.num_node_features, 
                       hidden_channels=64, 
                       out_channels=dataset.num_classes).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # 4. Training Loop
    print("🚀 Starting Training...")
    model.train()
    
    for epoch in range(101):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        # Loss calculation
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            model.eval()
            pred = out.argmax(dim=1)
            correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
            acc = int(correct) / int(data.test_mask.sum())
            print(f'Epoch {epoch:03d} | Loss: {loss:.4f} | Test Acc: {acc:.4f}')
            model.train()

    # 5. Save Model
    save_path = "saved_models/graphguard_v1.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 Model saved to: {save_path}")

if __name__ == "__main__":
    train()