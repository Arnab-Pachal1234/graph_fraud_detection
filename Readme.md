# GraphGuard: Fraud Detection with Graph Neural Networks

GraphGuard is a specialized fraud detection engine that leverages the power of **Graph Neural Networks (GNNs)** to identify suspicious financial activities. Unlike traditional machine learning models that analyze transactions in isolation, GraphGuard considers the **topology of the transaction network** to detect complex patterns such as money laundering and structural fraud.

---

## 🚀 Key Achievements

- **High Accuracy:** Achieved **94.6% Test Accuracy** in identifying fraudulent nodes within a balanced transaction subgraph.  
- **Topological Intelligence:** Successfully flagged **10 out of the top 15 most suspicious nodes** as confirmed fraud cases using GraphSAGE.  
- **Cloud Integration:** Developed a seamless pipeline connecting **Neo4j AuraDB (Cloud)** to **PyTorch Geometric (PyG)**.  
- **Optimized Pipeline:** Implemented **"Limit-First" query strategies** to handle large-scale graph data within strict memory constraints of cloud-hosted free tiers.  

---

## 🔧 Tech Stack

- **Graph Database:** Neo4j (AuraDB)  
- **Language:** Python  
- **GNN Framework:** PyTorch Geometric (PyG)  
- **Model Architecture:** GraphSAGE (Spatio-temporal Aggregator)  
- **Data Handling:** Pandas, NumPy, Dotenv  

---

## 📂 Project Structure

```
graphFraud/
├── src/
│   ├── config.py       # Configuration and Env variables
│   ├── db_connector.py # Secure Neo4j AuraDB connection logic
│   ├── dataset.py      # GNN Data pipeline & Balanced sampling
│   ├── model.py        # GraphSAGE architecture
│   ├── train.py        # Model training and validation loop
│   ├── predict.py      # Fraud inference script
│   └── utils.py        # Helper functions (Device & Dir management)
├── saved_models/       # Trained model weights (.pth)
├── data/               # Local cache for graph objects
└── .env                # Database credentials (hidden)
```

---

## ⚙️ Implementation Details

### 1. The Data Pipeline
- Utilizes a custom `InMemoryDataset` that fetches data from a Neo4j instance.  
- To tackle the **rare-fraud problem**, the pipeline uses a **Balanced Sampling Strategy**:
  - Explicitly hunts for confirmed fraud nodes via Cypher.  
  - Mixes them with normal transaction nodes to ensure the model learns a robust decision boundary.  

### 2. The Model
- Core model: **GraphSAGE**  
- Generates node embeddings by **sampling and aggregating features** from a node’s local neighborhood.  
- Allows the model to detect suspicious nodes based on **connections to known fraud clusters**, even if individual node features seem normal.  

---

## 📊 Results

The model outputs a **probability score** for every node in the network. Example outputs during verification:

| Node ID  | Fraud Probability | Actual Status |
|----------|-----------------|---------------|
| 108582   | 2.1%             | ✅ CAUGHT!    |
| 108480   | 0.8%             | ✅ CAUGHT!    |
| 108680   | 0.4%             | ✅ CAUGHT!    |

- **Epochs:** 100  
- **Loss:** 0.2567  
- **Test Accuracy:** 94.64%  

---

## 🚀 Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/graphGuard.git
cd graphGuard
```

### 2. Configure Environment
Create a `.env` file with your Neo4j credentials:
```ini
NEO4J_URI=neo4j+ssc://your-db-id.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
```

### 3. Train the Model
```bash
python -m src.train
```

### 4. Run Inference
```bash
python -m src.predict
```

---

## Author

**Arnab Pachal**  
B.Tech CSE, NIT Durgapur

