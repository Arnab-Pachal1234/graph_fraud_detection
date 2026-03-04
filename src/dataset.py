import torch
from torch_geometric.data import Data, InMemoryDataset
from src.db_connector import Neo4jConnector
import pandas as pd
import numpy as np
import os

class FraudDataset(InMemoryDataset):
    def __init__(self, root, transform=None, pre_transform=None):
        super().__init__(root, transform, pre_transform)
        # Load with weights_only=False to fix PyTorch 2.6 error
        if os.path.exists(self.processed_paths[0]):
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            self.process()

    @property
    def processed_file_names(self):
        return ['graph_data.pt']

    def process(self):
        print("⚡ Connecting to Neo4j...")
        try:
            db = Neo4jConnector()
        except Exception as e:
            print(f"❌ Connection Failed: {e}")
            return

        # 1. Fetch FRAUD Transactions
        print("   > 🕵️  Hunting for FRAUD transactions...")
        fraud_query = """
        MATCH (c1:client)-[:Performed]->(t:Transaction)-[:To]->(c2:client)
        WHERE t.isFraud = 1
        RETURN coalesce(c1.nameOrig, c1.nameDest) as source, 
               coalesce(c2.nameOrig, c2.nameDest) as target, 
               1 as label
        LIMIT 500
        """
        fraud_data = db.run_query(fraud_query)
        print(f"     Found {len(fraud_data)} CONFIRMED fraud cases.")

        # 2. Fetch NORMAL Transactions
        print("   > 🏦  Fetching NORMAL transactions...")
        normal_query = """
        MATCH (c1:client)-[:Performed]->(t:Transaction)-[:To]->(c2:client)
        WHERE t.isFraud = 0
        RETURN coalesce(c1.nameOrig, c1.nameDest) as source, 
               coalesce(c2.nameOrig, c2.nameDest) as target, 
               0 as label
        LIMIT 1000
        """
        normal_data = db.run_query(normal_query)
        print(f"     Found {len(normal_data)} normal cases.")

        # 3. Combine & Build Graph
        all_data = fraud_data + normal_data
        df = pd.DataFrame(all_data)

        unique_nodes = pd.concat([df['source'], df['target']]).unique()
        node_mapping = {id: i for i, id in enumerate(unique_nodes)}
        
        sources = [node_mapping[id] for id in df['source']]
        targets = [node_mapping[id] for id in df['target']]
        edge_index = torch.tensor([sources, targets], dtype=torch.long)

        # Features: Random features for learning structure
        x = torch.rand((len(unique_nodes), 16), dtype=torch.float)
        
        # Labels: 1 = Fraud, 0 = Safe
        y = torch.zeros(len(unique_nodes), dtype=torch.long)
        fraud_df = df[df['label'] == 1]
        for _, row in fraud_df.iterrows():
            if row['source'] in node_mapping: y[node_mapping[row['source']]] = 1
            if row['target'] in node_mapping: y[node_mapping[row['target']]] = 1

        data = Data(x=x, edge_index=edge_index, y=y)
        
        # Split Masks
        mask = torch.rand(data.num_nodes)
        data.train_mask = mask < 0.8
        data.test_mask = mask >= 0.8
        
        print(f"✅ Balanced Graph Built: {data.num_nodes} Nodes. (Fraud vs Normal mixed)")
        self.data, self.slices = self.collate([data])
        torch.save((self.data, self.slices), self.processed_paths[0])
        db.close()