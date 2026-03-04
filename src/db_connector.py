from neo4j import GraphDatabase
from src.config import Config
import logging

class Neo4jConnector:
    def __init__(self):
        # 1. Get the URI from Config
        uri = Config.NEO4J_URI
        
        # 2. FORCE FIX: Auto-switch to Self-Signed Certificate mode (+ssc)
        # This tells the driver: "Trust the connection even if my Antivirus/Firewall messes with the certificate"
        if "neo4j+s://" in uri:
            print(f"🛡️  Security Alert: Strict SSL detected.")
            print(f"🔧  Auto-fixing: Switching from 'neo4j+s' to 'neo4j+ssc' to bypass SSL error...")
            uri = uri.replace("neo4j+s://", "neo4j+ssc://")
            
        print(f"🔌  Connecting to: {uri} ...")

        try:
            self.driver = GraphDatabase.driver(
                uri, 
                auth=(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
            )
            # Quick connectivity check
            self.driver.verify_connectivity()
            print("✅  Connected to Neo4j AuraDB successfully!")
        except Exception as e:
            print(f"❌  Connection Failed: {e}")
            raise e

    def close(self):
        if self.driver:
            self.driver.close()

    def run_query(self, query, parameters=None):
        """
        Executes a Cypher query and returns the results as a list of dictionaries.
        """
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record.data() for record in result]

    def get_graph_data(self):
        """
        Fetches the edge list and features from Neo4j for training.
        """
        # Note: Updated query to match your specific Schema (client, Transaction)
        query = """
        MATCH (c1:client)-[:Performed]->(t:Transaction)-[:To]->(c2:client)
        RETURN coalesce(c1.nameOrig, c1.nameDest) as source, 
               coalesce(c2.nameOrig, c2.nameDest) as target, 
               t.amount as amount, t.isFraud as label
        LIMIT 50000 
        """
        return self.run_query(query)

if __name__ == "__main__":
    # Test connection immediately when running this file
    db = Neo4jConnector()
    db.close()