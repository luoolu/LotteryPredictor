"""
Number Graph Analyzer Module - 号码图关系分析模块

Builds graph structures for analyzing number relationships:
- Co-occurrence graph with weighted edges
- Sequential appearance patterns
- Community detection for number clusters
- PageRank centrality for importance ranking
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
from itertools import combinations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Try to import NetworkX for graph operations
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("Warning: networkx not installed. Using fallback graph implementation.")


class SimpleGraph:
    """Fallback simple graph implementation if NetworkX not available"""
    
    def __init__(self):
        self.nodes = set()
        self.edges = defaultdict(float)
        self.neighbors = defaultdict(set)
    
    def add_node(self, node):
        self.nodes.add(node)
    
    def add_edge(self, u, v, weight=1.0):
        self.nodes.add(u)
        self.nodes.add(v)
        key = tuple(sorted([u, v]))
        self.edges[key] += weight
        self.neighbors[u].add(v)
        self.neighbors[v].add(u)
    
    def get_edge_weight(self, u, v):
        key = tuple(sorted([u, v]))
        return self.edges.get(key, 0)
    
    def degree(self, node):
        return len(self.neighbors.get(node, set()))
    
    def pagerank(self, damping=0.85, max_iter=100, tol=1e-6):
        """Simple PageRank implementation"""
        n = len(self.nodes)
        if n == 0:
            return {}
        
        nodes = list(self.nodes)
        node_idx = {node: i for i, node in enumerate(nodes)}
        
        # Initialize scores
        scores = {node: 1.0 / n for node in nodes}
        
        for _ in range(max_iter):
            new_scores = {}
            max_diff = 0
            
            for node in nodes:
                incoming = 0
                for neighbor in self.neighbors[node]:
                    out_degree = self.degree(neighbor)
                    if out_degree > 0:
                        incoming += scores[neighbor] / out_degree
                
                new_scores[node] = (1 - damping) / n + damping * incoming
                max_diff = max(max_diff, abs(new_scores[node] - scores[node]))
            
            scores = new_scores
            if max_diff < tol:
                break
        
        return scores


class NumberGraphAnalyzer:
    """
    Analyzes number relationships through graph-based methods.
    
    Key features:
    - Co-occurrence network: Numbers that appear together frequently
    - Sequential patterns: Numbers that follow each other across draws
    - Community detection: Clusters of related numbers
    - Centrality scoring: Important "hub" numbers
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.df = data_processor.df
        self.position_cols = [f'k{i:02d}' for i in range(1, 21)]
        
        # Build graphs
        self._build_cooccurrence_graph()
        self._build_sequential_graph()
        self._compute_communities()
        self._compute_centrality()
    
    def _build_cooccurrence_graph(self):
        """
        Build co-occurrence graph from historical draws.
        Edge weight = number of times two numbers appeared together.
        """
        if HAS_NETWORKX:
            self.cooccurrence_graph = nx.Graph()
        else:
            self.cooccurrence_graph = SimpleGraph()
        
        # Add all numbers as nodes
        for num in range(1, 81):
            if HAS_NETWORKX:
                self.cooccurrence_graph.add_node(num)
            else:
                self.cooccurrence_graph.add_node(num)
        
        # Count co-occurrences
        cooccurrence_counts = defaultdict(int)
        
        for _, row in self.df.iterrows():
            numbers = [row[col] for col in self.position_cols]
            for n1, n2 in combinations(numbers, 2):
                key = tuple(sorted([n1, n2]))
                cooccurrence_counts[key] += 1
        
        # Add weighted edges
        for (n1, n2), weight in cooccurrence_counts.items():
            if HAS_NETWORKX:
                self.cooccurrence_graph.add_edge(n1, n2, weight=weight)
            else:
                self.cooccurrence_graph.add_edge(n1, n2, weight=weight)
        
        # Store for quick lookup
        self.cooccurrence_counts = cooccurrence_counts
    
    def _build_sequential_graph(self):
        """
        Build sequential graph based on consecutive draw appearances.
        If number A appears in draw N and number B appears in draw N+1,
        add edge A->B (directional weight)
        """
        if HAS_NETWORKX:
            self.sequential_graph = nx.DiGraph()
        else:
            self.sequential_graph = SimpleGraph()  # Simplified, treating as undirected
        
        # Track sequential patterns
        sequential_counts = defaultdict(int)
        
        for i in range(len(self.df) - 1):
            current_row = self.df.iloc[i]
            next_row = self.df.iloc[i + 1]
            
            current_nums = set(current_row[col] for col in self.position_cols)
            next_nums = set(next_row[col] for col in self.position_cols)
            
            for curr_n in current_nums:
                for next_n in next_nums:
                    if curr_n != next_n:
                        sequential_counts[(curr_n, next_n)] += 1
        
        # Add edges with weights
        for (n1, n2), weight in sequential_counts.items():
            if HAS_NETWORKX:
                self.sequential_graph.add_edge(n1, n2, weight=weight)
            else:
                self.sequential_graph.add_edge(n1, n2, weight=weight)
        
        self.sequential_counts = sequential_counts
    
    def _compute_communities(self):
        """
        Detect communities (clusters) of numbers that appear together.
        Uses Louvain method if available, otherwise simple clustering.
        """
        self.communities = {}
        
        if HAS_NETWORKX:
            try:
                # Try Louvain community detection
                from networkx.algorithms import community
                communities_generator = community.louvain_communities(
                    self.cooccurrence_graph, 
                    weight='weight',
                    seed=42
                )
                
                for comm_id, comm_nodes in enumerate(communities_generator):
                    for node in comm_nodes:
                        self.communities[node] = comm_id
            except Exception:
                # Fallback: simple connected components
                components = nx.connected_components(self.cooccurrence_graph)
                for comm_id, component in enumerate(components):
                    for node in component:
                        self.communities[node] = comm_id
        else:
            # Simple clustering based on highest co-occurrence
            assigned = set()
            comm_id = 0
            
            for num in range(1, 81):
                if num not in assigned:
                    # Find cluster: numbers frequently appearing with this one
                    cluster = {num}
                    
                    for other in range(1, 81):
                        if other != num:
                            key = tuple(sorted([num, other]))
                            weight = self.cooccurrence_counts.get(key, 0)
                            if weight > len(self.df) * 0.2:  # Threshold
                                cluster.add(other)
                    
                    for n in cluster:
                        if n not in assigned:
                            self.communities[n] = comm_id
                            assigned.add(n)
                    
                    comm_id += 1
            
            # Assign any remaining
            for num in range(1, 81):
                if num not in self.communities:
                    self.communities[num] = comm_id
                    comm_id += 1
        
        # Count community sizes
        comm_counts = defaultdict(int)
        for num, comm_id in self.communities.items():
            comm_counts[comm_id] += 1
        
        self.community_sizes = dict(comm_counts)
    
    def _compute_centrality(self):
        """
        Compute centrality scores using PageRank.
        High centrality = important "hub" number.
        """
        if HAS_NETWORKX:
            self.pagerank_scores = nx.pagerank(
                self.cooccurrence_graph, 
                weight='weight',
                alpha=0.85
            )
            
            self.degree_centrality = nx.degree_centrality(self.cooccurrence_graph)
            
            # Weighted degree
            self.weighted_degree = {}
            for node in self.cooccurrence_graph.nodes():
                weight_sum = sum(
                    self.cooccurrence_graph[node][neighbor].get('weight', 1)
                    for neighbor in self.cooccurrence_graph.neighbors(node)
                )
                self.weighted_degree[node] = weight_sum
        else:
            self.pagerank_scores = self.cooccurrence_graph.pagerank()
            
            # Simple degree centrality
            max_degree = max(self.cooccurrence_graph.degree(n) for n in range(1, 81))
            self.degree_centrality = {
                n: self.cooccurrence_graph.degree(n) / max_degree 
                for n in range(1, 81)
            }
            
            # Weighted degree
            self.weighted_degree = {}
            for num in range(1, 81):
                weight_sum = 0
                for other in self.cooccurrence_graph.neighbors.get(num, set()):
                    key = tuple(sorted([num, other]))
                    weight_sum += self.cooccurrence_counts.get(key, 0)
                self.weighted_degree[num] = weight_sum
    
    def get_graph_based_scores(self) -> Dict[int, float]:
        """
        Generate prediction scores based on graph analysis.
        
        Returns:
            Dict mapping number 1-80 to score
        """
        scores = {n: 0.0 for n in range(1, 81)}
        
        # Get last draw for context
        last_row = self.df.iloc[-1]
        last_numbers = set(last_row[col] for col in self.position_cols)
        
        # Factor 1: PageRank centrality (important hub numbers)
        max_pr = max(self.pagerank_scores.values()) if self.pagerank_scores else 1
        for num, pr in self.pagerank_scores.items():
            scores[num] += 0.3 * (pr / max_pr)
        
        # Factor 2: Sequential transitions from last draw
        for last_num in last_numbers:
            for num in range(1, 81):
                seq_weight = self.sequential_counts.get((last_num, num), 0)
                if seq_weight > 0:
                    scores[num] += 0.25 * (seq_weight / len(self.df))
        
        # Factor 3: Co-occurrence with recent numbers
        recent_n = min(10, len(self.df))
        recent_nums = set()
        for i in range(recent_n):
            row = self.df.iloc[-(i+1)]
            for col in self.position_cols:
                recent_nums.add(row[col])
        
        for num in range(1, 81):
            if num not in recent_nums:  # Only score numbers not recently drawn
                cooccur_score = 0
                for recent_num in recent_nums:
                    key = tuple(sorted([num, recent_num]))
                    cooccur_score += self.cooccurrence_counts.get(key, 0)
                scores[num] += 0.2 * (cooccur_score / (len(recent_nums) * len(self.df)))
        
        # Factor 4: Community bonus
        # Numbers in active communities get bonus
        last_communities = set(self.communities.get(n, -1) for n in last_numbers)
        for num in range(1, 81):
            if num not in last_numbers:
                if self.communities.get(num, -1) in last_communities:
                    scores[num] += 0.15
        
        # Factor 5: Weighted degree (well-connected numbers)
        max_wd = max(self.weighted_degree.values()) if self.weighted_degree else 1
        for num, wd in self.weighted_degree.items():
            scores[num] += 0.1 * (wd / max_wd)
        
        # Normalize scores
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}
        
        return scores
    
    def get_strong_pairs(self, top_n: int = 20) -> List[Tuple[int, int, int]]:
        """Get the strongest co-occurring number pairs"""
        sorted_pairs = sorted(
            self.cooccurrence_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return [(n1, n2, count) for (n1, n2), count in sorted_pairs[:top_n]]
    
    def get_number_community(self, number: int) -> Set[int]:
        """Get all numbers in the same community as the given number"""
        target_comm = self.communities.get(number, -1)
        return {n for n, c in self.communities.items() if c == target_comm}
    
    def get_top_by_pagerank(self, n: int = 10) -> List[int]:
        """Get top N numbers by PageRank score"""
        sorted_nums = sorted(
            self.pagerank_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return [num for num, _ in sorted_nums[:n]]
    
    def get_graph_insights(self) -> Dict:
        """Get human-readable graph analysis insights"""
        insights = {
            'top_pagerank': self.get_top_by_pagerank(10),
            'strongest_pairs': self.get_strong_pairs(10),
            'community_count': len(set(self.communities.values())),
            'community_sizes': self.community_sizes,
            'hub_numbers': [],
            'bridge_numbers': []
        }
        
        # Find hub numbers (high centrality)
        sorted_by_degree = sorted(
            self.degree_centrality.items(),
            key=lambda x: x[1],
            reverse=True
        )
        insights['hub_numbers'] = [num for num, _ in sorted_by_degree[:5]]
        
        # Numbers that connect different communities
        if HAS_NETWORKX and len(self.cooccurrence_graph.edges()) > 0:
            try:
                betweenness = nx.betweenness_centrality(self.cooccurrence_graph)
                sorted_between = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
                insights['bridge_numbers'] = [num for num, _ in sorted_between[:5]]
            except Exception:
                pass
        
        return insights
    
    def get_top_recommendations(self, n: int = 10) -> List[int]:
        """Get top N recommended numbers based on graph analysis"""
        scores = self.get_graph_based_scores()
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in sorted_nums[:n]]


if __name__ == "__main__":
    print("=== Number Graph Analyzer Test ===")
    print(f"NetworkX available: {HAS_NETWORKX}")
    
    analyzer = NumberGraphAnalyzer()
    
    print(f"\nTop 10 by PageRank: {analyzer.get_top_by_pagerank(10)}")
    
    print(f"\nStrongest Number Pairs:")
    for n1, n2, count in analyzer.get_strong_pairs(5):
        print(f"  {n1} ↔ {n2}: {count} co-occurrences")
    
    insights = analyzer.get_graph_insights()
    print(f"\nCommunity Count: {insights['community_count']}")
    print(f"Hub Numbers: {insights['hub_numbers']}")
    
    print(f"\nGraph-based Top 10 Recommendations:")
    top_10 = analyzer.get_top_recommendations(10)
    print(f"  {sorted(top_10)}")
