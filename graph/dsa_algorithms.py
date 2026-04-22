import collections

class DSA_Graph:
    def __init__(self, directed=True):
        self.adj = collections.defaultdict(list)
        self.directed = directed
        self.nodes = set()

    def add_edge(self, u, v):
        self.adj[u].append(v)
        self.nodes.add(u)
        self.nodes.add(v)
        if not self.directed:
            self.adj[v].append(u)
            
    def get_nodes(self):
        return list(self.nodes)

    def tarjan_scc(self):
        """
        Tarjan's algorithm to find Strongly Connected Components.
        Returns a list of lists, where each sublist is an SCC.
        """
        index_counter = [0]
        stack = []
        lowlink = {}
        index = {}
        result = []

        def strongconnect(node):
            index[node] = index_counter[0]
            lowlink[node] = index_counter[0]
            index_counter[0] += 1
            stack.append(node)

            for neighbor in self.adj.get(node, []):
                if neighbor not in index:
                    strongconnect(neighbor)
                    lowlink[node] = min(lowlink[node], lowlink[neighbor])
                elif neighbor in stack:
                    lowlink[node] = min(lowlink[node], index[neighbor])

            if lowlink[node] == index[node]:
                connected_component = []
                while True:
                    w = stack.pop()
                    connected_component.append(w)
                    if w == node:
                        break
                result.append(connected_component)

        for node in self.get_nodes():
            if node not in index:
                strongconnect(node)

        return result

    def detect_short_cycles(self, max_length=3):
        """
        DFS based simple cycle detector optimized for short cycles.
        Returns cycles of length <= max_length mapping from node to cycle counts.
        """
        cycles = set()
        for start_node in self.get_nodes():
            stack = [(start_node, [start_node])]
            while stack:
                curr_node, path = stack.pop()
                
                if len(path) > max_length + 1:
                    continue
                    
                for neighbor in self.adj.get(curr_node, []):
                    if neighbor == start_node and len(path) > 1:
                        # Found a cycle back to start node
                        cycle = path[:]
                        # Normalize cycle to prevent duplicates (e.g., A-B-A and B-A-B)
                        min_node_idx = cycle[:-1].index(min(cycle[:-1]))
                        norm_cycle = tuple(cycle[:-1][min_node_idx:] + cycle[:-1][:min_node_idx])
                        cycles.add(norm_cycle)
                    elif neighbor not in path:
                        stack.append((neighbor, path + [neighbor]))
                        
        return list(cycles)
