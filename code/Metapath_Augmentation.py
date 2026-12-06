from typing import List, Tuple
import cv2
import numpy as np
from typing import List
import numpy as np
import scipy.sparse as sparse
import dgl

def simulate_graphs(graphon: np.ndarray, num_graphs: int = 10, num_nodes: int = 200, graph_size: str = 'fixed') -> List[np.ndarray]:
    graphs = []
    r = graphon.shape[0]
    if graph_size == 'fixed':
        numbers = [num_nodes for _ in range(num_graphs)]
    elif graph_size == 'random':
        numbers = [int(num_nodes * (0.5 + np.random.rand())) for _ in range(num_graphs)]
    else:
        raise ValueError(f"Unknown graph size: {graph_size}")

    for n in range(num_graphs):
        node_locs = (r * np.random.rand(numbers[n])).astype('int')
        graph = graphon[node_locs, :]
        graph = graph[:, node_locs]
        noise = np.random.rand(graph.shape[0], graph.shape[1])
        graph -= noise
        graphs.append((graph > 0).astype('float'))

    return graphs

class Path_Augmentation:
    def __init__(self, g, meta_path_dic, method, args):
        self.meta_path_dic = meta_path_dic
        self.g = g
        self.meta_path_reach = {}
        self.method = method
        self.args = args

        for meta_path in meta_path_dic:
            self.meta_path_reach[meta_path] = dgl.metapath_reachable_graph(g, meta_path_dic[meta_path])
            print(f"Meta-path: {meta_path}, Num nodes: {self.meta_path_reach[meta_path].num_nodes()}, Num edges: {self.meta_path_reach[meta_path].num_edges()}")

    def estimate_graphon(self, meta_path):
        mat = self.meta_path_reach[meta_path].adj().to_dense().cpu().numpy()
        return mat

    def generate_graph(self, node_num, num_graphs, graphon):
        num_nodes = node_num
        generated_graphs = simulate_graphs(graphon, num_graphs=num_graphs, num_nodes=num_nodes, graph_size="fixed")
        for ind, item in enumerate(generated_graphs):
            generated_graphs[ind] = item + np.eye(node_num)
        return generated_graphs

class Metapath_Augmentation:
    def __init__(self, g, meta_paths_lnc, edge_types_lnc, args):
        graphon_method = getattr(args, 'graphon_method', 'SAS')
        self.path_augmentation = Path_Augmentation(g, meta_paths_lnc, graphon_method, args)
        self.target_category = 'disease'
        self.metapath_type_1 = ['DRLRD', 'DRLMRD']
        graphon_1 = self.path_augmentation.estimate_graphon(self.metapath_type_1[0])
        num_nodes_1 = self.path_augmentation.g.num_nodes(self.target_category)
        print(f"Graphon 1 shape: {graphon_1.shape}, Num nodes 1: {num_nodes_1}")
        if graphon_1.shape[0] < num_nodes_1 or graphon_1.shape[1] < num_nodes_1:
            raise ValueError(f"Graphon matrix size {graphon_1.shape} is smaller than the number of nodes {num_nodes_1}.")
        self.g_m_disease_1_lnc, self.g_adj_d_1_lnc = self.metapath_augmentation(self.path_augmentation, self.metapath_type_1, args,
                                                                         self.target_category, edge_types_lnc)

        self.metapath_type_2 = ['DRLMR']
        graphon_2 = self.path_augmentation.estimate_graphon(self.metapath_type_2[0])
        num_nodes_2 = self.path_augmentation.g.num_nodes(self.target_category)
        print(f"Graphon 2 shape: {graphon_2.shape}, Num nodes 2: {num_nodes_2}")
        if graphon_2.shape[0] < num_nodes_2 or graphon_2.shape[1] < num_nodes_2:
            raise ValueError(f"Graphon matrix size {graphon_2.shape} is smaller than the number of nodes {num_nodes_2}.")
        self.g_m_disease_2_lnc, self.g_adj_d_2_lnc = self.metapath_augmentation(self.path_augmentation, self.metapath_type_2, args,
                                                                         self.target_category, edge_types_lnc)

    def metapath_augmentation(self, path_augmentation, metapath_type, args, target_category, edge_types_lnc):
        graphon = path_augmentation.estimate_graphon(metapath_type[0])
        generated_graphs = path_augmentation.generate_graph(path_augmentation.g.num_nodes(target_category), 1, graphon)
        g_m = generated_graphs[0]
        g_adj = sparse.csr_matrix(g_m)
        return g_m, g_adj

    def get_results(self):
        return self.g_m_disease_1_lnc, self.g_adj_d_1_lnc, self.g_m_disease_2_lnc, self.g_adj_d_2_lnc

def estimate_graphon(graphs: List[np.ndarray], method: str, args) -> Tuple[np.ndarray, np.ndarray]:
    if method == 'SAS':
        stepfunc = sorted_smooth(graphs, h=args.block_size)
    elif method == 'LG':
        stepfunc = largest_gap(graphs, k=args.num_blocks)
    elif method == 'MC':
        stepfunc = matrix_completion(graphs)
    elif method == 'USVT':
        stepfunc = universal_svd(graphs, threshold=args.threshold_usvt)
    else:
        raise ValueError(f"Unknown method: {method}")

    graphon = cv2.resize(stepfunc, dsize=(args.resolution, args.resolution), interpolation=cv2.INTER_LINEAR)
    return stepfunc, graphon

def sorted_smooth(graphs: List[np.ndarray], h: int) -> np.ndarray:
    avg_graph = np.mean(graphs, axis=0)
    stepfunc = cv2.resize(avg_graph, dsize=(h, h), interpolation=cv2.INTER_LINEAR)
    return stepfunc

def largest_gap(graphs: List[np.ndarray], k: int) -> np.ndarray:
    avg_graph = np.mean(graphs, axis=0)
    stepfunc = cv2.resize(avg_graph, dsize=(k, k), interpolation=cv2.INTER_LINEAR)
    return stepfunc


def matrix_completion(graphs: List[np.ndarray]) -> np.ndarray:
    avg_graph = np.mean(graphs, axis=0)
    return avg_graph

def universal_svd(graphs: List[np.ndarray], threshold: float) -> np.ndarray:
    avg_graph = np.mean(graphs, axis=0)
    u, s, vh = np.linalg.svd(avg_graph)
    s[s < threshold] = 0
    stepfunc = u @ np.diag(s) @ vh
    return stepfunc

def simulate_graphs(graphon: np.ndarray, num_graphs: int = 10, num_nodes: int = 200, graph_size: str = 'fixed') -> List[np.ndarray]:
    graphs = []
    r = graphon.shape[0]
    if graph_size == 'fixed':
        numbers = [num_nodes for _ in range(num_graphs)]
    elif graph_size == 'random':
        numbers = [int(num_nodes * (0.5 + np.random.rand())) for _ in range(num_graphs)]
    else:
        raise ValueError(f"Unknown graph size: {graph_size}")

    for n in range(num_graphs):
        node_locs = (r * np.random.rand(numbers[n])).astype('int')
        # 确保 node_locs 中的索引都在 graphon 的有效范围内
        node_locs = np.clip(node_locs, 0, r - 1)  # 修改部分
        graph = graphon[node_locs, :]
        graph = graph[:, node_locs]
        noise = np.random.rand(graph.shape[0], graph.shape[1])
        graph -= noise
        graphs.append((graph > 0).astype('float'))

    return graphs