from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from .metrics import user_items


class PopularityModel:
    name = "popularity"

    def fit(self, train: pd.DataFrame, all_items: list[object], seed: int) -> None:
        counts = train["item_id"].value_counts()
        self.scores = {item: float(count) for item, count in counts.items()}

    def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
        return np.array([self.scores.get(item, 0.0) for item in candidates], dtype=float)


class ItemKNNModel:
    name = "itemknn"

    def __init__(self, neighbors: int = 50) -> None:
        self.neighbors = neighbors

    def fit(self, train: pd.DataFrame, all_items: list[object], seed: int) -> None:
        self.user_history = user_items(train)
        self.item_to_index = {item: idx for idx, item in enumerate(all_items)}
        users = list(train["user_id"].unique())
        user_to_index = {user: idx for idx, user in enumerate(users)}
        rows = [self.item_to_index[item] for item in train["item_id"]]
        cols = [user_to_index[user] for user in train["user_id"]]
        data = np.ones(len(rows), dtype=np.float32)
        item_user = sparse.csr_matrix((data, (rows, cols)), shape=(len(all_items), len(users)))

        n_neighbors = min(self.neighbors + 1, len(all_items))
        model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        model.fit(item_user)
        distances, indices = model.kneighbors(item_user)

        self.neighbor_scores: dict[object, dict[object, float]] = {}
        for item, item_index in self.item_to_index.items():
            scores: dict[object, float] = {}
            for distance, neighbor_index in zip(distances[item_index], indices[item_index]):
                if neighbor_index == item_index:
                    continue
                neighbor_item = all_items[int(neighbor_index)]
                scores[neighbor_item] = max(0.0, 1.0 - float(distance))
            self.neighbor_scores[item] = scores

    def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
        history = self.user_history.get(user_id, set())
        values = []
        for item in candidates:
            values.append(sum(self.neighbor_scores.get(history_item, {}).get(item, 0.0) for history_item in history))
        return np.array(values, dtype=float)


class BPRMFModel:
    name = "bpr_mf"

    def __init__(self, factors: int, epochs: int, learning_rate: float, regularization: float) -> None:
        self.factors = factors
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization

    def fit(self, train: pd.DataFrame, all_items: list[object], seed: int) -> None:
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        users = list(train["user_id"].unique())
        self.user_to_index = {user: idx for idx, user in enumerate(users)}
        self.item_to_index = {item: idx for idx, item in enumerate(all_items)}
        self.user_history = user_items(train)

        pairs = [
            (self.user_to_index[user], self.item_to_index[item])
            for user, item in train[["user_id", "item_id"]].itertuples(index=False)
            if user in self.user_to_index and item in self.item_to_index
        ]
        all_item_indices = set(range(len(all_items)))
        history_indices = {
            self.user_to_index[user]: {self.item_to_index[item] for item in items if item in self.item_to_index}
            for user, items in self.user_history.items()
            if user in self.user_to_index
        }
        negative_candidates = {
            user_index: np.array(sorted(all_item_indices - seen), dtype=int)
            for user_index, seen in history_indices.items()
            if all_item_indices - seen
        }
        pairs = [(user_index, item_index) for user_index, item_index in pairs if user_index in negative_candidates]
        if not pairs:
            self.user_factors = np.zeros((len(users), self.factors), dtype=np.float32)
            self.item_factors = np.zeros((len(all_items), self.factors), dtype=np.float32)
            return

        device = torch.device("cpu")
        user_factors = torch.nn.Embedding(len(users), self.factors, device=device)
        item_factors = torch.nn.Embedding(len(all_items), self.factors, device=device)
        torch.nn.init.normal_(user_factors.weight, mean=0.0, std=0.05)
        torch.nn.init.normal_(item_factors.weight, mean=0.0, std=0.05)
        optimizer = torch.optim.Adam(
            list(user_factors.parameters()) + list(item_factors.parameters()),
            lr=self.learning_rate,
        )
        user_indices = np.array([user_index for user_index, _ in pairs], dtype=np.int64)
        positive_indices = np.array([item_index for _, item_index in pairs], dtype=np.int64)
        batch_size = 4096

        # ponytail: full propagation per batch is enough for smoke; cache per epoch if 500k+ runs get slow.
        for _ in range(self.epochs):
            order = rng.permutation(len(user_indices))
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                user_batch = user_indices[batch]
                positive_batch = positive_indices[batch]
                negative_batch = np.array(
                    [rng.choice(negative_candidates[int(user_index)]) for user_index in user_batch],
                    dtype=np.int64,
                )

                user_tensor = torch.as_tensor(user_batch, dtype=torch.long, device=device)
                positive_tensor = torch.as_tensor(positive_batch, dtype=torch.long, device=device)
                negative_tensor = torch.as_tensor(negative_batch, dtype=torch.long, device=device)
                user_vec = user_factors(user_tensor)
                positive_vec = item_factors(positive_tensor)
                negative_vec = item_factors(negative_tensor)
                positive_score = (user_vec * positive_vec).sum(dim=1)
                negative_score = (user_vec * negative_vec).sum(dim=1)
                loss = -torch.nn.functional.logsigmoid(positive_score - negative_score).mean()
                loss = loss + self.regularization * (
                    user_vec.square().mean() + positive_vec.square().mean() + negative_vec.square().mean()
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.user_factors = user_factors.weight.detach().cpu().numpy()
        self.item_factors = item_factors.weight.detach().cpu().numpy()

    def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
        user_index = self.user_to_index.get(user_id)
        if user_index is None:
            return np.zeros(len(candidates), dtype=float)
        item_indices = [self.item_to_index.get(item) for item in candidates]
        scores = np.zeros(len(candidates), dtype=float)
        valid_positions = [idx for idx, item_index in enumerate(item_indices) if item_index is not None]
        if valid_positions:
            valid_item_indices = [item_indices[idx] for idx in valid_positions]
            scores[valid_positions] = self.item_factors[valid_item_indices] @ self.user_factors[user_index]
        return scores


class LightGCNModel:
    name = "lightgcn"

    def __init__(self, factors: int, layers: int, epochs: int, learning_rate: float, regularization: float) -> None:
        self.factors = factors
        self.layers = layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization

    def fit(self, train: pd.DataFrame, all_items: list[object], seed: int) -> None:
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        users = list(train["user_id"].unique())
        self.user_to_index = {user: idx for idx, user in enumerate(users)}
        self.item_to_index = {item: idx for idx, item in enumerate(all_items)}
        self.user_history = user_items(train)

        pairs = [
            (self.user_to_index[user], self.item_to_index[item])
            for user, item in train[["user_id", "item_id"]].itertuples(index=False)
            if user in self.user_to_index and item in self.item_to_index
        ]
        all_item_indices = set(range(len(all_items)))
        history_indices = {
            self.user_to_index[user]: {self.item_to_index[item] for item in items if item in self.item_to_index}
            for user, items in self.user_history.items()
            if user in self.user_to_index
        }
        negative_candidates = {
            user_index: np.array(sorted(all_item_indices - seen), dtype=int)
            for user_index, seen in history_indices.items()
            if all_item_indices - seen
        }
        pairs = [(user_index, item_index) for user_index, item_index in pairs if user_index in negative_candidates]
        if not pairs:
            self.user_factors = np.zeros((len(users), self.factors), dtype=np.float32)
            self.item_factors = np.zeros((len(all_items), self.factors), dtype=np.float32)
            return

        device = torch.device("cpu")
        user_embedding = torch.nn.Embedding(len(users), self.factors, device=device)
        item_embedding = torch.nn.Embedding(len(all_items), self.factors, device=device)
        torch.nn.init.normal_(user_embedding.weight, mean=0.0, std=0.05)
        torch.nn.init.normal_(item_embedding.weight, mean=0.0, std=0.05)
        adjacency = self._adjacency(pairs, len(users), len(all_items), torch, device)
        optimizer = torch.optim.Adam(
            list(user_embedding.parameters()) + list(item_embedding.parameters()),
            lr=self.learning_rate,
        )
        user_indices = np.array([user_index for user_index, _ in pairs], dtype=np.int64)
        positive_indices = np.array([item_index for _, item_index in pairs], dtype=np.int64)
        batch_size = 4096

        for _ in range(self.epochs):
            order = rng.permutation(len(user_indices))
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                user_batch = user_indices[batch]
                positive_batch = positive_indices[batch]
                negative_batch = np.array(
                    [rng.choice(negative_candidates[int(user_index)]) for user_index in user_batch],
                    dtype=np.int64,
                )

                user_tensor = torch.as_tensor(user_batch, dtype=torch.long, device=device)
                positive_tensor = torch.as_tensor(positive_batch, dtype=torch.long, device=device)
                negative_tensor = torch.as_tensor(negative_batch, dtype=torch.long, device=device)
                user_factors, item_factors = self._propagate(user_embedding, item_embedding, adjacency, torch)
                user_vec = user_factors[user_tensor]
                positive_vec = item_factors[positive_tensor]
                negative_vec = item_factors[negative_tensor]
                positive_score = (user_vec * positive_vec).sum(dim=1)
                negative_score = (user_vec * negative_vec).sum(dim=1)
                loss = -torch.nn.functional.logsigmoid(positive_score - negative_score).mean()
                loss = loss + self.regularization * (
                    user_vec.square().mean() + positive_vec.square().mean() + negative_vec.square().mean()
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            user_factors, item_factors = self._propagate(user_embedding, item_embedding, adjacency, torch)
        self.user_factors = user_factors.detach().cpu().numpy()
        self.item_factors = item_factors.detach().cpu().numpy()

    def _adjacency(self, pairs: list[tuple[int, int]], user_count: int, item_count: int, torch: object, device: object) -> object:
        rows = np.array([user for user, _ in pairs] + [user_count + item for _, item in pairs], dtype=np.int64)
        cols = np.array([user_count + item for _, item in pairs] + [user for user, _ in pairs], dtype=np.int64)
        degree = np.bincount(rows, minlength=user_count + item_count).astype(np.float32)
        values = 1.0 / np.sqrt(degree[rows] * degree[cols])
        indices = torch.as_tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
        values_tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
        torch.sparse.check_sparse_tensor_invariants.disable()
        return torch.sparse_coo_tensor(
            indices,
            values_tensor,
            (user_count + item_count, user_count + item_count),
        ).coalesce()

    def _propagate(self, user_embedding: object, item_embedding: object, adjacency: object, torch: object) -> tuple[object, object]:
        combined = torch.cat([user_embedding.weight, item_embedding.weight], dim=0)
        outputs = [combined]
        for _ in range(self.layers):
            combined = torch.sparse.mm(adjacency, combined)
            outputs.append(combined)
        final = torch.stack(outputs, dim=0).mean(dim=0)
        return final[: user_embedding.num_embeddings], final[user_embedding.num_embeddings :]

    def score(self, user_id: object, candidates: list[object]) -> np.ndarray:
        user_index = self.user_to_index.get(user_id)
        if user_index is None:
            return np.zeros(len(candidates), dtype=float)
        item_indices = [self.item_to_index.get(item) for item in candidates]
        scores = np.zeros(len(candidates), dtype=float)
        valid_positions = [idx for idx, item_index in enumerate(item_indices) if item_index is not None]
        if valid_positions:
            valid_item_indices = [item_indices[idx] for idx in valid_positions]
            scores[valid_positions] = self.item_factors[valid_item_indices] @ self.user_factors[user_index]
        return scores


def build_model(name: str, config: dict[str, Any]) -> object:
    runtime = config.get("runtime", {})
    if name == "popularity":
        return PopularityModel()
    if name == "itemknn":
        return ItemKNNModel(neighbors=int(runtime.get("itemknn_neighbors", 50)))
    if name == "bpr_mf":
        return BPRMFModel(
            factors=int(runtime.get("bpr_factors", 32)),
            epochs=int(runtime.get("bpr_epochs", 3)),
            learning_rate=float(runtime.get("bpr_learning_rate", 0.01)),
            regularization=float(runtime.get("bpr_regularization", 0.001)),
        )
    if name == "lightgcn":
        return LightGCNModel(
            factors=int(runtime.get("lightgcn_factors", runtime.get("bpr_factors", 32))),
            layers=int(runtime.get("lightgcn_layers", 2)),
            epochs=int(runtime.get("lightgcn_epochs", runtime.get("bpr_epochs", 3))),
            learning_rate=float(runtime.get("lightgcn_learning_rate", runtime.get("bpr_learning_rate", 0.01))),
            regularization=float(runtime.get("lightgcn_regularization", runtime.get("bpr_regularization", 0.001))),
        )
    raise ValueError(f"Unsupported baseline: {name}")
