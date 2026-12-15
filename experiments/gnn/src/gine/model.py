"""
GINE model for MolCLR and SNAP pretrained checkpoints.
"""

from pathlib import Path
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import add_self_loops

from src.heads import StandardMLPHead, TaskGroupBranchedHead, resolve_hidden_dims

# constants from the official checkpoints
NUM_ATOM_TYPE = 119
NUM_CHIRALITY_TAG = 3
NUM_BOND_TYPE = 5
NUM_BOND_DIRECTION = 3

SNAP_NUM_ATOM_TYPE = 120
SNAP_NUM_BOND_TYPE = 6
SNAP_VARIANTS = {"contextpred", "attrmask", "edgepred", "infomax"}

PRETRAINED_CHECKPOINT_URLS: dict[str, str] = {
    "molclr": "https://raw.githubusercontent.com/yuyangw/MolCLR/master/ckpt/pretrained_gin/checkpoints/model.pth",
    "contextpred": "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/master/chem/model_gin/contextpred.pth",
    "attrmask": "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/master/chem/model_gin/masking.pth",
    "edgepred": "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/master/chem/model_gin/edgepred.pth",
    "infomax": "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/master/chem/model_gin/infomax.pth",
}
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints" / "gine"

POOLING_FUNCTIONS = {
    "mean": global_mean_pool,
    "sum": global_add_pool,
    "max": global_max_pool,
}


def ensure_checkpoint(
    variant: str,
    checkpoint_path: Path | str | None = None,
) -> Path:
    """Download an official MolCLR or SNAP pretrained checkpoint once if not already saved locally."""
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    ckpt = DEFAULT_CHECKPOINT_DIR / f"{variant}.pth"
    if not ckpt.exists():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PRETRAINED_CHECKPOINT_URLS[variant], ckpt)
    return ckpt


class GINEConv(MessagePassing):
    """GINE message passing layer from MolCLR and SNAP."""

    def __init__(self, emb_dim: int = 300, num_bond_type: int = NUM_BOND_TYPE) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.edge_embedding1 = nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIRECTION, emb_dim)

        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        # add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))[0]

        # add features corresponding to self-loop edges
        self_loop_attr = torch.zeros(x.size(0), 2, dtype=edge_attr.dtype, device=edge_attr.device)
        self_loop_attr[:, 0] = 4  # bond type for self-loop edge
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(
            edge_attr[:, 1]
        )
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return self.mlp(aggr_out)


class GINEBackbone(nn.Module):
    """5-layer GINE encoder (`MolCLR` with `feat_lin(300 -> 512)` or `SNAP` `300`-dim)."""

    def __init__(
        self,
        num_layer: int = 5,
        emb_dim: int = 300,
        feat_dim: int = 512,
        drop_ratio: float = 0.1,
        num_atom_type: int = NUM_ATOM_TYPE,
        num_bond_type: int = NUM_BOND_TYPE,
        use_feat_lin: bool = True,
    ) -> None:
        super().__init__()
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim if use_feat_lin else emb_dim
        self.drop_ratio = drop_ratio

        self.x_embedding1 = nn.Embedding(num_atom_type, emb_dim)
        self.x_embedding2 = nn.Embedding(NUM_CHIRALITY_TAG, emb_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        nn.init.xavier_uniform_(self.x_embedding2.weight.data)

        self.gnns = nn.ModuleList(
            [GINEConv(emb_dim, num_bond_type) for _ in range(num_layer)]
        )
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])
        self.feat_lin: nn.Module = nn.Linear(emb_dim, feat_dim) if use_feat_lin else nn.Identity()

    def forward(self, data: Batch) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])

        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

        return h


class GINEModel(nn.Module):
    """Multi-task 5-layer GINE model supporting MolCLR and SNAP pretrained or scratch variants."""

    def __init__(
        self,
        n_tasks: int = 18,
        pretrained: bool = True,
        checkpoint_path: Path | str | None = None,
        gine_dropout: float = 0.1,
        aggregation: str = "mean",
        head_type: str = "standard",
        head_norm_act: str = "relu",
        ffn_hidden_dim: int | tuple[int, ...] = 256,
        ffn_num_layers: int = 1,
        dropout: float = 0.1,
        branch_dropouts: tuple[float, ...] | None = None,
        variant: str = "molclr",
    ) -> None:
        super().__init__()
        self.n_tasks = n_tasks
        self.pretrained = pretrained
        self.aggregation = aggregation
        self.pool = POOLING_FUNCTIONS[aggregation]
        self.head_type = head_type
        self.variant = variant

        is_snap = variant in SNAP_VARIANTS or variant == "snap_scratch"
        self.backbone = GINEBackbone(
            num_layer=5,
            emb_dim=300,
            feat_dim=512,
            drop_ratio=gine_dropout,
            num_atom_type=SNAP_NUM_ATOM_TYPE if is_snap else NUM_ATOM_TYPE,
            num_bond_type=SNAP_NUM_BOND_TYPE if is_snap else NUM_BOND_TYPE,
            use_feat_lin=not is_snap,
        )
        if pretrained:
            ckpt_file = ensure_checkpoint(variant, checkpoint_path)
            self.load_pretrained_backbone(ckpt_file)

        in_dim = self.backbone.feat_dim  # 512 for MolCLR (after feat_lin), 300 for SNAP
        hidden_dims = resolve_hidden_dims(ffn_hidden_dim, ffn_num_layers)
        if head_type == "standard":
            self.head: nn.Module = StandardMLPHead(
                input_dim=in_dim,
                n_tasks=n_tasks,
                hidden_dims=hidden_dims,
                dropout=dropout,
                norm_act=head_norm_act,
            )
        elif head_type == "branched":
            if len(hidden_dims) >= 2:
                trunk_dim, branch_dim = hidden_dims[0], hidden_dims[1]
            elif len(hidden_dims) == 1:
                trunk_dim, branch_dim = hidden_dims[0], max(hidden_dims[0] // 2, 128)
            else:
                trunk_dim, branch_dim = 512, 256
            self.head = TaskGroupBranchedHead(
                input_dim=in_dim,
                n_tasks=n_tasks,
                trunk_dim=trunk_dim,
                branch_dim=branch_dim,
                dropout=dropout,
                norm_act=head_norm_act,
                branch_dropouts=branch_dropouts,
                min_herg_dim=64,
            )
        else:
            raise ValueError(
                f"Unsupported head_type '{head_type}' for GINEModel. Choose 'standard' or 'branched'."
            )

    def load_pretrained_backbone(self, ckpt_path: Path) -> None:
        """Load pretrained MolCLR or SNAP backbone weights into `self.backbone`."""
        raw_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # MolCLR's pretraining checkpoint also saved its head (`out_lin.*`), which is discarded during finetuning
        encoder_state = {k: v for k, v in raw_state.items() if not k.startswith("out_lin.")}
        self.backbone.load_state_dict(encoder_state)

    def forward(self, data: Batch) -> torch.Tensor:
        h = self.backbone(data)
        h = self.pool(h, data.batch)
        h = self.backbone.feat_lin(h)  # MolCLR: Linear(300->512), SNAP: Identity()
        return self.head(h)

    def get_encoder_parameters(self) -> list[nn.Parameter]:
        return list(self.backbone.parameters())

    def get_head_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())
