import torch

from models.proposed.contrast_gnn import ContrastGnn
from models.proposed.peer_path_fit import PeerPathFit, SharedPaths


def test_shared_path_fit_agrees_with_candidate_wise_regression():
    # Root = 2, including two sibling leaves and a remote lateral.
    paths = [[2, 0], [2, 0, 1], [2], [2, 0, 3], [2, 4], [2, 4, 5]]
    edges = torch.tensor([(p[-2], p[-1]) for p in paths if len(p) > 1]).T
    edges = torch.cat((edges, edges.flip(0)), 1)
    tree = SharedPaths.build(edges, torch.tensor([0, 0, 4, 0, 0, 0]))
    y = torch.tensor([[2., 3., 1., 3., 1., 1.], [1.]*6], dtype=torch.float64)
    k = torch.tensor([[len(set(a) & set(b))-1 for a in paths] for b in paths], dtype=y.dtype)
    k -= k.mean(1, keepdim=True)
    yc = y-y.mean(1, keepdim=True)
    cov = yc @ k.T
    slope = cov / k.square().sum(1).clamp_min(1e-30)
    expected = torch.stack((slope * cov / yc.square().sum(1, keepdim=True).clamp_min(1e-30), slope), -1)
    torch.testing.assert_close(tree.fit(y), expected)
    torch.testing.assert_close(tree.fit(y, permute=True), tree.fit(y[:, tree.permutation]))
    shifted = y.clone()
    shifted[0, 5] += 4
    assert not torch.equal(tree.fit(y)[0, 1], tree.fit(shifted)[0, 1])


def test_gate_batch_training_and_permutation_scope():
    torch.manual_seed(17)
    edges=torch.tensor([[0,1,1,2,1,3],[1,0,2,1,3,1]])
    x=torch.rand(3,4,9)
    x[:,:,8]=torch.tensor([4,0,0,2])
    model=PeerPathFit(ContrastGnn(in_channels=9,hidden_dim=8,heads=2,
                                 graph_layers=1,dropout=0.,use_depth=False),"gate").eval()
    logits,local,aux,gate=model.components(x,edges)
    torch.testing.assert_close(gate,torch.full_like(gate,.5))
    torch.testing.assert_close(logits,.5*(local+aux))
    torch.testing.assert_close(logits,torch.stack([model.encode(v,edges) for v in x]))
    model.permute=True
    _,permuted_local,_,_=model.components(x,edges)
    torch.testing.assert_close(local,permuted_local)
    model.permute=False
    criterion=torch.nn.CrossEntropyLoss()
    target=torch.tensor([0,1,3])
    model.train()
    loss,_=model.training_loss(x,edges,target,"test",criterion)
    torch.testing.assert_close(loss,criterion(model.encode(x,edges),target))
    loss.backward()
    for module in (model.peer.readout,model.gate,model.aux):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
