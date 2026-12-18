"""S2.4 CPU 验收。无波场，检查正式 CNN 权重、掩码和小网格拒步回滚。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from workflow.config import load_config, resolve_stages
from workflow.model_loss import make_network
from workflow.engine import _gradients, _make_optimizer_and_scheduler, guarded_step
from workflow._step_guard import PhysicalStepGuard, StepRejected


def test_cnn_freeze():
    """从正式 YAML 读取两块结构，在 CPU 上核对原始画布、冻结参数和一次实际 Adam 更新。"""
    cfg = load_config(OUT/"cnn_2blk_fnn_only_ws_20.yaml",training=True)
    tr = cfg["training"]
    net = make_network("deep_cnn","cpu",center_sediment=tr["center_sediment"],
                       **{k:v for k,v in tr.items() if k.startswith("cnn_")})
    cnn = net.network.backbone
    initial = json.loads((OUT.parent/"s2_cnn_diag/s23c_split.json").read_text())["models"]["CNN_2blk"]["info"]
    weight = cnn.FNN_in[0].weight
    assert hashlib.sha256(weight.detach().numpy().tobytes()).hexdigest()==initial["W_sha256"]
    frozen = {k:p.detach().clone() for k,p in net.named_parameters() if not p.requires_grad}
    conv = b"".join(v.numpy().tobytes() for v in frozen.values())
    assert hashlib.sha256(conv).hexdigest()==initial["conv_sha256"]
    assert weight.requires_grad and weight.shape==(64*56*152,100)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==54476800
    assert sum(p.numel() for p in frozen.values())==41216
    with torch.no_grad():
        features = cnn.FNN_in(cnn.random_latent_vector)
        assert features.shape==(1,64,56,152)
        for block in cnn.CNN_Blocks:
            features = block(features)
        raw = cnn.CNN_out(features)[0,0]*cnn.unit
        assert raw.shape==(224,608) and torch.equal(raw[1:222,3:604],cnn())
    optimizer,_ = _make_optimizer_and_scheduler(net,resolve_stages(cfg)[0],tr)
    assert optimizer.param_groups[0]["params"]==[weight]
    delta = net()
    assert delta.shape==(221,601) and delta.count_nonzero()==0
    delta.sum().backward()
    assert list(_gradients(net))==["network.backbone.FNN_in.0.weight"]
    optimizer.step()
    assert list(optimizer.state)==[weight]
    with torch.no_grad():
        updated = net()
        assert updated[:37].count_nonzero()==0 and updated[37:].count_nonzero()>0
        for k,p in net.named_parameters():
            if k in frozen:
                assert p.grad is None and torch.equal(p.view(torch.uint8),frozen[k].view(torch.uint8))


def test_frozen_guard_rollback():
    """小网格强制拒步，核验完整参数、梯度、非空 Adam 动量和调度器恢复。"""
    cfg = load_config(OUT/"cnn_2blk_fnn_only_ws_20.yaml",training=True)
    net = make_network("deep_cnn","cpu",shape=(16,24),water_rows=2,center_sediment=False,
                       cnn_channels=(4,4,2),cnn_freeze_conv=True,cnn_unit=1.)
    opt,sch = _make_optimizer_and_scheduler(net,resolve_stages(cfg)[0],cfg["training"])
    net().sum().backward()
    opt.step()
    sch.step()
    opt.zero_grad(set_to_none=True)
    net().sum().backward()
    weights,adam,schedule=deepcopy((net.state_dict(),opt.state_dict(),sch.state_dict()))
    grad=net.network.backbone.FNN_in[0].weight.grad.clone()
    mask=torch.ones(16,24,dtype=torch.bool)
    mask[:2]=False
    guard=PhysicalStepGuard(mask,{},(1400.,4800.),max_retries=1)
    with pytest.raises(StepRejected) as exc:
        guarded_step(guard,net,opt,sch,2000+net().detach(),lambda:2000+net(),
                     evaluate=lambda:2.,current_loss=1.)
    assert len(exc.value.attempts)==2 and all("objective" in a["reasons"] for a in exc.value.attempts)
    assert all(torch.equal(v,weights[k]) for k,v in net.state_dict().items())
    assert opt.state_dict()["param_groups"]==adam["param_groups"] and sch.state_dict()==schedule
    assert all(torch.equal(v,adam["state"][0][k]) for k,v in opt.state_dict()["state"][0].items())
    assert torch.equal(net.network.backbone.FNN_in[0].weight.grad,grad)
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
