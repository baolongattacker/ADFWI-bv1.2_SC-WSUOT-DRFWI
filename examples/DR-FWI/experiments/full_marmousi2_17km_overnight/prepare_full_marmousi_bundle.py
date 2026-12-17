"""在独立目录冻结全尺寸双网格散射场，炮、时间、检波道排列。"""
import argparse
import gzip
import struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt
from full_common import HERE, ROOT, FROZEN, RESULTS, BANDS, UUIDS, HOLD, environment, now, base
from workflow.data_io import (require, read_json, save_json, sha256, backend_fingerprint,
    cosine_record_taper, write_observation_bundle, load_data)

SOURCE = ROOT/"examples/datasets/marmousi2_source"
SAMPLE = [0,27,56,83]


def decode(path):
    """读取本数据集大端固定道长 SEG-Y，按仓库单位约定返回 SI [z,x] 和头信息。"""
    with gzip.open(path) as stream:
        buf = stream.read()
    nz,_,fmt = struct.unpack_from(">3H",buf,3220)
    require(nz==2801 and fmt in (1,5),"SEG-Y 格式或深度点数异常")
    words = np.frombuffer(buf,offset=3600,dtype=">u4").reshape(-1,60+nz)
    require(len(words)==13601 and np.all((words[:,28]&65535)==nz),"道头或横向点数异常")
    w = words[:,60:]
    if fmt==1:
        require(not (w>>31).any(),"物性出现负值")
        raw = np.ldexp((w&0xffffff).astype(np.float32),4*((w>>24).astype(np.int32)-64)-24)
    else:
        raw = w.view(">f4").astype(np.float32)
    a = raw.T*1000
    require(np.isfinite(a).all() and a.min()>0,"物性异常")
    last = int(np.flatnonzero((a!=a[0,0]).any(axis=1))[0]-1)
    return a,dict(format_code=fmt,shape_zx=list(a.shape),scale_to_SI=1000,
                  min=float(a.min()),max=float(a.max()),last_water_row=last,
                  d1_header=struct.unpack_from(">f",buf,3780)[0])


def grids(args):
    """校验三份压缩包，按 1.25 m 节点逐偶抽取，返回嵌套的 25/12.5 m 物性及采集参数。"""
    hashes = {name:val for val,name in (s.split() for s in (SOURCE/"checksums.sha256").read_text().splitlines())}
    require(set(hashes)=={k+"_marmousi-ii.segy.gz" for k in ("vp","vs","density")}
            and all(sha256(SOURCE/k)==v for k,v in hashes.items()),"源数据指纹异常")
    v,vm = decode(SOURCE/"vp_marmousi-ii.segy.gz")
    r,rm = decode(SOURCE/"density_marmousi-ii.segy.gz")
    require(vm["last_water_row"]==rm["last_water_row"]==360 and vm["d1_header"]==1.25,"水层或网格异常")
    bounds = [int(np.floor((vm["min"]-50)/100)*100),int(np.ceil((vm["max"]+50)/100)*100)]
    vp,rho = [a[::10,::10].copy() for a in (v,r)]
    z = np.arange(281)*12.5
    fit = np.polyfit(z[37:],vp[37:].mean(axis=1,dtype=np.float64),1)
    if args.init_mode=="linear_1d":
        start = np.broadcast_to(np.polyval(fit,z)[:,None],vp.shape).astype(np.float32)
    else:
        require(args.init_smooth_sigma_m>0,"平滑尺度需为正")
        start = vp.copy()
        start[37:] = gaussian_filter(vp[37:],args.init_smooth_sigma_m/12.5,mode="nearest")
    start[:37] = vp[:37]
    np.clip(start,*bounds,out=start)
    if args.rho_mode=="gardner":
        rho[37:] = 310*vp[37:]**.25
    elif args.rho_mode=="constant":
        require(args.constant_rho>0,"常密度需为正")
        rho[37:] = args.constant_rho
    meta = dict(hashes=hashes,vp_m_s=vm,rho_kg_m3=rm,extent_xz_m=[17000,3500],
                extent_source="ADFWI/utils/velocityDemo.py endpoint convention",
                spacing_raw_xz_m=[17000/(v.shape[1]-1),3500/(v.shape[0]-1)],seafloor_z_m=450,
                vp_bounds_m_s=bounds,linear_slope_intercept=fit.tolist(),settings=vars(args),
                sampling="raw every 10th node, coarse every other fine node",grids=[])
    models = []
    for k in (1,2):
        stride = 3-k
        sx,rx = np.arange(8,673,8)*k,np.arange(0,681,2)*k
        model = dict(vp_true=vp[::stride,::stride].copy(),vp_start=start[::stride,::stride].copy(),
                     rho=rho[::stride,::stride].copy(),dx_m=25/k,dz_m=25/k,dt_s=.002/k,
                     water_rows=18*k+1,bounds=bounds,source_x=sx,source_z=np.full_like(sx,k),
                     receiver_x=rx,receiver_z=np.full_like(rx,k),train_indices=np.setdiff1d(np.arange(84),HOLD),
                     holdout_indices=np.array(HOLD))
        a = model["vp_true"]
        require(a.shape==(140*k+1,680*k+1) and len(sx)==84 and len(rx)==341 and
                np.all(sx+sx[::-1]==680*k) and np.all(a[:18*k+1]==1500),"几何或水层异常")
        meta["grids"].append(dict(shape_zx=list(a.shape),water_rows=model["water_rows"],
            vp_m_s=[float(a.min()),float(a.max())],low_speed_nodes=int((a<1400).sum())))
        models.append(model)
    save_json(RESULTS/"source.json",meta)
    print(now(),meta,flush=True)
    return models,meta


def wave(hz):
    """按 V4-DW 的 1 ms Ricker 和双侧 2 s 补零 SOS 配方生成 FP32 注入序列。"""
    recipe = read_json(HERE.parent/"a100_multiscale_v4_dw/config.json")["wavelet"]
    require([recipe[k] for k in ("ricker_hz","delay_s","order","padding_s","source_taper_s")]==
            [10,.8,4,2,.25],"V4 子波参数变化")
    t = np.arange(9001)*.001
    q = (np.pi*10*(t-.8))**2
    master = ((1-2*q)*np.exp(-q)).astype(np.float32)
    sos = butter(4,hz,btype="bandpass",fs=1000,output="sos")
    w = sosfiltfilt(sos,np.pad(master,2000))[2000:-2000].astype(np.float32)
    return (w*.5*(1-np.cos(np.pi*np.clip(t/.25,0,1)))).astype(np.float32)


def mask(m):
    """按物理偏移距 m 返回全炮有效道布尔矩阵。"""
    return abs(m["source_x"][:,None]-m["receiver_x"])*m["dx_m"]<=11000


def propagate(m,w,cells,ids,water,device):
    """在指定物理卡正演一组炮，返回有限压力 Pa，强制内部步长不细分。"""
    from workflow.model_loss import operator
    vp,rho = m["vp_true"],m["rho"]
    if water:
        vp,rho = np.full_like(vp,vp[0,0]),np.full_like(rho,rho[0,0])
    case = dict(m,rho=rho,source_x=m["source_x"][ids],source_z=m["source_z"][ids])
    with torch.cuda.device(device),torch.no_grad():
        prop,_ = operator(case,vp,w,cells,device,cfg=base(int(len(w)==9001),m["bounds"][1]),bounds=m["bounds"])
        p = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
        require(prop.last_run_info.step_ratio==1 and p.shape==(len(ids),len(w),341)
                and np.isfinite(p).all(),"CFL 或压力异常")
    return p


def scatter(m,w,cells,ids):
    """双卡按炮切分，返回扣直达并加尾窗的散射场、未加窗均匀水直达场。"""
    print(now(),len(w),cells,len(ids),"shots",flush=True)
    chunks = np.array_split(ids,2)
    fields = []
    for water in (True,False):
        jobs = [pool.submit(propagate,m,w,cells,ix,water,f"cuda:{i}") for i,ix in enumerate(chunks)]
        fields.append(np.concatenate([j.result() for j in jobs]))
    direct,true = fields
    true -= direct
    true *= cosine_record_taper(len(w),m["dt_s"],.5)[None,:,None]
    return true,direct


def error(a,b,valid):
    """计算逐炮和合并有效道相对 L2，FP64 能量规约。"""
    sums = []
    for x,y,keep in zip(a,b,valid,strict=True):
        ref = y[:,keep].astype(float)
        sums.append([np.square(x[:,keep]-ref).sum(),np.square(ref).sum()])
    n,d = np.array(sums).T
    require(np.isfinite(n+d).all() and (d>0).all(),"散射场非有限或零能量")
    return dict(relative_l2=float(np.sqrt(n.sum()/d.sum())),per_shot=np.sqrt(n/d).tolist())


def freeze(part,m,bands,qc,meta,reference):
    """写入全部压力、掩码及采样元数据，按训练接口逐频带复读验收。"""
    dest = FROZEN[part]
    cfg = base(part,m["bounds"][1])
    fp = dict(backend_fingerprint(cfg),reference_pml_cells=reference,inversion_pml_cells=20)
    write_observation_bundle(dest,backend_fp=fp,**m,bands=bands,provenance=dict(source=meta,
        runtime=qc["runtime"],script_sha256=sha256(__file__),reference_dx_m=12.5 if reference==160 else 25.))
    for key,payload in bands.items():
        b = load_data(cfg,stage=dict(file=key,band_hz=BANDS[key]))
        for prefix,ids in (("",m["train_indices"]),("holdout_",m["holdout_indices"])):
            np.testing.assert_array_equal(b[prefix+"ids"]-1,ids)
            for k in ("mask","obs","direct"):
                np.testing.assert_array_equal(b[prefix+k],payload[k][ids])
        require(b["obs_preprocessed"] and np.array_equal(b["pulse"],payload["wavelet"]),"归档复读失败")
        del b
    qc.update(manifest_sha256=sha256(dest/"manifest.json"),load_data=True,step_ratio=1,
              passed=all(row["relative_l2"]<.02 for row in qc["cpml"].values()),finished=now())
    save_json(dest/"qc_report.json",qc)
    print(now(),dest.name,"passed",qc["passed"],flush=True)


def prepare(args):
    """执行四炮跨网格分支判定和双网格全炮 CPML 校验，失败禁止训练。"""
    require(not any(p.exists() for p in FROZEN),"保护已建归档")
    (coarse,fine),meta = grids(args)
    runtime = environment()
    require(runtime["packages"]["deepwave"]=="0.1.0" and torch.cuda.device_count()==2,"版本或设备异常")
    for i,uuid in enumerate(UUIDS):
        require(str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")==uuid[4:]
                and torch.cuda.get_device_name(i)=="NVIDIA A10","A10 绑定异常")
    q = [dict(runtime=runtime,passed=False,cpml={},limit=.02,metric="pooled valid traces relative L2") for _ in range(2)]
    ids = np.arange(84)
    bands = [{},{}]
    for key,hz in BANDS.items():
        w = wave(hz)
        ref,_ = scatter(fine,w,160,ids)
        if key=="band_8p5":
            wc = w[::2].copy()
            small,d = scatter(coarse,wc,20,np.array(SAMPLE))
            cross = error(small,ref[SAMPLE,::2],mask(coarse)[SAMPLE])
            cross.update(indices=SAMPLE,threshold=.03)
            use_native = cross["relative_l2"]>.03
            print("cross",cross,flush=True)
            remaining = np.setdiff1d(ids,SAMPLE)
            replay,direct = [np.empty((84,4501,341),np.float32) for _ in range(2)]
            replay[SAMPLE],direct[SAMPLE] = small,d
            replay[remaining],direct[remaining] = scatter(coarse,wc,20,remaining)
            if use_native:
                obs,_ = scatter(coarse,wc,120,ids)
                cross["native120_vs_fine160"] = error(obs[SAMPLE],ref[SAMPLE,::2],mask(coarse)[SAMPLE])
            else:
                obs = ref[:,::2].copy()
            q[0].update(cross_grid=cross,reference="25m/120" if use_native else "12.5m/160 decimated")
            q[0]["cpml"][key] = error(replay,obs,mask(coarse))
            bands[0][key] = dict(obs=obs,direct=direct,wavelet=wc,mask=mask(coarse),band_hz=hz,
                obs_preprocessed=True,preprocessing=base(0,coarse["bounds"][1])["preprocessing"])
            freeze(0,coarse,bands[0],q[0],meta,120 if use_native else 160)
        replay,direct = scatter(fine,w,20,ids)
        q[1]["cpml"][key] = error(replay,ref,mask(fine))
        print(key,"CPML",q[1]["cpml"][key]["relative_l2"],flush=True)
        bands[1][key] = dict(obs=ref,direct=direct,wavelet=w,mask=mask(fine),band_hz=hz,
            obs_preprocessed=True,preprocessing=base(1,fine["bounds"][1])["preprocessing"])
    freeze(1,fine,bands[1],q[1],meta,160)
    require(all(row["passed"] for row in q),"CPML 门禁失败")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-mode",choices=["linear_1d","gaussian_smooth"],default="linear_1d")
    parser.add_argument("--init-smooth-sigma-m",type=float,default=500.)
    parser.add_argument("--rho-mode",choices=["true_segy","gardner","constant"],default="true_segy")
    parser.add_argument("--constant-rho",type=float,default=2200.)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        prepare(parser.parse_args())
