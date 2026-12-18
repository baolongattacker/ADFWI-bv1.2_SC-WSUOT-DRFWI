"""按冻结分频子波直接合成 56 炮三频带压力和直达参考场。"""
from formal_common import HERE, ROOT, FROZEN, BASE, BANDS, HOLD, UUIDS, bind, environment, now
import numpy as np
from pathlib import Path


def errors(candidate, reference, offsets):
    """输入加窗散射压力 [炮,时间,道] 和偏移距 m，按 V4 区域累计 FP64 相对二范数。"""
    rows = []
    late = np.arange(5501)*.001 > 3.5
    for a,b,d in zip(candidate,reference,offsets,strict=True):
        far = d > 4000
        def energies(x):
            """返回单炮各区域压力平方和，远且晚只用于诊断。"""
            w = x*x
            return np.array([w.sum(),w[:,far].sum(),w[late].sum(),w[late][:,far].sum()])
        ref = b.astype(np.float64)
        rows.append([energies(a.astype(np.float64)-ref),energies(ref)])
    values = np.array(rows)
    num,den = values.sum(axis=0)
    names = ["global_domain","far_offset","late","far_and_late"]
    ratios = np.sqrt(num/den)
    return dict(overall=dict(zip(names,ratios.tolist())),pml_max_relative_l2=float(max(ratios[:3])),
                per_shot=[dict(zip(names,[float(np.sqrt(x/y)) if y else None for x,y in zip(n,r)])) for n,r in values])


def prepare(qc):
    """读取 V4-DW 物性和子波，生成 FP32 压力并验证读回的几何、预处理与指纹。"""
    from workflow.data_io import (read_json,sha256,require,backend_fingerprint,cosine_record_taper,
                                  write_observation_bundle,load_data)
    from workflow.model_loss import pressure
    old = HERE.parent/"a100_multiscale_v4_dw/frozen"
    manifest = read_json(old/"manifest.json")
    source = read_json(old/"qc_report.json")
    require(source["passed"] and source["manifest_sha256"]==sha256(old/"manifest.json")
            =="b8fd9f0e2684ece1de3ac09477c084d7a2dbf87571a4962924077d0f40f39c3d","V4-DW 清单变化")
    files = ["models_and_geometry.npz"]+[f"bands/{k}.npz" for k in BANDS]
    hashes = {k:sha256(old/k) for k in files}
    require(all(manifest["artifacts"][k]==v for k,v in hashes.items()),"旧冻结输入异常")
    sx = np.arange(25,576,10,dtype=np.int64)
    train = np.setdiff1d(np.arange(56),HOLD)
    with np.load(old/files[0]) as m:
        vp,start,rho,water,rx,rz = [m[k] for k in ("vp_true","init_linear_fine","rho","water","receiver_x","receiver_z")]
    require(all(a.shape==(221,601) and np.isfinite(a).all() and a.dtype==np.float32 for a in (vp,start,rho))
            and water[:37].all() and not water[37:].any() and rho.min()>0
            and all((a[water]==1500).all() and 1400<=a.min()<=a.max()<=4800 for a in (vp,start))
            and np.array_equal(rx,np.arange(0,601,4)) and np.array_equal(rz,np.full(151,2)),"物性或几何异常")
    geo = dict(source_x=sx,source_z=np.full(56,2,dtype=np.int64),receiver_x=rx,receiver_z=rz)
    taper = cosine_record_taper(5501,.001,.25)
    qc.update(train_indices=train.tolist(),holdout_indices=HOLD,water_rows=37,rho_water_kg_m3=float(rho[0,0]),
              vp_ranges_m_s=[[float(a.min()),float(a.max())] for a in (vp,start)],bands={},limit=.02)
    uniform = np.full_like(vp,1500.)
    uniform_rho = np.full_like(rho,rho[0,0])
    bands = {}
    for key,hz in BANDS.items():
        with np.load(old/f"bands/{key}.npz") as f:
            w = f["wavelet"]
        require(w.shape==(5501,) and w.dtype==np.float32 and np.isfinite(w).all() and w.any(),"子波异常")
        def propagate(v,density,cells):
            """同子波下正演 56 炮，返回 Pa，模型速度 m/s、密度 kg/m³。"""
            print(now(),key,cells,"water" if v is uniform else "truth",flush=True)
            p = pressure(dict(geo,rho=density,dx_m=12.5,dz_m=12.5,dt_s=.001),v,w,cells,"cuda:0",cfg=BASE)
            require(p.shape==(56,5501,151) and p.dtype==np.float32 and np.isfinite(p).all(),"压力异常")
            return p
        obs = (propagate(vp,rho,160)-propagate(uniform,uniform_rho,160))*taper[None,:,None]
        direct = propagate(uniform,uniform_rho,20)
        replay = (propagate(vp,rho,20)-direct)*taper[None,:,None]
        stats = errors(replay,obs,12.5*np.abs(sx[:,None]-rx))
        stats["passed"] = stats["pml_max_relative_l2"]<.02
        qc["bands"][key] = stats
        print(key,stats["overall"],flush=True)
        require(stats["passed"] and np.isfinite(obs).all(),"20/160 CPML 门禁失败")
        bands[key] = dict(obs=obs,direct=direct,taper=taper,wavelet=w,band_hz=hz,
                          obs_preprocessed=True,preprocessing=BASE["preprocessing"])
    fp = dict(backend_fingerprint(BASE),inversion_pml_cells=20,reference_pml_cells=160)
    provenance = dict(old_manifest=source["manifest_sha256"],source_files=hashes,method="direct band wavelet propagation",
                      runtime=qc["runtime"],source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                      [Path(__file__).resolve(),HERE/"formal_common.py",HERE.parents[1]/"workflow/model_loss.py",
                       ROOT/"ADFWI/propagator/acoustic_deepwave.py"]})
    manifest = write_observation_bundle(FROZEN,backend_fp=fp,vp_true=vp,vp_start=start,rho=rho,dx_m=12.5,dz_m=12.5,
                  dt_s=.001,water_rows=37,bounds=(1400,4800),**geo,train_indices=train,holdout_indices=HOLD,
                  bands=bands,provenance=provenance)
    for key,hz in BANDS.items():
        b = load_data(BASE,stage=dict(file=key,band_hz=hz))
        require(np.array_equal(b["ids"]-1,train) and np.array_equal(b["holdout_ids"]-1,HOLD)
                and np.array_equal(~b["sediment"],water) and b["obs_preprocessed"]
                and np.array_equal(b["pulse"],bands[key]["wavelet"]),"读回口径异常")
        for k in ("obs","direct"):
            for prefix,idx in (("",train),("holdout_",HOLD)):
                require(np.array_equal(b[prefix+k],bands[key][k][idx]),"压力读回异常")
    require(all(sha256(FROZEN/k)==v for k,v in manifest["files"].items()),"文件指纹错误")
    qc.update(passed=True,status="passed",manifest_sha256=sha256(FROZEN/"manifest.json"),sha256_verified=True)


if __name__=="__main__":
    bind(UUIDS[0])
    from workflow.data_io import save_json
    FROZEN.mkdir(exist_ok=True)
    if any(FROZEN.iterdir()):
        raise FileExistsError("保留已有冻结文件")
    qc = dict(runtime=environment(),uuid=UUIDS[0],passed=False,status="running")
    try:
        prepare(qc)
    except BaseException as exc:
        qc.update(status="failed",error=repr(exc))
        raise
    finally:
        save_json(FROZEN/"qc_report.json",dict(qc,finished=now()))
    print(now(),"QC passed")
