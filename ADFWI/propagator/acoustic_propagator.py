'''
* Author: LiuFeng(SJTU) : liufeng2317@sjtu.edu.cn
* Date: 2024-04-20 09:32:43
* LastEditors: LiuFeng
* LastEditTime: 2024-05-15 19:30:38
* Description: 
* Copyright (c) 2024 by liufeng, Email: liufeng2317@sjtu.edu.cn, All Rights Reserved.
'''

from typing import Optional,Dict
import numpy as np
import torch
from torch import Tensor
from ADFWI.model import AbstractModel
from ADFWI.survey import Survey
from ADFWI.utils import numpy2tensor
from .boundary_condition import bc_pml,bc_gerjan,bc_sincos
from .acoustic_kernels import forward_kernel
from .acoustic_split_pml import forward_split_pml, split_pml_profiles
from .acoustic_cpml import forward_cpml, cpml_profiles
from .acoustic_deepwave import (
    forward_deepwave_acoustic,
    resolve_deepwave_bounds,
    validate_geometry_and_free_surface,
    _normalize_sources,
    _normalize_receivers,
)

class AcousticPropagator(torch.nn.Module):
    """Defines the propagator for the isotropic acoustic wave
    equation (stress-velocity form), solved by the finite
    difference method.

    Parameters:
    -----------
    model (AbstractModel)   : The model object
    survey (Survey)         : The survey object
    device (Optional[str])  : Device type, default is 'cpu'
    cpu_num (Optional[int]) : Number of CPU threads, default is 1
    gpu_num (Optional[int]) : Number of GPU devices, default is 1
    dtype (torch.dtype)     : Data type for tensors, default is torch.float32
    """
    def __init__(self,
                 model  : AbstractModel,
                 survey : Survey,
                 device : Optional[str] = 'cpu',
                 cpu_num: Optional[int] = 1,
                 gpu_num: Optional[int] = 1,
                 dtype  : torch.dtype = torch.float32,
                 backend: str = 'adfwi',
                 pml_freq: Optional[float] = None,
                 max_vel: Optional[float] = None,
                 storage_mode: str = 'device',
                 accuracy: int = 4,
                 strict_step_ratio_one: bool = True,
                 record_velocity: bool = True,
                 record_illumination: Optional[bool] = None,
                 illumination_callback_frequency: int = 1,
                 ):
        super().__init__()
        
        # Validate model and survey types
        if not isinstance(model, AbstractModel):
            raise ValueError("model is not an instance of AbstractModel")

        if not isinstance(survey, Survey):
            raise ValueError("survey is not an instance of Survey")

        backend_norm = str(backend).lower()
        if backend_norm not in ("adfwi", "deepwave"):
            raise ValueError(f"不支持的声学传播后端 {backend!r}，仅支持 'adfwi' 或 'deepwave'")
        
        # ---------------------------------------------------------------
        # set the model and survey
        # ---------------------------------------------------------------
        self.model          = model
        self.survey         = survey
        self.device         = device
        self.dtype          = dtype
        self.cpu_num        = cpu_num
        self.gpu_num        = gpu_num
        self.backend        = backend_norm
        self.record_velocity = bool(record_velocity)
        self._record_illumination_explicit = record_illumination is not None
        self.record_illumination = False if record_illumination is None else bool(record_illumination)
        self.illumination_callback_frequency = illumination_callback_frequency
        self.storage_mode   = storage_mode
        self.accuracy       = accuracy
        self.strict_step_ratio_one = bool(strict_step_ratio_one)
        self.last_run_info  = None
        
        # ---------------------------------------------------------------
        # parse parameters for model
        # ---------------------------------------------------------------
        self.ox, self.oz    = model.ox,model.oz
        self.dx, self.dz    = model.dx,model.dz
        self.nx, self.nz    = model.nx,model.nz
        self.nt             = survey.source.nt
        self.dt             = survey.source.dt
        self.f0             = survey.source.f0
        
        # ---------------------------------------------------------------
        # set the boundary: [top, bottom, left, right]
        # ---------------------------------------------------------------
        self.abc_type       = model.abc_type
        self.nabc           = model.nabc
        self.free_surface   = model.free_surface
        self.bcx,self.bcz,self.damp   = None,None,None
        if self.backend == "deepwave":
            self.max_vel, self.pml_freq = resolve_deepwave_bounds(
                model.get_bound("vp"),
                self.f0,
                max_vel=max_vel,
                pml_freq=pml_freq,
            )
        else:
            self.max_vel = max_vel
            self.pml_freq = pml_freq
            self.boundary_condition()
        
        # ---------------------------------------------------------------
        # parameters for source
        # ---------------------------------------------------------------
        self.source         = self.survey.source
        self.src_loc        = self.source.get_loc()
        self.src_x          = numpy2tensor(self.src_loc[...,0],torch.long).to(self.device)
        self.src_z          = numpy2tensor(self.src_loc[...,1],torch.long).to(self.device)
        self.src_n          = self.source.num
        self.wavelet        = numpy2tensor(self.source.get_wavelet(),self.dtype).to(self.device)
        self.moment_tensor  = numpy2tensor(self.source.get_moment_tensor(),self.dtype).to(self.device)
        
        # ---------------------------------------------------------------
        # parameters for receiver
        # ---------------------------------------------------------------
        self.receiver       = self.survey.receiver
        self.rcv_loc        = self.receiver.get_loc()
        self.rcv_x          = numpy2tensor(self.rcv_loc[:,0],torch.long).to(self.device)
        self.rcv_z          = numpy2tensor(self.rcv_loc[:,1],torch.long).to(self.device)
        self.rcv_n          = self.receiver.num
        
        self.receiver_masks     = self.survey.receiver_masks
        self.receiver_masks_obs = self.survey.receiver_masks_obs

        if self.backend == "deepwave":
            dev = torch.device(self.device)
            sources_zx, _ = _normalize_sources(
                self.src_x, self.src_z, self.wavelet, device=dev, dtype=self.dtype
            )
            receivers_zx = _normalize_receivers(
                self.rcv_x, self.rcv_z, sources_zx.shape[0], device=dev
            )
            validate_geometry_and_free_surface(
                self.free_surface, sources_zx, receivers_zx, nz=self.nz, nx=self.nx
            )
        
    def boundary_condition(self, vmax=None):
        """Set boundary conditions based on the specified ABC type."""
        if getattr(self, "backend", "adfwi") == "deepwave":
            if vmax is not None:
                self.max_vel, _ = resolve_deepwave_bounds(
                    (None, vmax), self.f0, max_vel=vmax, pml_freq=self.pml_freq
                )
            return
        if self.abc_type.lower() == "cpml":
            if self.free_surface:
                raise ValueError("声学 CPML 当前要求 free_surface=False")
            if vmax is None:
                vmax = float(self.model.vp.detach().max())
            profiles = cpml_profiles(self.nx, self.nz, self.dx, self.dz, self.dt, self.nabc, vmax)
            self.cpml_profiles = tuple(torch.as_tensor(p, dtype=self.dtype, device=self.device) for p in profiles)
            return
        if self.abc_type.lower() == "split_pml":
            if self.free_surface:
                raise ValueError("split_pml 暂只用于无自由表面的声学正演")
            if vmax is None:
                vmax = float(self.model.vp.detach().max())
            profiles = split_pml_profiles(self.nx, self.nz, self.dx, self.dz, self.nabc, vmax)
            self.split_profiles = tuple(torch.as_tensor(p, dtype=self.dtype, device=self.device) for p in profiles)
            return
        if self.abc_type.lower() == "pml":
            if vmax is not None:
                damp = bc_pml(self.nx, self.nz, self.dx, self.dz, pml=self.nabc, vmax=vmax, free_surface=False)
            else:
                damp = bc_pml(self.nx, self.nz, self.dx, self.dz, pml=self.nabc,
                               vmax=self.model.vp.cpu().detach().numpy().max(),
                               free_surface=False)
        elif self.abc_type.lower() == 'gerjan':
            damp = bc_gerjan(self.nx, self.nz, self.dx, self.dz, pml=self.nabc, alpha=self.model.abc_jerjan_alpha,
                             free_surface=False)
        else:
            damp = bc_sincos(self.nx, self.nz, self.dx, self.dz, pml=self.nabc,
                             free_surface=False)

        self.damp = numpy2tensor(damp, self.dtype).to(self.device) 
    
    def forward(self,
                model: Optional[AbstractModel] = None,
                shot_index: Optional[int] = None,
                checkpoint_segments: int = 1,
                ) -> Dict[str, Tensor]:
        """Forward simulation for selected shots.

        Parameters:
        -----------
        model (Optional[AbstractModel]) : Model to use for simulation, defaults to the instance's model
        shot_index (Optional[int])       : Index of the shot to simulate
        checkpoint_segments (int)        : Number of segments for checkpointing to save memory

        Returns:
        --------
        record_waveform (dict) : Dictionary containing recorded waveforms
        """
        # calculate the thomson/lame and elastic moduli parameters
        model = self.model if model is None else model
        model.forward()
        
        # foward simulation for select shots
        if shot_index is not None and isinstance(shot_index, (int, np.integer)):
            shot_selector = [int(shot_index)]
        else:
            shot_selector = shot_index
        src_x = self.src_x[shot_selector] if shot_selector is not None else self.src_x
        src_z = self.src_z[shot_selector] if shot_selector is not None else self.src_z
        src_n = len(src_x)
        wavelet = self.wavelet[shot_selector] if shot_selector is not None else self.wavelet

        if self.backend == "deepwave":
            result = forward_deepwave_acoustic(
                self.nx, self.nz, self.dx, self.dz, self.dt, self.nabc,
                self.free_surface, src_x, src_z, wavelet, self.rcv_x, self.rcv_z,
                model.vp, model.rho,
                pml_freq=self.pml_freq,
                max_vel=self.max_vel,
                checkpoint_segments=checkpoint_segments,
                device=self.device,
                dtype=self.dtype,
                record_velocity=self.record_velocity,
                record_illumination=self.record_illumination,
                illumination_callback_frequency=self.illumination_callback_frequency,
                accuracy=self.accuracy,
                storage_mode=self.storage_mode,
                strict_step_ratio_one=self.strict_step_ratio_one,
            )
            self.last_run_info = result.pop("run_info", None)
            return result

        if self.abc_type.lower() == "cpml":
            return forward_cpml(
                self.nx, self.nz, self.dx, self.dz, self.dt, self.nabc,
                src_x, src_z, wavelet, self.rcv_x, self.rcv_z, self.cpml_profiles,
                model.vp, model.rho, checkpoint_segments=checkpoint_segments,
                device=self.device, dtype=self.dtype, record_velocity=self.record_velocity,
            )
        if self.abc_type.lower() == "split_pml":
            return forward_split_pml(
                self.nx, self.nz, self.dx, self.dz, self.dt, self.nabc,
                src_x, src_z, wavelet, self.rcv_x, self.rcv_z, self.split_profiles,
                model.vp, model.rho, checkpoint_segments=checkpoint_segments,
                device=self.device, dtype=self.dtype, record_velocity=self.record_velocity,
            )
        
        record_waveform = forward_kernel(
            self.nx,self.nz,self.dx,self.dz,self.nt,self.dt,
            self.nabc,self.free_surface,
            src_x,src_z,src_n,wavelet,
            self.rcv_x,self.rcv_z,self.rcv_n,
            self.damp,
            model.vp,model.rho,
            checkpoint_segments=checkpoint_segments,
            device=self.device,dtype=self.dtype,
            record_velocity=self.record_velocity
        )
        return record_waveform
