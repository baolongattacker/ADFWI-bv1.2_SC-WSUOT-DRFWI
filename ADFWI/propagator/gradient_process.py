'''
* Author: LiuFeng(SJTU) : liufeng2317@sjtu.edu.cn
* Date: 2024-04-20 09:32:43
* LastEditors: LiuFeng
* LastEditTime: 2024-05-15 19:30:38
* Description: 
* Copyright (c) 2024 by liufeng, Email: liufeng2317@sjtu.edu.cn, All Rights Reserved.
'''

import numpy as np

_NDIMAGE_UNSET = object()
_ndimage = _NDIMAGE_UNSET


def _get_scipy_ndimage():
    global _ndimage
    if _ndimage is _NDIMAGE_UNSET:
        try:
            import scipy.ndimage as ndimage
        except ImportError:
            ndimage = None
        _ndimage = ndimage
    return _ndimage

def gauss2(X, Y, mu, sigma, normalize=True):
    ''' Evaluates Gaussian over points of X,Y
    '''
    D = sigma[0, 0]*sigma[1, 1] - sigma[0, 1]*sigma[1, 0]
    B = np.linalg.inv(sigma)
    X = X - mu[0]
    Y = Y - mu[1]
    Z = B[0, 0]*X**2. + B[0, 1]*X*Y + B[1, 0]*X*Y + B[1, 1]*Y**2.
    Z = np.exp(-0.5*Z)

    if normalize:
        Z *= (2.*np.pi*np.sqrt(D))**(-1.)
    return Z


def _gaussian_kernel_1d(span_int):
    t = np.linspace(-2.0 * span_int, 2.0 * span_int, 2 * span_int + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / float(span_int)) ** 2)
    return k / np.sum(k)


def _smooth2d_scipy(Z, span_int):
    ndimage = _get_scipy_ndimage()
    if ndimage is None:
        raise ImportError("scipy.ndimage is not installed")
    k = _gaussian_kernel_1d(span_int)
    # 2D isotropic Gaussian kernel F = k[:, None] * k[None, :] is strictly separable;
    # mode='constant', cval=0.0 with symmetric odd kernel matches convolve2d(..., 'same').
    Z_smooth = ndimage.convolve1d(Z, k, axis=0, mode='constant', cval=0.0)
    Z_smooth = ndimage.convolve1d(Z_smooth, k, axis=1, mode='constant', cval=0.0)
    w0 = ndimage.convolve1d(np.ones(Z.shape[0], dtype=np.float64), k, mode='constant', cval=0.0)
    w1 = ndimage.convolve1d(np.ones(Z.shape[1], dtype=np.float64), k, mode='constant', cval=0.0)
    return Z_smooth / (w0[:, None] * w1[None, :])


def _smooth2d_torch(Z, span_int):
    import torch
    import torch.nn.functional as F

    k = _gaussian_kernel_1d(span_int)
    with torch.no_grad():
        kt = torch.from_numpy(k)
        zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float64))[None, None]
        z_smooth = F.conv2d(zt, kt.view(1, 1, -1, 1), padding=(span_int, 0))
        z_smooth = F.conv2d(z_smooth, kt.view(1, 1, 1, -1), padding=(0, span_int))[0, 0]
        w0 = F.conv1d(torch.ones((1, 1, Z.shape[0]), dtype=torch.float64), kt.view(1, 1, -1), padding=span_int)[0, 0]
        w1 = F.conv1d(torch.ones((1, 1, Z.shape[1]), dtype=torch.float64), kt.view(1, 1, -1), padding=span_int)[0, 0]
        return (z_smooth / (w0[:, None] * w1[None, :])).numpy()


def smooth2d(Z, span=10):
    ''' Smooths values on 2D rectangular grid using exact separable 1D Gaussian convolution.
    '''
    Z = np.asarray(Z, dtype=np.float64).copy()
    if span is None or span <= 0:
        return Z

    span_int = int(span)
    if span_int <= 0:
        return Z

    if _get_scipy_ndimage() is not None:
        return _smooth2d_scipy(Z, span_int)
    return _smooth2d_torch(Z, span_int)

def grad_taper(nz, nx, tapersize=20, thred=0.05, marine_or_land='marine'):
    ''' Gradient taper
    '''
    # for masking the water layer, use the zero threds
    if marine_or_land in ['marine', 'Offshore']: 
        taper = np.ones((nz, nx))
        taper[:tapersize,:] = 0.0
            
    # for the land gradient damping, use the small threds
    else:
        H = np.hamming(tapersize*2)  # hamming window (identical to scipy.signal.windows.hamming)
        H = H[tapersize:]
        taper = np.zeros((nz, nx))
        for ix in range(nz):
            taper[ix, :tapersize] = H
        taper = smooth2d(taper, span=tapersize//2)
        taper /= taper.max()
        taper *= (1 - thred)
        taper = - taper + 1
        taper = taper * taper      # taper^2 is better than taper^1
    return taper


class GradProcessor():
    def __init__(self,grad_mute=0,
                 grad_smooth=0,
                 grad_mask=None,
                 norm_grad=True,
                 forw_illumination=True,
                 marine_or_land="land",
                 bounded_illumination=False,
                 illumination_power=0.5,
                 illumination_floor=0.05,
                 illumination_max_gain=5.0,
                 illumination_span=None,
                 ):
        self.grad_mute      = grad_mute
        self.grad_smooth    = grad_smooth   
        self.grad_mask      = grad_mask
        self.marine_or_land = marine_or_land
        self.norm_grad      = norm_grad
        self.forw_illumination = forw_illumination
        # 可选S3照明补偿：默认关闭，保留历史逆平方补偿的完整数值路径。
        self.bounded_illumination = bounded_illumination
        self.illumination_power = illumination_power
        self.illumination_floor = illumination_floor
        self.illumination_max_gain = illumination_max_gain
        self.illumination_span = illumination_span
        if bounded_illumination:
            if illumination_power < 0 or not 0 < illumination_floor <= 1 or illumination_max_gain < 1:
                raise ValueError("Invalid bounded illumination parameters")

    def forward(self,nx,nz,vmax,grad,forw=None):
        # tapper mask
        if self.grad_mute > 0:
            if self.marine_or_land.lower() in ['marine', 'offshore']:
                grad_thred = 0.0
            elif self.marine_or_land.lower() in ['land', 'onshore']:
                grad_thred = 0.001
            else:
                raise ValueError('not supported modeling marine_or_land: %s'%(self.marine_or_land))
            grad *= grad_taper(nz, nx, tapersize = self.grad_mute, thred = grad_thred, marine_or_land=self.marine_or_land)
        
        # grad mask
        if np.any(self.grad_mask == None):
            pass
        else:
            if np.shape(self.grad_mask) != np.shape(grad):
                raise('Wrong size of grad mask: the size of the mask should be identical to the size of vp model')
            else:
                grad *= self.grad_mask
        
        # apply the inverse Hessian
        if self.forw_illumination and forw is not None:
            if min(nz, nx) > 40:      # set 40 grids in default
                span = 40
            else:                     # in case the grid number is less than 40
                span = int(min(nz, nx)/2)
            
            if self.bounded_illumination:
                # 输入源波场能量与物理Vp梯度；输出乘有界无量纲倍率的梯度。
                # 此分支替代经验逆平方补偿；S3调用方同时去掉经验深度参数倍率。
                if self.illumination_span is not None:
                    span = self.illumination_span
                illumination = smooth2d(forw, span)
                normalized = illumination / np.max(illumination + 1e-5)
                stabilized = np.maximum(normalized, self.illumination_floor)
                compensation = np.minimum(self.illumination_max_gain,
                                          np.power(stabilized, -self.illumination_power))
                grad = grad * compensation
            else:
                forw = smooth2d(forw, span)
                epsilon = 0.0001
                precond = forw
                precond = precond / np.max(precond+1e-5)
                precond[precond < epsilon] = epsilon
                grad = grad / np.power(precond, 2)
        
        # smooth the gradient
        if self.grad_smooth > 0:
            # exclude water-layer
            if self.marine_or_land in ['marine', 'offshore']: 
                grad[self.grad_mute:,:] = smooth2d(grad[self.grad_mute:,:], span=self.grad_smooth)
            # land gradient smooth
            else:
                grad = smooth2d(grad, span=self.grad_smooth)
        
        # scale the gradient properly
        if self.norm_grad:
            grad = vmax * grad/ abs(grad).max()        
        return grad
