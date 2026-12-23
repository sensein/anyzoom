"""The crops of the pilot from the MRI of sub-MITU01 (image only) and from a HiP-CT block, both read before.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""
import numpy as np
from contrast_base import VOL,AFF; from hipct_read import vox
A=np.asarray(AFF); inv=np.linalg.inv(A); import nibabel as nib
# MRI: 44 mm coronal field at the hippocampus and thalamus, 0.24 mm
s=nib.load('agent/fs/mirrored_seg.nii.gz'); L=np.asarray(s.dataobj).astype(int); i=np.argwhere(np.isin(L,(49,53))); c=(s.affine@np.r_[i.mean(0),1])[:3]; print('centre RAS',c, 'orientation',nib.aff2axcodes(A)); q=(inv@np.r_[c,1])[:3]
ax=[int(np.argmax(abs(A[r,:3]))) for r in range(3)]; print('axes for R,A,S',ax,A.round(3).tolist())
h=[0,0,0]; h[ax[0]],h[ax[1]],h[ax[2]]=184,30,184; lo=np.maximum((q-h).astype(int)//2*2,0); hi=np.minimum(lo+2*np.array(h),VOL.shape); b=np.asarray(VOL[tuple(slice(a,e) for a,e in zip(lo,hi))],np.float32); n=[x//2*2 for x in b.shape]; b=b[:n[0],:n[1],:n[2]].reshape(n[0]//2,2,n[1]//2,2,n[2]//2,2).mean((1,3,5))
b=b.transpose(ax[1],ax[2],ax[0]); fl=[np.sign(A[1,ax[1]]),np.sign(A[2,ax[2]]),np.sign(A[0,ax[0]])]; b=b[:,::-1 if fl[1]>0 else 1]; b=b[:,:,::1 if fl[2]>0 else -1]
y,x=np.arange(b.shape[1]),np.arange(b.shape[2]); np.savez('agent/out/p8.npz',v=b,vox=[240,240,240],lo=lo,ax=ax,flip=fl,shape=n,level='0.24 mm'); print(b.shape)
v=np.load('data/hip_stn_4.npy',mmap_mode='r'); np.savez('agent/out/p7o.npz',v=np.asarray(v[210:261]),vox=vox('stn',4),lo=[210,0,0],level=4)
