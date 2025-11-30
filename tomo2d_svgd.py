import sys
sys.path.append('./Variational/')

import time
import numpy as np
from scipy.special import logsumexp

from fmm.fmm import fm2d_lglike, fm2d_lglike_each_datum
from svgd.svgd import SVGD
from svgd.transform import *


class tomo2d:
    def __init__(self, model, data, src, rec, mask, p1=0., p2=1., ptype='uniform',
                 sigma=0.05, nx=21, ny=21, xmin=0., ymin=0., dx=0.5, dy=0.5, gdx=2, gdy=2, sdx=4, sext=4, 
                 Q_pc = False, annealing=False, each_data = False, w_min = 0.1):
        self.each_data = each_data
        self.Q_pc = Q_pc
        self.annealing = annealing
        self.w_min = w_min
        self.beta = 0.

        self.p1 = p1
        self.p2 = p2
        self.ptype = ptype
        self.model = model
        self.data = data
        self.sigma = sigma
        self.nx = nx
        self.ny = ny
        self.xmin = xmin
        self.ymin = ymin
        self.dx = dx
        self.dy = dy
        self.gdx = gdx
        self.gdy = gdy
        self.sdx = sdx
        self.sext = sext
        self.mask = np.ascontiguousarray(mask)

        self.src = src
        self.rec = rec
        # load sources and receivers
        #src = np.loadtxt('sources.dat')
        self.srcx = np.ascontiguousarray(src[:,0])
        self.srcy = np.ascontiguousarray(src[:,1])
        #rec = np.loadtxt('receivers.dat')
        self.recx = np.ascontiguousarray(rec[:,0])
        self.recy = np.ascontiguousarray(rec[:,1])


    def dlnprob(self, trans_theta, iter, n_iter = 1000):
        grads = np.zeros((trans_theta.shape[0],trans_theta.shape[1]))
        lglike = 0

        if(self.ptype=='uniform'):
            theta = inv_transform(trans_theta,lb=self.p1,ub=self.p2)
        else:
            theta = trans_theta
        res, grads = self.model(theta,self.srcx,self.srcy,self.recx,self.recy,
                                           self.mask,self.nx,self.ny,self.xmin,self.ymin,
                                           self.dx,self.dy,self.gdx,self.gdy,self.sdx,self.sext,
                                          self.data, self.sigma)
        # print(res.shape, res.mean())

        if self.each_data:
            if self.Q_pc:
                # logw = -res/2 - torch.logsumexp(torch.tensor(-res/2), 0).numpy()
                logw = -res/2 - logsumexp(-res/2, axis = 0)
                w = np.exp(logw) * res.shape[0]
                # if (iter+1) % 10 == 0:
                    # print('lglike: ', np.sort(-res/2, axis=0)[-3:])
                    # print('logw: ', np.sort(logw, axis=0)[-3:])
                    # print('w: ', np.sort(w, axis=0)[-3:])
                    # np.save('weights_iter_'+str(iter+1)+'.npy', w)

                ###TODO: test annealing for each data - current project doesn't involve annealing likelihood function
                if self.annealing:
                    beta = (1.0*iter/n_iter) ** 1.
                    w = w * beta
                grads = (w[...,None] * grads).sum(axis=-2)
            else:
                grads = grads.sum(axis=-2)
            res = res.sum(axis=1)

        else:
            if self.Q_pc:
                logw = -res/2 - logsumexp(-res/2)
                w = np.exp(logw) * res.size
                if (iter+1) % 10 == 0:
                    print('w: ', np.sort(w)[-3:])
                grads = w[:,None] * grads

        # get likelihood
        mask0 = abs(grads)<1e-6
        if(self.ptype=='gaussian'):
            grads = grads+(self.p1-theta)/self.p2**2
        else:
            grads = jacobian_trans_grad(grads, trans_theta, self.p1, self.p2)

        lglike = (0.5)*res
        lglike = np.sum(lglike)

        return grads, lglike/theta.shape[0]


print('Load data...\n')


angle = np.arange(0., 2.*np.pi, np.pi/8)
src = np.array([[4.*np.sin(x), 4.*np.cos(x)] for x in angle])

mis_sepcified = True
Qpc = False
each_data = True

if mis_sepcified:
    src = np.loadtxt('./input/sources_perturb.txt')
    print('Mis-specified case\n')
else:
    print('Well-specified case\n')

if Qpc:
    print('Use Q-pc SVGD...\n')
else:
    print('Use standard SVGD...\n')

rec = src
srcx = np.ascontiguousarray(src[:,0])
srcy = np.ascontiguousarray(src[:,1])
recx = np.ascontiguousarray(rec[:,0])
recy = np.ascontiguousarray(rec[:,1])
nsrc = len(srcx); nrec = len(srcx)


## define mask for geomotry
mask = np.zeros((2,len(srcx)*len(srcy)),dtype=np.int32)
for i in range(len(srcx)):
    for j in range(len(srcy)):
        if(j>i):
             mask[0,i*len(srcy)+j] = 1
             mask[1,i*len(srcy)+j] = i*len(srcy) + j + 1

data = np.loadtxt('./input/traveltime.txt')
ndata = nsrc*nrec
sigma = np.full((nrec*nsrc,), 0.1)

print(ndata)


nx =21; ny = 21 # number of grid points in x direction (nx) and y direction(ny)
dx = 0.5; dy = 0.5 # grid size in x direction (dx) and y direction (dy)
xmin=-5.; ymin=-5. # minimum of x coordinates and y coordinates
gdx=2; gdy=2 # this means the grid size will be decreased as original_size/gdx and original_size/gdy for fast marching
sdx=4; sext=4 # this means the grid size around the source (outforward to "sext" number of orginial grids) will be decreased as original_size/sdx
p1 = 0.5; p2 = 3.0

iteration = 500
nparticles = 600
stepsize = 0.1
optimizer = 'msgd'
x0 = np.random.uniform(p1,p2,(nparticles,nx*ny))
#print("Load previous point")


x0 = transform(x0,p1,p2)

model = tomo2d(fm2d_lglike_each_datum, data, src, rec, mask, p1=p1,p2=p2,ptype='uniform',
        sigma=sigma, xmin=xmin, ymin=ymin, nx=nx, ny=ny, dx=dx, dy=dy, gdx=gdx, gdy=gdy, sdx=sdx, sext=sext, 
        Q_pc=Qpc, annealing=False, each_data=each_data)

print('Start svgd...')
start = time.time()
theta = SVGD().update(x0, model.dlnprob, method=optimizer, n_iter=iteration, stepsize=stepsize, 
                        maxstep=0.1, debug=True)
end = time.time()
print('Time taken: '+str(end-start)+' s')
runtime = end-start


print(theta.shape)
vel = inv_transform(theta,p1,p2)
if Qpc:
    name = 'svgd_qpc.npy'
else:
    name = 'svgd_qbayes.npy'

if mis_sepcified:
    np.save(f'./output/mis_specified/{name}',vel)
else:
    np.save(f'./output/well_specified/{name}',vel)

