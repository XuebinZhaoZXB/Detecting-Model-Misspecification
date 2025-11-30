import numpy as np
cimport numpy as np
from sys import exit

cdef extern from "pyfm2d.h":
    void c_fm2d(int *nsrc, double *srcx, double *srcy, int *nrec, double *recx, double *recy,
               int *nx, int *ny, int *mask, double *xmin, double *ymin, double *dx, double *dy,
               int *gdx, int *gdy, int *sdx, int *sext, double *vel, double *time, double *dtdv)
    void c_fm2d_lglike(int *nsrc, double *srcx, double *srcy, int *nrec, double *recx, double *recy,
               int *nx, int *ny, int *mask, double *xmin, double *ymin, double *dx, double *dy,
               int *gdx, int *gdy, int *sdx, int *sext, int *nv, double *vel, double *tobs, 
               double *sigma, double *res, double *grads)
    void c_fm2d_lglike_each_datum(int *nsrc, double *srcx, double *srcy, int *nrec, double *recx, double *recy,
               int *nx, int *ny, int *mask, double *xmin, double *ymin, double *dx, double *dy,
               int *gdx, int *gdy, int *sdx, int *sext, int *nv, double *vel, double *tobs, 
               double *sigma, double *res, double *grads)
               
def fm2d(np.ndarray[double, ndim=1, mode="c"] vel not None, np.ndarray[double, ndim=1, mode="c"] srcx not None, 
        np.ndarray[double, ndim=1, mode="c"] srcy not None,
        np.ndarray[double, ndim=1, mode="c"] recx not None, np.ndarray[double, ndim=1, mode="c"] recy not None,
        np.ndarray[int, ndim=2, mode="c"] mask not None, int nx, int ny, double xmin, double ymin, double dx, 
        double dy, int gdx, int gdy, int sdx, int sext):
    cdef int nsrc, nrec
    nsrc = srcx.shape[0]
    nrec = recx.shape[0]

    if(np.isnan(vel).any()):
        print('NaN occured in python')
        exit()
    
    cdef np.ndarray[double,ndim=1,mode="c"] time = np.empty(nsrc*nrec, dtype=np.float64)
    cdef np.ndarray[double,ndim=2, mode="c"] dtdv = np.empty((nsrc*nrec,nx*ny),dtype=np.float64)
    c_fm2d(&nsrc, &srcx[0], &srcy[0], &nrec, &recx[0], &recy[0], &nx, &ny, &mask[0,0],
          &xmin, &ymin, &dx, &dy, &gdx, &gdy, &sdx, &sext, &vel[0], &time[0], &dtdv[0,0])
    
    return time, dtdv

def fm2d_lglike(np.ndarray[double, ndim=2, mode="c"] vel not None, np.ndarray[double, ndim=1, mode="c"] srcx not None, 
        np.ndarray[double, ndim=1, mode="c"] srcy not None,
        np.ndarray[double, ndim=1, mode="c"] recx not None, np.ndarray[double, ndim=1, mode="c"] recy not None,
        np.ndarray[int, ndim=2, mode="c"] mask not None, int nx, int ny, double xmin, double ymin, double dx, 
        double dy, int gdx, int gdy, int sdx, int sext, 
        np.ndarray[double, ndim=1, mode="c"] tobs not None, 
        np.ndarray[double, ndim=1, mode="c"] sigma not None):
    cdef int nsrc, nrec, nv
    nsrc = srcx.shape[0]
    nrec = recx.shape[0]
    nv = vel.shape[0]

    if(np.isnan(vel).any()):
        print('NaN occured in python')
        exit()
    
    cdef np.ndarray[double,ndim=1,mode="c"] res = np.empty(nv, dtype=np.float64)
    cdef np.ndarray[double,ndim=2, mode="c"] grads = np.empty((nv,nx*ny),dtype=np.float64)
    c_fm2d_lglike(&nsrc, &srcx[0], &srcy[0], &nrec, &recx[0], &recy[0], &nx, &ny, &mask[0,0],
          &xmin, &ymin, &dx, &dy, &gdx, &gdy, &sdx, &sext, &nv, 
          &vel[0,0], &tobs[0], &sigma[0], &res[0], &grads[0,0])
    
    return res, grads

def fm2d_lglike_each_datum(np.ndarray[double, ndim=2, mode="c"] vel not None, np.ndarray[double, ndim=1, mode="c"] srcx not None, 
        np.ndarray[double, ndim=1, mode="c"] srcy not None,
        np.ndarray[double, ndim=1, mode="c"] recx not None, np.ndarray[double, ndim=1, mode="c"] recy not None,
        np.ndarray[int, ndim=2, mode="c"] mask not None, int nx, int ny, double xmin, double ymin, double dx, 
        double dy, int gdx, int gdy, int sdx, int sext, 
        np.ndarray[double, ndim=1, mode="c"] tobs not None, 
        np.ndarray[double, ndim=1, mode="c"] sigma not None):
    '''
    Compute log-likelihood and its gradient for each datum
    vel: (n_particles, n_model)
    return:
    res: (n_particles, n_data)
    grads: (n_particles, n_data, n_model)
    '''
    cdef int nsrc, nrec, nv
    nsrc = srcx.shape[0]
    nrec = recx.shape[0]
    nv = vel.shape[0]

    if(np.isnan(vel).any()):
        print('NaN occured in python')
        exit()
    
    cdef np.ndarray[double,ndim=2,mode="c"] res = np.empty((nv, nsrc*nrec), dtype=np.float64)
    cdef np.ndarray[double,ndim=3, mode="c"] grads = np.empty((nv, nsrc*nrec, nx*ny),dtype=np.float64)

    c_fm2d_lglike_each_datum(&nsrc, &srcx[0], &srcy[0], &nrec, &recx[0], &recy[0], &nx, &ny, &mask[0,0],
          &xmin, &ymin, &dx, &dy, &gdx, &gdy, &sdx, &sext, &nv, 
          &vel[0,0], &tobs[0], &sigma[0], &res[0,0], &grads[0,0,0])
    
    return res, grads
